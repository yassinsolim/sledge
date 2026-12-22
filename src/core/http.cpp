#include "core/http.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <thread>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include "core/process.hpp"
#include "core/util.hpp"

#ifndef SLEDGE_VERSION
#define SLEDGE_VERSION "dev"
#endif

namespace sledge::http {

std::string find_header(const Headers& headers, std::string_view name) {
    for (const Header& h : headers) {
        if (iequals(h.name, name)) return h.value;
    }
    return {};
}

// ---- URLs -------------------------------------------------------------------------

std::optional<Url> parse_url(std::string_view url, std::string* error) {
    auto fail = [&](const char* msg) -> std::optional<Url> {
        if (error) *error = msg;
        return std::nullopt;
    };
    url = trim(url);
    const size_t scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos) return fail("URL must start with http:// or https://");
    Url u;
    u.scheme = to_lower(url.substr(0, scheme_end));
    if (u.scheme != "http" && u.scheme != "https") return fail("unsupported URL scheme");
    std::string_view rest = url.substr(scheme_end + 3);
    const size_t path_start = rest.find_first_of("/?#");
    std::string_view authority = rest.substr(0, path_start);
    std::string_view target = path_start == std::string_view::npos ? std::string_view("/") : rest.substr(path_start);
    if (const size_t hash = target.find('#'); hash != std::string_view::npos) target = target.substr(0, hash);
    u.target = std::string(target);
    if (u.target.empty() || u.target.front() != '/') u.target.insert(0, "/");
    if (authority.find('@') != std::string_view::npos) return fail("credentials in URLs are not supported");

    std::string_view port_text;
    if (!authority.empty() && authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string_view::npos) return fail("unterminated IPv6 address");
        u.host = std::string(authority.substr(1, rb - 1));
        std::string_view after = authority.substr(rb + 1);
        if (!after.empty()) {
            if (after.front() != ':') return fail("invalid characters after IPv6 address");
            port_text = after.substr(1);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            u.host = std::string(authority.substr(0, colon));
            port_text = authority.substr(colon + 1);
        } else {
            u.host = std::string(authority);
        }
    }
    if (u.host.empty()) return fail("URL has no host");
    if (!port_text.empty()) {
        auto port = parse_int(port_text);
        if (!port || *port < 1 || *port > 65535) return fail("invalid port in URL");
        u.port = static_cast<int>(*port);
    } else {
        u.port = u.scheme == "https" ? 443 : 80;
    }
    return u;
}

std::string Url::host_port() const {
    std::string h = host.find(':') != std::string::npos ? "[" + host + "]" : host;
    const bool default_port = (scheme == "http" && port == 80) || (scheme == "https" && port == 443);
    if (!default_port) h += ":" + std::to_string(port);
    return h;
}

std::string Url::origin() const { return scheme + "://" + host_port(); }

std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '+') {
            out.push_back(' ');
        } else if (c == '%' && i + 2 < s.size()) {
            auto v = parse_hex(s.substr(i + 1, 2));
            if (v) {
                out.push_back(static_cast<char>(*v));
                i += 2;
            } else {
                out.push_back(c);
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string url_encode(std::string_view s) {
    static const char kHex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
            c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

std::map<std::string, std::string> parse_query(std::string_view query) {
    std::map<std::string, std::string> out;
    for (std::string_view part : split(query, '&', true)) {
        const size_t eq = part.find('=');
        if (eq == std::string_view::npos) {
            out[url_decode(part)] = "";
        } else {
            out[url_decode(part.substr(0, eq))] = url_decode(part.substr(eq + 1));
        }
    }
    return out;
}

// ---- decoders ---------------------------------------------------------------------

bool ChunkedDecoder::feed(std::string_view in, std::string& out) {
    size_t i = 0;
    while (i < in.size()) {
        switch (state_) {
            case State::Size: {
                const char c = in[i++];
                if (c != '\n') {
                    line_.push_back(c);
                    if (line_.size() > 1024) return false;
                    break;
                }
                std::string_view size_text = line_;
                if (const size_t semi = size_text.find(';'); semi != std::string_view::npos) {
                    size_text = size_text.substr(0, semi);
                }
                auto size = parse_hex(size_text);
                if (!size) return false;
                remaining_ = *size;
                line_.clear();
                state_ = remaining_ == 0 ? State::Trailer : State::Data;
                break;
            }
            case State::Data: {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(remaining_, in.size() - i));
                out.append(in.substr(i, take));
                i += take;
                remaining_ -= take;
                if (remaining_ == 0) state_ = State::DataCr;
                break;
            }
            case State::DataCr: {
                const char c = in[i++];
                if (c == '\r') {
                    state_ = State::DataLf;
                } else if (c == '\n') {
                    state_ = State::Size;
                } else {
                    return false;
                }
                break;
            }
            case State::DataLf:
                if (in[i++] != '\n') return false;
                state_ = State::Size;
                break;
            case State::Trailer: {
                const char c = in[i++];
                if (c == '\n') {
                    if (trim(line_).empty()) state_ = State::Done;
                    line_.clear();
                } else {
                    line_.push_back(c);
                    if (line_.size() > 8192) return false;
                }
                break;
            }
            case State::Done: return true;
        }
    }
    return true;
}

bool SseParser::feed(std::string_view chunk, const std::function<bool(const SseEvent&)>& on_event) {
    buffer_.append(chunk);
    size_t pos = 0;
    bool keep_going = true;
    while (keep_going) {
        const size_t nl = buffer_.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string_view line(buffer_.data() + pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) {
            if (has_data_ || !pending_.event.empty()) keep_going = on_event(pending_);
            pending_ = SseEvent{};
            has_data_ = false;
            continue;
        }
        if (line.front() == ':') continue;  // comment / keep-alive
        const size_t colon = line.find(':');
        std::string_view field = colon == std::string_view::npos ? line : line.substr(0, colon);
        std::string_view value = colon == std::string_view::npos ? std::string_view() : line.substr(colon + 1);
        if (!value.empty() && value.front() == ' ') value.remove_prefix(1);
        if (field == "data") {
            if (has_data_) pending_.data.push_back('\n');
            pending_.data.append(value);
            has_data_ = true;
        } else if (field == "event") {
            pending_.event = std::string(value);
        } else if (field == "id") {
            pending_.id = std::string(value);
        }
    }
    buffer_.erase(0, pos);
    return keep_going;
}

// ---- client -----------------------------------------------------------------------

namespace {

#if defined(MSG_NOSIGNAL)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

struct FdGuard {
    int fd = -1;
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
};

void configure_socket(int fd) {
    ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    const int flags = ::fcntl(fd, F_GETFL, 0);
    ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
#if defined(SO_NOSIGPIPE)
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

bool cancelled(const std::atomic<bool>* cancel) { return cancel && cancel->load(); }

// Waits for `events` on fd in short slices so cancellation stays responsive.
// Returns 1 ready, 0 timeout, -1 error, -2 cancelled.
int wait_fd(int fd, short events, int timeout_ms, const std::atomic<bool>* cancel) {
    const int64_t deadline = monotonic_ms() + timeout_ms;
    while (true) {
        if (cancelled(cancel)) return -2;
        const int64_t left = deadline - monotonic_ms();
        if (left <= 0) return 0;
        pollfd p{fd, events, 0};
        const int rc = ::poll(&p, 1, static_cast<int>(std::min<int64_t>(left, 200)));
        if (rc > 0) return 1;
        if (rc < 0 && errno != EINTR) return -1;
    }
}

std::string connect_to(const Url& u, int timeout_ms, const std::atomic<bool>* cancel, int& out_fd) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(u.port);
    const int gai = ::getaddrinfo(u.host.c_str(), port.c_str(), &hints, &res);
    if (gai != 0) return "cannot resolve " + u.host + ": " + ::gai_strerror(gai);
    std::string last_error = "no addresses for " + u.host;
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) {
            last_error = std::string("socket: ") + std::strerror(errno);
            continue;
        }
        configure_socket(fd);
        int rc = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            const int w = wait_fd(fd, POLLOUT, timeout_ms, cancel);
            if (w == 1) {
                int err = 0;
                socklen_t len = sizeof(err);
                ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
                if (err == 0) {
                    rc = 0;
                } else {
                    errno = err;
                }
            } else if (w == -2) {
                ::close(fd);
                ::freeaddrinfo(res);
                return "cancelled";
            } else {
                errno = ETIMEDOUT;
            }
        }
        if (rc == 0) {
            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            out_fd = fd;
            ::freeaddrinfo(res);
            return {};
        }
        last_error = "cannot connect to " + u.host_port() + ": " + std::strerror(errno);
        ::close(fd);
    }
    ::freeaddrinfo(res);
    return last_error;
}

std::string send_all(int fd, std::string_view data, int timeout_ms, const std::atomic<bool>* cancel) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, kSendFlags);
        if (n > 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const int w = wait_fd(fd, POLLOUT, timeout_ms, cancel);
            if (w == -2) return "cancelled";
            if (w != 1) return "send timed out";
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return std::string("send failed: ") + std::strerror(errno);
    }
    return {};
}

// Turns a raw byte stream (status line, headers, body) into a Response.
class ResponseAssembler {
public:
    ResponseAssembler(Response& r, const RequestOptions& opt, bool decode_framing, bool head_request)
        : r_(r), opt_(opt), decode_framing_(decode_framing), head_request_(head_request) {}

    // Returns false when the transfer should stop (error or consumer abort).
    bool feed(std::string_view data) {
        if (phase_ == Phase::Head) {
            head_.append(data);
            while (phase_ == Phase::Head) {
                size_t sep_len = 4;
                size_t end = head_.find("\r\n\r\n");
                if (end == std::string::npos) {
                    end = head_.find("\n\n");
                    sep_len = 2;
                }
                if (end == std::string::npos) {
                    if (head_.size() > (256u << 10)) return fail("response headers too large");
                    return true;
                }
                std::string rest = head_.substr(end + sep_len);
                if (!parse_head(std::string_view(head_).substr(0, end))) return false;
                head_.clear();
                if (interim_) {
                    // 1xx or proxy CONNECT reply: the real response follows.
                    interim_ = false;
                    head_ = std::move(rest);
                    continue;
                }
                phase_ = Phase::Body;
                if (!rest.empty()) return feed_body(rest);
                if (no_body_ || (length_ && *length_ == 0)) complete_ = true;
                return true;
            }
        }
        return feed_body(data);
    }

    bool complete() const { return complete_; }
    bool has_status() const { return phase_ == Phase::Body; }
    bool aborted() const { return aborted_; }

    // Called at EOF.
    void finish() {
        if (phase_ != Phase::Body) {
            if (r_.error.empty()) r_.error = "connection closed before a response was received";
            return;
        }
        if (!complete_ && decode_framing_ && (chunked_ || length_) && r_.error.empty() && !aborted_) {
            r_.error = "connection closed before the response body was complete";
        }
    }

private:
    enum class Phase { Head, Body };

    bool fail(std::string msg) {
        if (r_.error.empty()) r_.error = std::move(msg);
        return false;
    }

    bool parse_head(std::string_view head) {
        auto lines = split_lines(head);
        if (lines.empty()) return fail("empty response head");
        std::string_view status_line = lines[0];
        if (status_line.substr(0, 5) != "HTTP/") return fail("malformed status line");
        auto parts = split_ws(status_line);
        if (parts.size() < 2) return fail("malformed status line");
        auto code = parse_int(parts[1]);
        if (!code) return fail("malformed status code");
        r_.status = static_cast<int>(*code);
        r_.headers.clear();
        for (size_t i = 1; i < lines.size(); ++i) {
            const size_t colon = lines[i].find(':');
            if (colon == std::string_view::npos) continue;
            r_.headers.push_back(
                Header{std::string(trim(lines[i].substr(0, colon))), std::string(trim(lines[i].substr(colon + 1)))});
        }
        if (r_.status >= 100 && r_.status < 200) {
            interim_ = true;
            return true;
        }
        if (!decode_framing_ && r_.status == 200 && icontains(status_line, "connection established")) {
            interim_ = true;
            return true;
        }
        stream_ = static_cast<bool>(opt_.on_body) && r_.status >= 200 && r_.status < 300;
        no_body_ = head_request_ || r_.status == 204 || r_.status == 304;
        if (decode_framing_) {
            chunked_ = icontains(r_.header("Transfer-Encoding"), "chunked");
            if (!chunked_) {
                if (auto len = parse_int(r_.header("Content-Length")); len && *len >= 0) length_ = *len;
            }
        }
        return true;
    }

    bool deliver(std::string_view bytes) {
        if (bytes.empty()) return true;
        if (stream_) {
            if (!opt_.on_body(bytes)) {
                aborted_ = true;
                return false;
            }
            return true;
        }
        if (r_.body.size() + bytes.size() > (256u << 20)) return fail("response body too large");
        r_.body.append(bytes);
        return true;
    }

    bool feed_body(std::string_view data) {
        if (complete_ || no_body_) {
            complete_ = true;
            return true;
        }
        if (chunked_) {
            std::string decoded;
            if (!chunked_decoder_.feed(data, decoded)) return fail("malformed chunked encoding");
            if (!deliver(decoded)) return false;
            if (chunked_decoder_.done()) complete_ = true;
            return true;
        }
        if (length_) {
            const uint64_t left = static_cast<uint64_t>(*length_) - received_;
            const std::string_view take = data.substr(0, static_cast<size_t>(std::min<uint64_t>(left, data.size())));
            received_ += take.size();
            if (!deliver(take)) return false;
            if (received_ >= static_cast<uint64_t>(*length_)) complete_ = true;
            return true;
        }
        return deliver(data);
    }

    Response& r_;
    const RequestOptions& opt_;
    bool decode_framing_;
    bool head_request_;
    Phase phase_ = Phase::Head;
    std::string head_;
    bool interim_ = false;
    bool stream_ = false;
    bool no_body_ = false;
    bool chunked_ = false;
    std::optional<int64_t> length_;
    uint64_t received_ = 0;
    bool complete_ = false;
    bool aborted_ = false;
    ChunkedDecoder chunked_decoder_;
};

Response native_request(std::string_view method, const Url& u, const Headers& headers, std::string_view body,
                        const RequestOptions& opt) {
    Response r;
    FdGuard sock;
    std::string err = connect_to(u, opt.connect_timeout_ms, opt.cancel, sock.fd);
    if (!err.empty()) {
        r.cancelled = err == "cancelled";
        r.error = std::move(err);
        return r;
    }
    std::string req;
    req.reserve(512 + body.size());
    req.append(method).append(" ").append(u.target).append(" HTTP/1.1\r\n");
    req.append("Host: ").append(u.host_port()).append("\r\n");
    if (find_header(headers, "User-Agent").empty()) req.append("User-Agent: sledge/" SLEDGE_VERSION "\r\n");
    if (find_header(headers, "Accept").empty()) req.append("Accept: */*\r\n");
    req.append("Connection: close\r\n");
    if (!body.empty() || method == "POST" || method == "PUT" || method == "PATCH") {
        req.append("Content-Length: ").append(std::to_string(body.size())).append("\r\n");
    }
    for (const Header& h : headers) req.append(h.name).append(": ").append(h.value).append("\r\n");
    req.append("\r\n");
    req.append(body);
    err = send_all(sock.fd, req, opt.idle_timeout_ms, opt.cancel);
    if (!err.empty()) {
        r.cancelled = err == "cancelled";
        r.error = std::move(err);
        return r;
    }

    ResponseAssembler assembler(r, opt, /*decode_framing=*/true, method == "HEAD");
    char buf[32768];
    while (!assembler.complete()) {
        const int w = wait_fd(sock.fd, POLLIN, opt.idle_timeout_ms, opt.cancel);
        if (w == -2) {
            r.cancelled = true;
            r.error = "cancelled";
            return r;
        }
        if (w == 0) {
            r.error = "timed out waiting for the server";
            return r;
        }
        if (w < 0) {
            r.error = std::string("poll failed: ") + std::strerror(errno);
            return r;
        }
        const ssize_t n = ::recv(sock.fd, buf, sizeof(buf), 0);
        if (n > 0) {
            if (!assembler.feed(std::string_view(buf, static_cast<size_t>(n)))) {
                if (assembler.aborted()) r.cancelled = true;
                return r;
            }
            continue;
        }
        if (n == 0) {
            assembler.finish();
            return r;
        }
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        r.error = std::string("recv failed: ") + std::strerror(errno);
        return r;
    }
    return r;
}

// curl config-file string quoting.
std::string curl_quote(std::string_view s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '\\': out.append("\\\\"); break;
            case '"': out.append("\\\""); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default: out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

Response curl_request(std::string_view method, std::string_view url, const Headers& headers, std::string_view body,
                      const RequestOptions& opt) {
    Response r;
    // Everything (including credentials) goes through stdin, never argv or disk.
    std::string config;
    config.append("url = ").append(curl_quote(url)).append("\n");
    config.append("request = ").append(curl_quote(method)).append("\n");
    config.append("header = \"Expect:\"\n");
    if (find_header(headers, "User-Agent").empty()) config.append("user-agent = \"sledge/" SLEDGE_VERSION "\"\n");
    for (const Header& h : headers) config.append("header = ").append(curl_quote(h.name + ": " + h.value)).append("\n");
    if (!body.empty()) config.append("data-binary = ").append(curl_quote(body)).append("\n");

    const int connect_sec = std::max(1, opt.connect_timeout_ms / 1000);
    const int idle_sec = std::max(5, opt.idle_timeout_ms / 1000);
    std::vector<std::string> argv = {opt.curl_path,   "-sS", "-i", "-N", "--connect-timeout", std::to_string(connect_sec),
                                     "--speed-limit", "1",   "--speed-time", std::to_string(idle_sec), "-K", "-"};

    ResponseAssembler assembler(r, opt, /*decode_framing=*/false, method == "HEAD");
    bool consumer_stopped = false;
    proc::Options popt;
    popt.timeout_ms = 0;
    popt.merge_stderr = false;
    popt.max_output = 64u << 10;
    popt.stdin_data = std::move(config);
    popt.cancel = opt.cancel;
    popt.on_output = [&](std::string_view chunk) {
        if (!assembler.feed(chunk)) {
            consumer_stopped = true;
            return false;
        }
        return true;
    };
    proc::Result pr = proc::run(argv, popt);
    if (pr.spawn_failed || (pr.exit_code == 127 && !assembler.has_status())) {
        r.error = "HTTPS requests need curl, which was not found (Termux: pkg install curl)";
        return r;
    }
    if (pr.cancelled) {
        r.cancelled = true;
        if (r.error.empty()) r.error = "cancelled";
        return r;
    }
    if (consumer_stopped) {
        if (assembler.aborted()) r.cancelled = true;
        return r;
    }
    if (pr.exit_code != 0 && r.error.empty()) {
        std::string msg = std::string(trim(pr.err));
        if (msg.empty()) msg = "curl " + pr.describe();
        r.error = msg;
        return r;
    }
    assembler.finish();
    return r;
}

}  // namespace

Response request(std::string_view method, std::string_view url, const Headers& headers, std::string_view body,
                 const RequestOptions& options) {
    proc::ignore_sigpipe();
    std::string error;
    auto u = parse_url(url, &error);
    if (!u) {
        Response r;
        r.error = error;
        return r;
    }
    if (u->scheme == "https") return curl_request(method, url, headers, body, options);
    return native_request(method, *u, headers, body, options);
}

// ---- server -----------------------------------------------------------------------

const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 301: return "Moved Permanently";
        case 302: return "Found";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

std::string Request::param(std::string_view name) const {
    auto params = parse_query(query);
    auto it = params.find(std::string(name));
    return it == params.end() ? std::string() : it->second;
}

bool ResponseWriter::write_all(std::string_view data) {
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (!alive_) return false;
    const std::string err = send_all(fd_, data, 15000, nullptr);
    if (!err.empty()) alive_ = false;
    return alive_;
}

void ResponseWriter::send(int status, std::string_view content_type, std::string_view body, const Headers& extra) {
    if (sent_) return;
    sent_ = true;
    std::string head = strf("HTTP/1.1 %d %s\r\n", status, status_text(status));
    head.append("Content-Type: ").append(content_type).append("\r\n");
    head.append("Content-Length: ").append(std::to_string(body.size())).append("\r\n");
    head.append("Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n");
    for (const Header& h : extra) head.append(h.name).append(": ").append(h.value).append("\r\n");
    head.append("\r\n");
    if (write_all(head)) write_all(body);
}

bool ResponseWriter::begin_stream(int status, std::string_view content_type, const Headers& extra) {
    if (sent_) return false;
    sent_ = true;
    streaming_ = true;
    std::string head = strf("HTTP/1.1 %d %s\r\n", status, status_text(status));
    head.append("Content-Type: ").append(content_type).append("\r\n");
    head.append("Transfer-Encoding: chunked\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n");
    head.append("X-Content-Type-Options: nosniff\r\nConnection: close\r\n");
    for (const Header& h : extra) head.append(h.name).append(": ").append(h.value).append("\r\n");
    head.append("\r\n");
    return write_all(head);
}

bool ResponseWriter::write_chunk(std::string_view data) {
    if (!streaming_ || data.empty()) return alive_;
    std::string frame = strf("%zx\r\n", data.size());
    frame.append(data);
    frame.append("\r\n");
    return write_all(frame);
}

bool ResponseWriter::send_event(std::string_view event, std::string_view data) {
    std::string frame;
    if (!event.empty()) frame.append("event: ").append(event).append("\n");
    for (std::string_view line : split(data, '\n')) frame.append("data: ").append(line).append("\n");
    frame.append("\n");
    return write_chunk(frame);
}

void ResponseWriter::end_stream() {
    if (!streaming_) return;
    write_all("0\r\n\r\n");
    streaming_ = false;
}

Server::~Server() {
    if (listen_fd_ >= 0) ::close(listen_fd_);
}

void Server::route(std::string method, std::string path, Handler handler) {
    routes_.push_back(Route{std::move(method), std::move(path), std::move(handler)});
}

bool Server::listen(const std::string& host, int port, std::string* error) {
    proc::ignore_sigpipe();
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port_text = std::to_string(port);
    const int gai = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), port_text.c_str(), &hints, &res);
    if (gai != 0) {
        if (error) *error = std::string("cannot resolve ") + host + ": " + ::gai_strerror(gai);
        return false;
    }
    std::string last = "no usable address";
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) != 0 || ::listen(fd, 64) != 0) {
            last = std::string("cannot listen on ") + host + ":" + port_text + ": " + std::strerror(errno);
            ::close(fd);
            continue;
        }
        sockaddr_storage addr{};
        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            if (addr.ss_family == AF_INET) {
                port_ = ntohs(reinterpret_cast<sockaddr_in*>(&addr)->sin_port);
            } else if (addr.ss_family == AF_INET6) {
                port_ = ntohs(reinterpret_cast<sockaddr_in6*>(&addr)->sin6_port);
            }
        }
        listen_fd_ = fd;
        ::freeaddrinfo(res);
        return true;
    }
    ::freeaddrinfo(res);
    if (error) *error = last;
    return false;
}

void Server::run(const std::atomic<bool>& stop) {
    while (!stop.load()) {
        pollfd p{listen_fd_, POLLIN, 0};
        const int rc = ::poll(&p, 1, 250);
        if (rc <= 0) continue;
        sockaddr_storage addr{};
        socklen_t len = sizeof(addr);
        const int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
        if (fd < 0) continue;
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
#if defined(SO_NOSIGPIPE)
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        char host[INET6_ADDRSTRLEN] = {0};
        if (addr.ss_family == AF_INET) {
            ::inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(&addr)->sin_addr, host, sizeof(host));
        } else if (addr.ss_family == AF_INET6) {
            ::inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6*>(&addr)->sin6_addr, host, sizeof(host));
        }
        if (active_->load() >= max_connections) {
            ResponseWriter w(fd);
            w.send(503, "text/plain", "too many connections\n");
            ::close(fd);
            continue;
        }
        active_->fetch_add(1);
        std::shared_ptr<std::atomic<int>> active = active_;
        std::thread([this, fd, peer = std::string(host), active] {
            handle_connection(fd, peer);
            active->fetch_sub(1);
        }).detach();
    }
    // Refuse new connections right away instead of leaving them queued in the
    // backlog with nobody accepting.
    ::close(listen_fd_);
    listen_fd_ = -1;
    if (on_stop) on_stop();
    // Give in-flight requests a moment to finish before the routes go away.
    const int64_t deadline = monotonic_ms() + 5000;
    while (active_->load() > 0 && monotonic_ms() < deadline) sleep_ms(20);
}

void Server::handle_connection(int fd, std::string peer) {
    FdGuard guard{fd};
    ResponseWriter writer(fd);
    // Read the request head.
    std::string data;
    char buf[16384];
    size_t head_end = std::string::npos;
    const int64_t deadline = monotonic_ms() + 15000;
    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    auto read_more = [&]() -> bool {
        const int64_t left = deadline - monotonic_ms();
        if (left <= 0) return false;
        if (wait_fd(fd, POLLIN, static_cast<int>(left), nullptr) != 1) return false;
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return n < 0 && (errno == EINTR || errno == EAGAIN);
        data.append(buf, static_cast<size_t>(n));
        return true;
    };
    while ((head_end = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() > (64u << 10)) {
            writer.send(413, "text/plain", "request headers too large\n");
            return;
        }
        if (!read_more()) return;
    }
    Request req;
    req.peer = std::move(peer);
    auto lines = split_lines(std::string_view(data).substr(0, head_end));
    auto request_line = split_ws(lines.empty() ? std::string_view() : lines[0]);
    if (request_line.size() != 3 || request_line[2].substr(0, 5) != "HTTP/") {
        writer.send(400, "text/plain", "malformed request line\n");
        return;
    }
    req.method = std::string(request_line[0]);
    req.target = std::string(request_line[1]);
    const size_t q = req.target.find('?');
    req.path = url_decode(std::string_view(req.target).substr(0, q));
    if (q != std::string::npos) req.query = req.target.substr(q + 1);
    for (size_t i = 1; i < lines.size(); ++i) {
        const size_t colon = lines[i].find(':');
        if (colon == std::string_view::npos) continue;
        req.headers.push_back(
            Header{std::string(trim(lines[i].substr(0, colon))), std::string(trim(lines[i].substr(colon + 1)))});
    }
    if (icontains(req.header("Transfer-Encoding"), "chunked")) {
        writer.send(411, "text/plain", "chunked request bodies are not supported\n");
        return;
    }
    size_t content_length = 0;
    if (auto len = parse_int(req.header("Content-Length"))) {
        if (*len < 0 || static_cast<uint64_t>(*len) > max_body_bytes) {
            writer.send(413, "text/plain", "request body too large\n");
            return;
        }
        content_length = static_cast<size_t>(*len);
    }
    req.body = data.substr(head_end + 4);
    while (req.body.size() < content_length) {
        const size_t before = data.size();
        if (!read_more()) {
            writer.send(408, "text/plain", "incomplete request body\n");
            return;
        }
        req.body.append(data, before, std::string::npos);
    }
    if (req.body.size() > content_length) req.body.resize(content_length);

    const Handler* handler = nullptr;
    bool path_known = false;
    for (const Route& route : routes_) {
        if (route.path != req.path) continue;
        path_known = true;
        if (route.method == req.method || (route.method == "GET" && req.method == "HEAD")) {
            handler = &route.handler;
            break;
        }
    }
    try {
        if (handler) {
            (*handler)(req, writer);
        } else if (path_known) {
            writer.send(405, "text/plain", "method not allowed\n");
        } else if (fallback_) {
            fallback_(req, writer);
        } else {
            writer.send(404, "text/plain", "not found\n");
        }
    } catch (const std::exception& e) {
        if (!writer.sent()) writer.send(500, "text/plain", std::string("internal error: ") + e.what() + "\n");
    }
    if (!writer.sent()) writer.send(500, "text/plain", "handler sent no response\n");
    writer.end_stream();
    ::shutdown(fd, SHUT_WR);
}

}  // namespace sledge::http
