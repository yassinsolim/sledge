// HTTP/1.1 over POSIX sockets: a client for local model servers, an embedded
// server for the dashboard, and helpers shared by both (URL parsing, chunked
// transfer decoding, Server-Sent Events).
//
// `https://` URLs are fetched through a `curl` subprocess so the Android binary
// does not need to bundle TLS or a CA store.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sledge::http {

struct Header {
    std::string name;
    std::string value;
};
using Headers = std::vector<Header>;

std::string find_header(const Headers& headers, std::string_view name);

struct Url {
    std::string scheme;  // "http" or "https"
    std::string host;    // without IPv6 brackets
    int port = 0;
    std::string target;  // path + query, always starts with '/'

    std::string host_port() const;  // for the Host header
    std::string origin() const;     // scheme://host[:port]
};
std::optional<Url> parse_url(std::string_view url, std::string* error = nullptr);

std::string url_decode(std::string_view s);
std::string url_encode(std::string_view s);
std::map<std::string, std::string> parse_query(std::string_view query);

// ---- client -------------------------------------------------------------------

struct Response {
    int status = 0;
    Headers headers;
    std::string body;   // full body, or the error body when streaming a non-2xx reply
    std::string error;  // transport-level failure (empty on success)
    bool cancelled = false;

    bool ok() const { return error.empty() && status >= 200 && status < 300; }
    std::string header(std::string_view name) const { return find_header(headers, name); }
};

struct RequestOptions {
    int connect_timeout_ms = 10000;
    int idle_timeout_ms = 600000;  // max silence while waiting for bytes
    // When set, 2xx response bodies are delivered incrementally here instead of
    // being collected in Response::body. Return false to abort the transfer.
    std::function<bool(std::string_view)> on_body;
    const std::atomic<bool>* cancel = nullptr;
    std::string curl_path = "curl";
};

Response request(std::string_view method, std::string_view url, const Headers& headers,
                 std::string_view body, const RequestOptions& options = {});

// ---- incremental decoders -----------------------------------------------------------

class ChunkedDecoder {
public:
    // Appends decoded payload bytes to `out`. Returns false on malformed input.
    bool feed(std::string_view in, std::string& out);
    bool done() const { return state_ == State::Done; }

private:
    enum class State { Size, Data, DataCr, DataLf, Trailer, Done };
    State state_ = State::Size;
    std::string line_;
    uint64_t remaining_ = 0;
};

struct SseEvent {
    std::string event;  // empty means "message"
    std::string data;
    std::string id;
};

class SseParser {
public:
    // Calls `on_event` for each complete event. Stops early if it returns false.
    bool feed(std::string_view chunk, const std::function<bool(const SseEvent&)>& on_event);

private:
    std::string buffer_;
    SseEvent pending_;
    bool has_data_ = false;
};

// ---- server -------------------------------------------------------------------

struct Request {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    Headers headers;
    std::string body;
    std::string peer;

    std::string header(std::string_view name) const { return find_header(headers, name); }
    std::string param(std::string_view name) const;
};

class ResponseWriter {
public:
    explicit ResponseWriter(int fd) : fd_(fd) {}

    void send(int status, std::string_view content_type, std::string_view body, const Headers& extra = {});
    void send_json(int status, std::string_view json_body) { send(status, "application/json", json_body); }

    // Chunked streaming response (used for Server-Sent Events).
    bool begin_stream(int status, std::string_view content_type, const Headers& extra = {});
    bool write_chunk(std::string_view data);
    bool send_event(std::string_view event, std::string_view data);
    void end_stream();

    bool sent() const { return sent_; }
    bool alive() const { return alive_; }

private:
    bool write_all(std::string_view data);

    int fd_;
    bool sent_ = false;
    bool streaming_ = false;
    bool alive_ = true;
    std::mutex write_mutex_;
};

using Handler = std::function<void(const Request&, ResponseWriter&)>;

class Server {
public:
    Server() = default;
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    void route(std::string method, std::string path, Handler handler);
    void set_fallback(Handler handler) { fallback_ = std::move(handler); }

    bool listen(const std::string& host, int port, std::string* error);
    int port() const { return port_; }
    // Accepts connections until `stop` becomes true. One thread per connection.
    void run(const std::atomic<bool>& stop);

    size_t max_body_bytes = 8u << 20;
    int max_connections = 64;
    // Runs once when `stop` is observed, before waiting for in-flight requests.
    std::function<void()> on_stop;

private:
    void handle_connection(int fd, std::string peer);

    struct Route {
        std::string method;
        std::string path;
        Handler handler;
    };
    std::vector<Route> routes_;
    Handler fallback_;
    int listen_fd_ = -1;
    int port_ = 0;
    std::shared_ptr<std::atomic<int>> active_ = std::make_shared<std::atomic<int>>(0);
};

const char* status_text(int status);

}  // namespace sledge::http
