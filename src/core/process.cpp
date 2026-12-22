#include "core/process.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <mutex>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "core/util.hpp"

extern char** environ;

namespace sledge::proc {

namespace {

bool make_pipe(int fds[2]) {
#if defined(__linux__) || defined(__ANDROID__)
    return ::pipe2(fds, O_CLOEXEC) == 0;
#else
    if (::pipe(fds) != 0) return false;
    ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    return true;
#endif
}

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

void set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

void kill_group(pid_t pid) {
    ::kill(-pid, SIGKILL);
    ::kill(pid, SIGKILL);
}

}  // namespace

void ignore_sigpipe() {
    static std::once_flag once;
    std::call_once(once, [] { ::signal(SIGPIPE, SIG_IGN); });
}

std::string Result::describe() const {
    if (spawn_failed) return "failed to start: " + err;
    if (timed_out) return strf("timed out after %lld ms", static_cast<long long>(elapsed_ms));
    if (cancelled) return "cancelled";
    if (signal) return strf("killed by signal %d", signal);
    return strf("exit %d", exit_code);
}

std::string resolve_shell_path(std::string_view termux_prefix) {
    if (!termux_prefix.empty()) {
        std::string termux_sh = path_join(path_join(termux_prefix, "bin"), "sh");
        if (is_executable_file(termux_sh)) return termux_sh;
    }
    return is_executable_file("/system/bin/sh") ? "/system/bin/sh" : "/bin/sh";
}

std::string resolve_shell_path() { return resolve_shell_path(env("PREFIX")); }

std::string shell_path() { return resolve_shell_path(); }

Result shell(std::string_view command, const Options& options) {
    return run({shell_path(), "-c", std::string(command)}, options);
}

Result run(const std::vector<std::string>& argv, const Options& opt) {
    ignore_sigpipe();
    Result r;
    const int64_t start = monotonic_ms();
    if (argv.empty()) {
        r.spawn_failed = true;
        r.err = "empty command";
        return r;
    }

    const bool capture_out = opt.stdout_fd < 0;
    const bool separate_err = !opt.merge_stderr || !capture_out;
    const bool feed_stdin = !opt.stdin_data.empty() && opt.stdin_fd < 0;

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    int in_pipe[2] = {-1, -1};
    auto cleanup_all = [&] {
        for (int* p : {out_pipe, err_pipe, in_pipe}) {
            close_fd(p[0]);
            close_fd(p[1]);
        }
    };
    if ((capture_out && !make_pipe(out_pipe)) || (separate_err && !make_pipe(err_pipe)) ||
        (feed_stdin && !make_pipe(in_pipe))) {
        cleanup_all();
        r.spawn_failed = true;
        r.err = std::string("pipe: ") + std::strerror(errno);
        return r;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (feed_stdin) {
        posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);
    } else if (opt.stdin_fd >= 0) {
        posix_spawn_file_actions_adddup2(&actions, opt.stdin_fd, STDIN_FILENO);
    } else {
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    }
    const int child_out = capture_out ? out_pipe[1] : opt.stdout_fd;
    posix_spawn_file_actions_adddup2(&actions, child_out, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, separate_err ? err_pipe[1] : child_out, STDERR_FILENO);

    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    sigset_t empty_mask;
    sigemptyset(&empty_mask);
    sigset_t default_signals;
    sigemptyset(&default_signals);
    for (int s : {SIGPIPE, SIGINT, SIGTERM, SIGQUIT, SIGHUP, SIGCHLD}) sigaddset(&default_signals, s);
    posix_spawnattr_setsigmask(&attr, &empty_mask);
    posix_spawnattr_setsigdefault(&attr, &default_signals);
    posix_spawnattr_setpgroup(&attr, 0);
    posix_spawnattr_setflags(&attr, static_cast<short>(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK |
                                                       POSIX_SPAWN_SETSIGDEF));

    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const std::string& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);

    pid_t pid = -1;
    const int spawn_rc = ::posix_spawnp(&pid, cargv[0], &actions, &attr, cargv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    close_fd(out_pipe[1]);
    close_fd(err_pipe[1]);
    close_fd(in_pipe[0]);
    if (spawn_rc != 0) {
        cleanup_all();
        r.spawn_failed = true;
        r.err = argv[0] + ": " + std::strerror(spawn_rc);
        r.exit_code = 127;
        r.elapsed_ms = monotonic_ms() - start;
        return r;
    }

    for (int fd : {out_pipe[0], err_pipe[0], in_pipe[1]}) {
        if (fd >= 0) set_nonblocking(fd);
    }

    const int64_t deadline = opt.timeout_ms > 0 ? start + opt.timeout_ms : INT64_MAX;
    int64_t drain_deadline = INT64_MAX;  // set once the child has been killed
    bool killed = false;
    size_t stdin_off = 0;
    char buf[65536];

    auto kill_child = [&] {
        if (!killed) {
            kill_group(pid);
            killed = true;
            drain_deadline = monotonic_ms() + 1000;
        }
    };

    auto read_stream = [&](int& fd, std::string& sink, bool is_stdout) {
        while (true) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                const std::string_view chunk(buf, static_cast<size_t>(n));
                if (is_stdout && opt.on_output && !killed && !opt.on_output(chunk)) kill_child();
                if (sink.size() < opt.max_output) {
                    const size_t take = std::min(chunk.size(), opt.max_output - sink.size());
                    sink.append(chunk.substr(0, take));
                    if (take < chunk.size()) r.truncated = true;
                } else {
                    r.truncated = true;
                }
                continue;
            }
            if (n == 0) {
                close_fd(fd);
                return;
            }
            if (errno == EINTR) continue;
            if (errno != EAGAIN && errno != EWOULDBLOCK) close_fd(fd);
            return;
        }
    };

    while (out_pipe[0] >= 0 || err_pipe[0] >= 0 || in_pipe[1] >= 0) {
        const int64_t now = monotonic_ms();
        if (opt.cancel && opt.cancel->load() && !killed) {
            r.cancelled = true;
            kill_child();
        }
        if (now >= deadline && !killed) {
            r.timed_out = true;
            kill_child();
        }
        if (killed && now >= drain_deadline) break;  // grandchildren holding the pipe

        pollfd fds[3];
        nfds_t nfds = 0;
        int out_idx = -1, err_idx = -1, in_idx = -1;
        if (out_pipe[0] >= 0) {
            out_idx = static_cast<int>(nfds);
            fds[nfds++] = pollfd{out_pipe[0], POLLIN, 0};
        }
        if (err_pipe[0] >= 0) {
            err_idx = static_cast<int>(nfds);
            fds[nfds++] = pollfd{err_pipe[0], POLLIN, 0};
        }
        if (in_pipe[1] >= 0) {
            in_idx = static_cast<int>(nfds);
            fds[nfds++] = pollfd{in_pipe[1], POLLOUT, 0};
        }
        int64_t wait = std::min<int64_t>(100, (killed ? drain_deadline : deadline) - now);
        if (wait < 0) wait = 0;
        const int pr = ::poll(fds, nfds, static_cast<int>(wait));
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        if (in_idx >= 0 && fds[in_idx].revents) {
            if (fds[in_idx].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                close_fd(in_pipe[1]);
            } else {
                const ssize_t n = ::write(in_pipe[1], opt.stdin_data.data() + stdin_off,
                                          std::min<size_t>(65536, opt.stdin_data.size() - stdin_off));
                if (n > 0) {
                    stdin_off += static_cast<size_t>(n);
                    if (stdin_off >= opt.stdin_data.size()) close_fd(in_pipe[1]);
                } else if (n < 0 && errno != EAGAIN && errno != EINTR) {
                    close_fd(in_pipe[1]);
                }
            }
        }
        if (out_idx >= 0 && fds[out_idx].revents) read_stream(out_pipe[0], r.out, true);
        if (err_idx >= 0 && fds[err_idx].revents) read_stream(err_pipe[0], separate_err ? r.err : r.out, false);
    }
    cleanup_all();

    // Reap. A child may close its pipes and keep running, so keep honoring the deadline.
    int status = 0;
    while (true) {
        const pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        if (w < 0 && errno != EINTR) {
            status = 0;
            break;
        }
        const int64_t now = monotonic_ms();
        if (opt.cancel && opt.cancel->load() && !killed) {
            r.cancelled = true;
            kill_child();
        }
        if (now >= deadline && !killed) {
            r.timed_out = true;
            kill_child();
        }
        if (killed && now >= drain_deadline + 2000) {
            ::waitpid(pid, &status, 0);
            break;
        }
        sleep_ms(5);
    }

    if (WIFEXITED(status)) {
        r.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        r.signal = WTERMSIG(status);
        r.exit_code = -1;
    }
    r.elapsed_ms = monotonic_ms() - start;
    return r;
}

}  // namespace sledge::proc
