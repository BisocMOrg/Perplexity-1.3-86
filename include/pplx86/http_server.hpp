#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pplx86::http {

struct Request {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

struct Response {
    int status = 200;
    std::string content_type = "application/json";
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
};

inline const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

class Server {
public:
    using Handler = std::function<Response(const Request&)>;

    explicit Server(int num_workers = 32, size_t max_body_bytes = 64 * 1024 * 1024)
        : num_workers_(num_workers), max_body_bytes_(max_body_bytes) {}

    ~Server() { stop(); }

    void set_handler(Handler h) { handler_ = std::move(h); }

    bool start(const std::string& host, int port) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) return false;
        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#ifdef SO_REUSEPORT
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }
        if (::listen(listen_fd_, 512) < 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }

        running_ = true;
        workers_.reserve(num_workers_);
        for (int i = 0; i < num_workers_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
        return true;
    }

    void serve_forever() {
        while (running_) {
            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
            if (cfd < 0) {
                if (!running_) break;
                if (errno == EINTR) continue;
                continue;
            }
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            timeval rtv{10, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            timeval stv{180, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                q_.push(cfd);
            }
            q_cv_.notify_one();
        }
    }

    void stop() {
        if (!running_.exchange(false)) return;
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        q_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        std::lock_guard<std::mutex> lk(q_mu_);
        while (!q_.empty()) {
            ::close(q_.front());
            q_.pop();
        }
    }

private:
    static std::string to_lower(std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static std::string trim(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
        return s.substr(a, b - a);
    }

    static bool send_all(int fd, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    void worker_loop() {
        while (true) {
            int cfd = -1;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() { return !running_ || !q_.empty(); });
                if (!running_ && q_.empty()) return;
                if (q_.empty()) continue;
                cfd = q_.front();
                q_.pop();
            }
            handle_connection(cfd);
            ::close(cfd);
        }
    }

    bool read_more(int fd, std::string& buf) {
        char tmp[16384];
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        return true;
    }

    void handle_connection(int fd) {
        std::string buf;
        buf.reserve(8192);
        while (running_) {
            size_t hdr_end = std::string::npos;
            while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
                if (buf.size() > 128 * 1024) return;
                if (!read_more(fd, buf)) return;
            }

            std::string hdr_block = buf.substr(0, hdr_end);
            buf.erase(0, hdr_end + 4);

            std::istringstream iss(hdr_block);
            std::string req_line;
            if (!std::getline(iss, req_line)) return;
            if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

            std::istringstream rls(req_line);
            Request req;
            std::string target, version;
            if (!(rls >> req.method >> target >> version)) return;

            auto qpos = target.find('?');
            if (qpos == std::string::npos) {
                req.path = target;
            } else {
                req.path = target.substr(0, qpos);
                req.query = target.substr(qpos + 1);
            }

            std::string line;
            while (std::getline(iss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                auto col = line.find(':');
                if (col != std::string::npos) {
                    req.headers[to_lower(trim(line.substr(0, col)))] = trim(line.substr(col + 1));
                }
            }

            if (auto it = req.headers.find("expect"); it != req.headers.end() && to_lower(it->second) == "100-continue") {
                const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
                if (!send_all(fd, cont, std::strlen(cont))) return;
            }

            bool chunked = false;
            if (auto it = req.headers.find("transfer-encoding");
                it != req.headers.end() && to_lower(it->second).find("chunked") != std::string::npos) {
                chunked = true;
            }

            if (chunked) {
                while (true) {
                    size_t crlf = std::string::npos;
                    while ((crlf = buf.find("\r\n")) == std::string::npos) {
                        if (!read_more(fd, buf)) return;
                    }
                    std::string sz_str = buf.substr(0, crlf);
                    buf.erase(0, crlf + 2);
                    size_t chunk_sz = 0;
                    try { chunk_sz = std::stoull(sz_str, nullptr, 16); } catch (...) { return; }
                    if (chunk_sz == 0) {
                        while (buf.size() < 2) { if (!read_more(fd, buf)) return; }
                        buf.erase(0, 2);
                        break;
                    }
                    if (req.body.size() + chunk_sz > max_body_bytes_) return;
                    while (buf.size() < chunk_sz + 2) {
                        if (!read_more(fd, buf)) return;
                    }
                    req.body.append(buf.data(), chunk_sz);
                    buf.erase(0, chunk_sz + 2);
                }
            } else if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
                size_t clen = 0;
                try { clen = std::stoull(it->second); } catch (...) { return; }
                if (clen > max_body_bytes_) {
                    Response r;
                    r.status = 413;
                    r.body = R"({"error":"Payload too large"})";
                    write_response(fd, r, false, req.method == "HEAD");
                    return;
                }
                while (buf.size() < clen) {
                    if (!read_more(fd, buf)) return;
                }
                req.body.assign(buf.data(), clen);
                buf.erase(0, clen);
            }

            bool keep_alive = (version == "HTTP/1.1");
            if (auto it = req.headers.find("connection"); it != req.headers.end()) {
                std::string cv = to_lower(it->second);
                if (cv.find("close") != std::string::npos) keep_alive = false;
                else if (cv.find("keep-alive") != std::string::npos) keep_alive = true;
            }

            Response resp;
            if (handler_) {
                try {
                    resp = handler_(req);
                } catch (const std::exception& e) {
                    resp.status = 500;
                    resp.content_type = "application/json";
                    resp.body = std::string(R"({"error":")") + e.what() + R"("})";
                }
            } else {
                resp.status = 404;
                resp.body = R"({"error":"not found"})";
            }

            if (!write_response(fd, resp, keep_alive, req.method == "HEAD")) return;
            if (!keep_alive) return;
        }
    }

    static bool write_response(int fd, const Response& resp, bool keep_alive, bool head_only) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << resp.status << " " << status_text(resp.status) << "\r\n";
        oss << "Content-Type: " << resp.content_type << "\r\n";
        oss << "Content-Length: " << resp.body.size() << "\r\n";
        oss << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n";
        for (const auto& [k, v] : resp.headers) {
            oss << k << ": " << v << "\r\n";
        }
        oss << "\r\n";
        std::string hdr = oss.str();
        if (!send_all(fd, hdr.data(), hdr.size())) return false;
        if (!head_only && !resp.body.empty()) {
            if (!send_all(fd, resp.body.data(), resp.body.size())) return false;
        }
        return true;
    }

    int num_workers_;
    size_t max_body_bytes_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    Handler handler_;
    std::vector<std::thread> workers_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::queue<int> q_;
};

}  // namespace pplx86::http
