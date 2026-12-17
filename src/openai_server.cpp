#include "homeengine/openai_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <random>
#include <thread>

namespace homeengine::server {

namespace {

// ---------- base64 ----------
const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string b64_encode(std::string_view in) {
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < in.size(); i += 3) {
        const unsigned a = static_cast<unsigned char>(in[i]);
        const unsigned b = i + 1 < in.size() ? static_cast<unsigned char>(in[i + 1]) : 0;
        const unsigned c = i + 2 < in.size() ? static_cast<unsigned char>(in[i + 2]) : 0;
        out.push_back(kB64[a >> 2]);
        out.push_back(kB64[((a & 3) << 4) | (b >> 4)]);
        out.push_back(i + 1 < in.size() ? kB64[((b & 15) << 2) | (c >> 6)] : '=');
        out.push_back(i + 2 < in.size() ? kB64[c & 63] : '=');
    }
    return out;
}

int b64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::string b64_decode(std::string_view in) {
    std::string out;
    int acc = 0, bits = 0;
    for (char c : in) {
        const int v = b64_value(c);
        if (v < 0) break;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ---------- HTTP ----------
struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;  // lower-cased keys
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    bool sse = false;  // stream body incrementally, then close
};

bool send_all(int fd, const std::string& data) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

bool read_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[16384];
    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<std::size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (header_end == std::string::npos && buf.size() > 4 * 1024 * 1024) return false;
    }
    // Append a synthetic CRLF so the final header line (which loses its CRLF to the
    // "\r\n\r\n" delimiter) is still returned by read_line.
    const std::string head = buf.substr(0, header_end) + "\r\n";
    std::size_t pos = 0;
    auto read_line = [&](std::string& line) {
        const auto nl = head.find("\r\n", pos);
        if (nl == std::string::npos) return false;
        line = head.substr(pos, nl - pos);
        pos = nl + 2;
        return true;
    };
    std::string line;
    if (!read_line(line)) return false;
    {
        const std::size_t sp1 = line.find(' ');
        const std::size_t sp2 = line.rfind(' ');
        if (sp1 == std::string::npos || sp2 == sp1) return false;
        req.method = line.substr(0, sp1);
        req.path = line.substr(sp1 + 1, sp2 - sp1 - 1);
    }
    while (read_line(line)) {
        if (line.empty()) break;
        const auto colon = line.find(':');
        if (colon != std::string::npos)
            req.headers[to_lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    }
    std::size_t content_length = 0;
    bool chunked = false;
    if (auto it = req.headers.find("content-length"); it != req.headers.end())
        content_length = static_cast<std::size_t>(std::stoull(it->second));
    if (auto it = req.headers.find("transfer-encoding"); it != req.headers.end() &&
        to_lower(it->second).find("chunked") != std::string::npos)
        chunked = true;

    const std::size_t body_start = header_end + 4;
    req.body = buf.substr(body_start);
    if (chunked) {
        while (true) {
            std::size_t p = 0;
            bool complete = false;
            std::string decoded;
            while (true) {
                const auto nl = req.body.find("\r\n", p);
                if (nl == std::string::npos) break;
                const unsigned long size = std::strtoul(req.body.substr(p, nl - p).c_str(), nullptr, 16);
                if (size == 0) { complete = true; break; }
                if (nl + 2 + size + 2 > req.body.size()) break;
                decoded.append(req.body, nl + 2, size);
                p = nl + 2 + size + 2;
            }
            if (complete) { req.body = std::move(decoded); break; }
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            req.body.append(tmp, static_cast<std::size_t>(n));
        }
    } else {
        while (req.body.size() < content_length) {
            const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            req.body.append(tmp, static_cast<std::size_t>(n));
        }
        req.body.resize(content_length);
    }
    return true;
}

std::string status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

HttpResponse json_error(int status, const std::string& message, const std::string& type = "invalid_request_error") {
    HttpResponse r;
    r.status = status;
    r.body = json::Value::object({{"error", json::Value::object({
        {"message", json::Value::string(message)},
        {"type", json::Value::string(type)},
        {"code", json::Value::integer(status)},
    })}}).dump();
    return r;
}

std::string http_serialize(const HttpResponse& r, bool keep_alive) {
    std::string out = "HTTP/1.1 " + std::to_string(r.status) + " " + status_text(r.status) + "\r\n";
    out += "Content-Type: " + r.content_type + "\r\n";
    if (r.sse) {
        out += "Cache-Control: no-cache\r\n";
        out += "Connection: close\r\n\r\n";
    } else {
        out += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
        out += std::string("Connection: ") + (keep_alive ? "keep-alive" : "close") + "\r\n\r\n";
        out += r.body;
    }
    return out;
}

std::uint32_t rng_next(std::uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// log(sum(exp(v))) over a full row, used only for the diagnostic raw value.
float logsumexp_row(const std::vector<float>& v) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (float f : v) max_v = std::max(max_v, f);
    if (!std::isfinite(max_v)) return -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (float f : v) sum += std::exp(static_cast<double>(f - max_v));
    return max_v + static_cast<float>(std::log(sum));
}

// Shared body of the host sampler. `capture` is null on the fast path, so
// standard serving executes the same instructions it always did.
std::int32_t sample_impl(const std::vector<float>& logits,
                         const SamplingParams& params,
                         const std::vector<int>& token_counts,
                         std::uint32_t& rng_state,
                         training::TokenCapture* capture) {
    std::vector<float> x(logits);
    const std::size_t vocab = x.size();
    const bool counts_ok = token_counts.size() == vocab;
    for (std::size_t i = 0; i < vocab; ++i) {
        if (counts_ok && (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f)) {
            const int c = token_counts[i];
            if (c > 0) x[i] -= params.presence_penalty + params.frequency_penalty * static_cast<float>(c);
        }
    }
    const bool want_capture = capture != nullptr && params.logprobs;
    const float raw_lse =
        want_capture && params.raw_logprobs ? logsumexp_row(logits)
                                           : -std::numeric_limits<float>::infinity();
    auto finish = [&](std::int32_t tok, float processed) {
        if (!want_capture) return tok;
        capture->token_id = tok;
        capture->top.clear();
        // A greedy draw is a point mass: the support is the single argmax, so
        // claiming a wider top-k would invent probability that does not exist.
        capture->processed_logprob = processed;
        if (params.raw_logprobs) {
            capture->raw_logprob = logits[static_cast<std::size_t>(tok)] - raw_lse;
            capture->raw_valid = true;
        }
        return tok;
    };

    if (params.temperature <= 0.0f) {
        std::int32_t best = 0;
        float best_v = x[0];
        for (std::size_t i = 1; i < vocab; ++i)
            if (x[i] > best_v) { best_v = x[i]; best = static_cast<std::int32_t>(i); }
        const std::int32_t tok = finish(best, 0.0f);
        if (want_capture && params.top_logprobs > 0) capture->top.push_back({best, 0.0f});
        return tok;
    }
    std::vector<std::int32_t> idx(vocab);
    for (std::size_t i = 0; i < vocab; ++i) idx[i] = static_cast<std::int32_t>(i);
    if (params.top_k > 0 && static_cast<std::size_t>(params.top_k) < vocab) {
        std::partial_sort(idx.begin(), idx.begin() + params.top_k, idx.end(),
                          [&](std::int32_t a, std::int32_t b) { return x[a] > x[b]; });
        idx.resize(static_cast<std::size_t>(params.top_k));
    }
    float max_v = -std::numeric_limits<float>::infinity();
    for (auto i : idx) max_v = std::max(max_v, x[i] / params.temperature);
    double sum = 0.0;
    std::vector<double> probs(idx.size());
    for (std::size_t j = 0; j < idx.size(); ++j) {
        probs[j] = std::exp(static_cast<double>(x[idx[j]] / params.temperature - max_v));
        sum += probs[j];
    }
    std::vector<std::size_t> order(idx.size());
    for (std::size_t j = 0; j < order.size(); ++j) order[j] = j;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return probs[a] > probs[b]; });
    std::vector<std::int32_t> kept;
    std::vector<double> kept_probs;
    double kept_sum = 0.0;
    double cum = 0.0;
    for (std::size_t j = 0; j < order.size(); ++j) {
        kept.push_back(idx[order[j]]);
        kept_probs.push_back(probs[order[j]]);
        kept_sum += probs[order[j]];
        cum += probs[order[j]] / sum;
        if (params.top_p < 1.0f && cum >= params.top_p) break;
    }
    const double r = static_cast<double>(rng_next(rng_state)) / 4294967296.0;
    double acc = 0.0;
    std::size_t drawn = kept.size() - 1;
    for (std::size_t j = 0; j < kept.size(); ++j) {
        acc += kept_probs[j] / kept_sum;
        if (r < acc) { drawn = j; break; }
    }
    if (want_capture) {
        // Renormalised over the retained support, which is what the draw used.
        const float log_kept_sum = static_cast<float>(std::log(kept_sum));
        finish(kept[drawn], static_cast<float>(std::log(kept_probs[drawn])) - log_kept_sum);
        const std::size_t n = std::min<std::size_t>(
            static_cast<std::size_t>(params.top_logprobs), kept.size());
        for (std::size_t j = 0; j < n; ++j)
            capture->top.push_back(
                {kept[j], static_cast<float>(std::log(kept_probs[j])) - log_kept_sum});
        return kept[drawn];
    }
    return kept[drawn];
}

}  // namespace

std::int32_t sample_token(const std::vector<float>& logits,
                          const SamplingParams& params,
                          const std::vector<int>& token_counts,
                          std::uint32_t& rng_state) {
    return sample_impl(logits, params, token_counts, rng_state, nullptr);
}

std::int32_t sample_token_captured(const std::vector<float>& logits,
                                   const SamplingParams& params,
                                   const std::vector<int>& token_counts,
                                   std::uint32_t& rng_state,
                                   training::TokenCapture& capture) {
    return sample_impl(logits, params, token_counts, rng_state, &capture);
}

training::TokenScore score_token_from_logits(const std::vector<float>& logits,
                                             std::int32_t target_token_id,
                                             const SamplingParams& params,
                                             const std::vector<int>& token_counts) {
    if (logits.empty()) throw std::invalid_argument("score_token_from_logits: logits must be non-empty");
    const std::size_t vocab = logits.size();
    if (target_token_id < 0 || static_cast<std::size_t>(target_token_id) >= vocab) {
        throw std::out_of_range("score_token_from_logits: target_token_id out of range: " +
                                std::to_string(target_token_id));
    }

    training::TokenScore out;
    out.token_id = target_token_id;
    out.target_logit = logits[static_cast<std::size_t>(target_token_id)];
    const float raw_lse = logsumexp_row(logits);
    out.raw_logprob = out.target_logit - raw_lse;

    std::vector<float> x(logits);
    const bool counts_ok = token_counts.size() == vocab;
    if (counts_ok && (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f)) {
        for (std::size_t i = 0; i < vocab; ++i) {
            const int c = token_counts[i];
            if (c > 0) x[i] -= params.presence_penalty + params.frequency_penalty * static_cast<float>(c);
        }
    }

    std::int32_t best = 0;
    float best_v = x[0];
    for (std::size_t i = 1; i < vocab; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best = static_cast<std::int32_t>(i);
        }
    }
    out.argmax_token_id = best;

    if (params.temperature <= 0.0f) {
        out.in_support = (target_token_id == best);
        out.processed_logprob = out.in_support ? 0.0f : -std::numeric_limits<float>::infinity();
        if (params.top_logprobs > 0) out.top.push_back({best, 0.0f});
        return out;
    }

    if (params.top_k <= 0 && params.top_p >= 1.0f) {
        const double inv_t = 1.0 / static_cast<double>(params.temperature);
        const double max_v = static_cast<double>(best_v) * inv_t;
        double sum = 0.0;
        for (std::size_t i = 0; i < vocab; ++i) {
            sum += std::exp(static_cast<double>(x[i]) * inv_t - max_v);
        }
        const double lse = max_v + std::log(sum);
        out.in_support = true;
        out.processed_logprob =
            static_cast<float>(static_cast<double>(x[static_cast<std::size_t>(target_token_id)]) * inv_t - lse);
        if (params.top_logprobs > 0) {
            const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(params.top_logprobs), vocab);
            std::vector<std::int32_t> idx(vocab);
            for (std::size_t i = 0; i < vocab; ++i) idx[i] = static_cast<std::int32_t>(i);
            std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(n), idx.end(),
                              [&](std::int32_t a, std::int32_t b) {
                                  if (x[a] != x[b]) return x[a] > x[b];
                                  return a < b;
                              });
            out.top.reserve(n);
            for (std::size_t j = 0; j < n; ++j) {
                const std::int32_t id = idx[j];
                out.top.push_back({id, static_cast<float>(static_cast<double>(x[id]) * inv_t - lse)});
            }
        }
        return out;
    }

    std::vector<std::int32_t> idx(vocab);
    for (std::size_t i = 0; i < vocab; ++i) idx[i] = static_cast<std::int32_t>(i);
    if (params.top_k > 0 && static_cast<std::size_t>(params.top_k) < vocab) {
        std::partial_sort(idx.begin(), idx.begin() + params.top_k, idx.end(),
                          [&](std::int32_t a, std::int32_t b) { return x[a] > x[b]; });
        idx.resize(static_cast<std::size_t>(params.top_k));
    }
    float max_v = -std::numeric_limits<float>::infinity();
    for (auto i : idx) max_v = std::max(max_v, x[i] / params.temperature);
    double sum = 0.0;
    std::vector<double> probs(idx.size());
    for (std::size_t j = 0; j < idx.size(); ++j) {
        probs[j] = std::exp(static_cast<double>(x[idx[j]] / params.temperature - max_v));
        sum += probs[j];
    }
    std::vector<std::size_t> order(idx.size());
    for (std::size_t j = 0; j < order.size(); ++j) order[j] = j;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return probs[a] > probs[b]; });

    double kept_sum = 0.0;
    double cum = 0.0;
    std::size_t keep_count = 0;
    double target_prob = 0.0;
    bool found = false;
    for (std::size_t j = 0; j < order.size(); ++j) {
        const std::int32_t tok = idx[order[j]];
        const double p = probs[order[j]];
        kept_sum += p;
        cum += p / sum;
        ++keep_count;
        if (tok == target_token_id) {
            found = true;
            target_prob = p;
        }
        if (params.top_p < 1.0f && cum >= params.top_p) break;
    }

    const float log_kept_sum = static_cast<float>(std::log(kept_sum));
    out.in_support = found;
    out.processed_logprob = found ? (static_cast<float>(std::log(target_prob)) - log_kept_sum)
                                  : -std::numeric_limits<float>::infinity();
    if (params.top_logprobs > 0) {
        const std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(params.top_logprobs), keep_count);
        out.top.reserve(n);
        for (std::size_t j = 0; j < n; ++j) {
            out.top.push_back(
                {idx[order[j]], static_cast<float>(std::log(probs[order[j]]) - log_kept_sum)});
        }
    }
    return out;
}

training::TrajectoryScoreResult IServingBackend::score_trajectory(
    const training::TrajectoryScoreRequest& request) {
    if (request.prompt_token_ids.empty()) {
        throw std::invalid_argument("score_trajectory: prompt_token_ids must be non-empty");
    }
    if (request.target_token_ids.empty()) {
        throw std::invalid_argument("score_trajectory: target_token_ids must be non-empty");
    }
    const int vocab = vocab_size();
    for (std::int32_t tok : request.prompt_token_ids) {
        if (tok < 0 || tok >= vocab) {
            throw std::out_of_range("score_trajectory: prompt token id out of range");
        }
    }
    for (std::int32_t tok : request.target_token_ids) {
        if (tok < 0 || tok >= vocab) {
            throw std::out_of_range("score_trajectory: target token id out of range");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto session = create_session(request.context_limit);
    struct SessionGuard {
        IServingBackend* b;
        std::unique_ptr<Session> s;
        ~SessionGuard() { if (s) { b->destroy_session(*s); s.release(); } }
    } guard{this, std::move(session)};

    training::TrajectoryScoreResult result;
    result.policy_id = guard.s->policy_id();
    result.policy_name = guard.s->policy_name();
    result.policy_generation = guard.s->policy_generation();
    result.mode_used = request.mode;
    if (request.require_policy && result.policy_id != request.expected_policy_id) {
        throw training::PolicyMismatchError(
            "policy mismatch: expected '" + request.expected_policy_id + "', active '" +
            result.policy_id + "'");
    }

    SamplingParams sp;
    sp.temperature = request.temperature;
    sp.top_k = request.top_k > 0 ? request.top_k : 0;
    sp.top_p = request.top_p;
    sp.presence_penalty = request.presence_penalty;
    sp.frequency_penalty = request.frequency_penalty;
    sp.top_logprobs = std::clamp(request.top_logprobs, 0, training::CaptureOptions::kMaxTopLogprobs);
    std::vector<int> counts(static_cast<std::size_t>(vocab), 0);

    const std::size_t n_targets = request.target_token_ids.size();
    result.scores.reserve(n_targets);

    const auto prefill_start = std::chrono::steady_clock::now();
    std::vector<float> logits = forward_last_logits(*guard.s, request.prompt_token_ids);
    const auto prefill_end = std::chrono::steady_clock::now();
    result.prefill_ms = std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();

    const auto score_start = std::chrono::steady_clock::now();
    result.scores.push_back(score_token_from_logits(logits, request.target_token_ids[0], sp, counts));
    if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) {
        ++counts[static_cast<std::size_t>(request.target_token_ids[0])];
    }
    for (std::size_t t = 1; t < n_targets; ++t) {
        logits = forward_last_logits(*guard.s, {request.target_token_ids[t - 1]});
        result.scores.push_back(score_token_from_logits(logits, request.target_token_ids[t], sp, counts));
        if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) {
            ++counts[static_cast<std::size_t>(request.target_token_ids[t])];
        }
    }
    const auto end = std::chrono::steady_clock::now();
    result.score_ms = std::chrono::duration<double, std::milli>(end - score_start).count();
    result.total_ms = std::chrono::duration<double, std::milli>(end - t0).count();
    return result;
}

// The device readout can serve any request whose retained support is reproducible from a
// per-shard reduction: penalties rewrite the row before selection, a raw log-probability
// needs an untempered normaliser, and nucleus truncation needs the whole row ordered.
// Everything else -- temperature, top-k inside the reserved width, captured log-probs --
// is decided on the device, and the backend refuses the rest per step.
bool device_readout_eligible(const SamplingParams& params) {
    return params.presence_penalty == 0.0f && params.frequency_penalty == 0.0f &&
           !params.raw_logprobs;
}

std::pair<std::string, std::string> split_reasoning(const std::string& raw) {
    // Generated text (the prompt already emitted the think-open tag): when a
    // think-close tag is present, everything before it is reasoning; otherwise the
    // whole text is content (thinking disabled or already closed in the prompt).
    constexpr std::string_view kOpen = "\x3c\x74\x68\x69\x6e\x6b\x3e";  // think-open special token text
    constexpr std::string_view kClose = "</think>";
    const auto close = raw.find(kClose);
    if (close == std::string::npos) return {"", raw};
    std::size_t start = 0;
    if (raw.compare(0, kOpen.size(), kOpen) == 0) start = kOpen.size();
    return {raw.substr(start, close - start), raw.substr(close + kClose.size())};
}

json::Value parse_tool_calls(std::string& raw) {
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    std::vector<json::Value> calls;
    std::string cleaned;
    std::size_t pos = 0;
    while (true) {
        const auto open = raw.find(kOpen, pos);
        if (open == std::string::npos) { cleaned += raw.substr(pos); break; }
        cleaned += raw.substr(pos, open - pos);
        const auto close = raw.find(kClose, open + kOpen.size());
        if (close == std::string::npos) break;
        const std::string block = raw.substr(open + kOpen.size(), close - open - kOpen.size());
        pos = close + kClose.size();

        std::string name;
        std::map<std::string, json::Value> args;
        const auto fn_open = block.find("<function=");
        if (fn_open != std::string::npos) {
            const auto name_start = fn_open + 10;
            const auto gt = block.find('>', name_start);
            if (gt != std::string::npos) name = block.substr(name_start, gt - name_start);
        }
        std::size_t pp = 0;
        while (true) {
            const auto p_open = block.find("<parameter=", pp);
            if (p_open == std::string::npos) break;
            const auto name_start = p_open + 11;
            const auto gt = block.find('>', name_start);
            if (gt == std::string::npos) break;
            const std::string arg_name = block.substr(name_start, gt - name_start);
            const auto p_close = block.find("</parameter>", gt + 1);
            if (p_close == std::string::npos) break;
            std::string value = block.substr(gt + 1, p_close - gt - 1);
            if (!value.empty() && value.front() == '\n') value.erase(value.begin());
            if (!value.empty() && value.back() == '\n') value.pop_back();
            json::Value parsed;
            try {
                parsed = json::Value::parse(value);
            } catch (...) {
                parsed = json::Value::string(value);
            }
            args[arg_name] = std::move(parsed);
            pp = p_close + 12;
        }
        calls.push_back(json::Value::object({
            {"id", json::Value::string("call_" + std::to_string(calls.size() + 1))},
            {"type", json::Value::string("function")},
            {"function", json::Value::object({
                {"name", json::Value::string(name)},
                {"arguments", json::Value::string(json::Value::object(args).dump())},
            })},
        }));
    }
    raw = trim(cleaned);
    return json::Value::array(std::move(calls));
}

// ---------- server ----------
struct OpenaiServer::Impl {
    OpenaiServerConfig cfg;
    int listen_fd = -1;
    std::atomic<bool> running{false};
    std::thread accept_thread;
    std::vector<std::thread> workers;
    std::queue<int> conn_queue;
    std::mutex queue_mu;
    std::condition_variable queue_cv;
    std::mutex metrics_mu;
    std::ofstream metrics;
    std::mutex backend_mu;  // serializes model forward (single-instance serving)
    std::atomic<int> active_requests{0};

    struct GenMetrics {
        double prefill_ms = 0;
        double ttft_ms = 0;
        double total_ms = 0;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        std::string finish_reason = "stop";
        bool error = false;
        std::string error_message;
    };

    explicit Impl(OpenaiServerConfig c) : cfg(std::move(c)) {
        if (!cfg.backend) throw std::runtime_error("openai_server: backend required");
        if (!cfg.metrics_log_path.empty()) {
            metrics.open(cfg.metrics_log_path, std::ios::app);
            if (!metrics) throw std::runtime_error("openai_server: cannot open metrics log " + cfg.metrics_log_path);
        }
    }

    ~Impl() { stop(); }

    void log_metrics(const std::string& id, bool stream, const GenMetrics& m) {
        if (!metrics.is_open()) return;
        std::lock_guard<std::mutex> lock(metrics_mu);
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const double ts = static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(now).count()) / 1000.0;
        json::Value rec = json::Value::object({
            {"ts", json::Value::number(ts)},
            {"id", json::Value::string(id)},
            {"model", json::Value::string(cfg.backend->model_id())},
            {"backend", json::Value::string(cfg.backend->backend_name())},
            {"stream", json::Value::boolean(stream)},
            {"prompt_tokens", json::Value::integer(m.prompt_tokens)},
            {"completion_tokens", json::Value::integer(m.completion_tokens)},
            {"finish_reason", json::Value::string(m.finish_reason)},
            {"prefill_ms", json::Value::number(m.prefill_ms)},
            {"prefill_tok_s", json::Value::number(m.prefill_ms > 0
                                                        ? 1000.0 * m.prompt_tokens / m.prefill_ms
                                                        : 0.0)},
            {"ttft_ms", json::Value::number(m.ttft_ms)},
            {"total_ms", json::Value::number(m.total_ms)},
            {"decode_tok_s", json::Value::number(m.total_ms > m.ttft_ms && m.completion_tokens > 1
                                                     ? 1000.0 * (m.completion_tokens - 1) / (m.total_ms - m.ttft_ms)
                                                     : 0.0)},
            {"error", json::Value::boolean(m.error)},
        });
        if (m.error) rec.as_object()["error_message"] = json::Value::string(m.error_message);
        metrics << rec.dump() << "\n";
        metrics.flush();
    }

    void handle_connection(int fd) {
        timeval tv{600, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        while (running) {
            HttpRequest req;
            if (!read_request(fd, req)) break;
            const bool keep_alive =
                to_lower(req.headers.count("connection") ? req.headers.at("connection") : "") != "close";
            try {
                if (handle_route_streaming(req, fd)) break;  // SSE handled inline; connection closes
                HttpResponse resp = route(req);
                if (!send_all(fd, http_serialize(resp, keep_alive))) break;
            } catch (const training::PolicyMismatchError& e) {
                if (!send_all(fd, http_serialize(json_error(409, e.what(), "policy_mismatch"), keep_alive))) break;
            } catch (const std::exception& e) {
                if (!send_all(fd, http_serialize(json_error(400, e.what()), keep_alive))) break;
            }
            if (!keep_alive) break;
        }
        ::close(fd);
    }

    // Returns true when the request was an SSE chat completion (handled inline).
    bool handle_route_streaming(const HttpRequest& req, int fd) {
        if (!(req.method == "POST" && req.path == "/v1/chat/completions")) return false;
        // Peek: parse body to see if stream=true; if so, handle with SSE writer.
        json::Value request;
        try {
            request = json::Value::parse(req.body);
        } catch (...) { return false; }
        if (!request.is_object() || !request.get_bool("stream", false)) return false;
        HttpResponse head = handle_chat_completions(req, [fd](const std::string& bytes) {
            send_all(fd, bytes);
        });
        (void)head;
        return true;
    }

    HttpResponse route(const HttpRequest& req) {
        if (req.method == "GET" && (req.path == "/health" || req.path == "/healthz")) {
            HttpResponse r;
            r.body = json::Value::object({
                {"status", json::Value::string("ok")},
                {"model", json::Value::string(cfg.backend->model_id())},
                {"backend", json::Value::string(cfg.backend->backend_name())},
                {"active_requests", json::Value::integer(active_requests.load())},
            }).dump();
            return r;
        }
        if (req.method == "GET" && req.path == "/server_info") {
            // The capture pipeline reads `logprobs_mode` to decide whether the
            // engine reports sampled-token probabilities before or after the
            // sampler transforms; this engine only ever reports the processed
            // distribution, so the answer does not depend on the request.
            std::map<std::string, json::Value> info{
                {"model", json::Value::string(cfg.backend->model_id())},
                {"backend", json::Value::string(cfg.backend->backend_name())},
                {"logprobs_mode", json::Value::string("processed_logprobs")},
                {"max_model_len", json::Value::integer(cfg.backend->context_window())},
                {"training_actor", json::Value::boolean(cfg.training_actor)},
                {"teacher_forcing", json::Value::boolean(cfg.training_actor)},
                {"capture_top_logprobs", json::Value::integer(cfg.capture_top_logprobs)},
                {"return_token_ids", json::Value::boolean(cfg.training_actor)},
            };
            if (const IPolicyControl* pc = cfg.backend->policy_control()) {
                const auto st = pc->status();
                info["policy_id"] = json::Value::string(st.active);
                info["policy_name"] = json::Value::string(st.active_name);
                info["policy_generation"] = json::Value::integer(static_cast<long long>(st.generation));
            }
            HttpResponse r;
            r.body = json::Value::object(std::move(info)).dump();
            return r;
        }
        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/v1/models/")) {
            HttpResponse r;
            r.body = json::Value::object({
                {"object", json::Value::string("list")},
                {"data", json::Value::array({json::Value::object({
                    {"id", json::Value::string(cfg.backend->model_id())},
                    {"object", json::Value::string("model")},
                    {"created", json::Value::integer(0)},
                    {"owned_by", json::Value::string("homeengine")},
                    {"max_model_len", json::Value::integer(cfg.backend->context_window())},
                })})},
            }).dump();
            return r;
        }
        if (req.method == "POST" && req.path == "/v1/chat/completions")
            return handle_chat_completions(req, nullptr);
        if (req.method == "POST" && req.path == "/v1/score") {
            if (!cfg.training_actor) return json_error(404, "not found: " + req.path, "not_found_error");
            return handle_score(req);
        }
        if (req.path.rfind("/lora/", 0) == 0) return handle_lora(req);
        if (req.method == "GET" || req.method == "HEAD")
            return json_error(404, "not found: " + req.path, "not_found_error");
        return json_error(405, "method not allowed", "method_not_allowed_error");
    }

    // Runtime policy swap: load an adapter, install it, replace it, unload it, without
    // rebuilding a layer or restarting the server. Only a backend that exposes a control plane
    // answers here, so a deployment started without a policy set keeps the 404 it always had.
    std::map<std::string, json::Value> lora_fields(const IPolicyControl& control) {
        const IPolicyControl::Status status = control.status();
        std::vector<json::Value> resident;
        resident.reserve(status.resident.size());
        for (const std::string& identity : status.resident)
            resident.push_back(json::Value::string(identity));
        std::map<std::string, json::Value> out;
        out["active"] = json::Value::string(status.active);
        out["active_name"] = json::Value::string(status.active_name);
        out["generation"] = json::Value::integer(static_cast<long long>(status.generation));
        out["resident"] = json::Value::array(std::move(resident));
        out["pending"] = json::Value::string(status.pending);
        out["rollouts_in_flight"] = json::Value::integer(status.rollouts_in_flight);
        out["device_bytes"] = json::Value::integer(static_cast<long long>(status.device_bytes));
        return out;
    }

    HttpResponse handle_lora(const HttpRequest& req) {
        IPolicyControl* control = cfg.backend->policy_control();
        if (control == nullptr) return json_error(404, "not found: " + req.path, "not_found_error");

        HttpResponse response;
        if (req.method == "GET" && req.path == "/lora/status") {
            response.body = json::Value::object(lora_fields(*control)).dump();
            return response;
        }
        if (req.method != "POST")
            return json_error(405, "method not allowed", "method_not_allowed_error");

        json::Value body = json::Value::object({});
        if (!req.body.empty()) body = json::Value::parse(req.body);
        if (!body.is_object()) throw std::runtime_error("request body must be a JSON object");

        // The status in the reply is read after the action, so a caller that only looks at the
        // body still sees the policy it just installed.
        std::map<std::string, json::Value> extra;
        if (req.path == "/lora/load") {
            const bool activate = body.get_bool("activate", true);
            std::string reason;
            const std::string identity =
                control->load(body.get_string("path", ""), activate, reason);
            extra["identity"] = json::Value::string(identity);
            extra["activated"] = json::Value::boolean(activate && reason.empty());
            extra["reason"] = json::Value::string(reason);
        } else if (req.path == "/lora/activate") {
            std::string reason;
            const bool installed = control->activate(body.get_string("identity", ""), reason);
            extra["activated"] = json::Value::boolean(installed);
            extra["reason"] = json::Value::string(reason);
        } else if (req.path == "/lora/unload") {
            control->unload(body.get_string("identity", ""));
        } else {
            return json_error(404, "not found: " + req.path, "not_found_error");
        }
        std::map<std::string, json::Value> out = lora_fields(*control);
        for (auto& [key, value] : extra) out[key] = value;
        response.body = json::Value::object(std::move(out)).dump();
        return response;
    }

    HttpResponse handle_chat_completions(const HttpRequest& req,
                                         const std::function<void(const std::string&)>& sse_write) {
        json::Value request = json::Value::parse(req.body);
        if (!request.is_object()) throw std::runtime_error("request body must be a JSON object");
        const std::string model = request.get_string("model", cfg.backend->model_id());
        const json::Value* messages = request.find("messages");
        if (!messages || !messages->is_array() || messages->as_array().empty())
            throw std::runtime_error("'messages' must be a non-empty array");
        const json::Value* tools = request.find("tools");
        if (tools && tools->is_null()) tools = nullptr;
        const bool stream = request.get_bool("stream", false) && sse_write != nullptr;
        const int n = static_cast<int>(request.get_integer("n", 1));
        if (n != 1) throw std::runtime_error("only n=1 is supported");

        SamplingParams sp;
        sp.temperature = static_cast<float>(request.get_number("temperature", 0.0));
        sp.top_p = static_cast<float>(request.get_number("top_p", 1.0));
        sp.top_k = static_cast<int>(request.get_integer("top_k", 0));
        sp.max_tokens = static_cast<int>(request.get_integer("max_tokens", 0));
        if (const json::Value* v = request.find("max_completion_tokens"); v && v->is_number())
            sp.max_tokens = static_cast<int>(v->as_integer());
        if (sp.max_tokens <= 0) sp.max_tokens = cfg.default_max_tokens;  // request omitted max_tokens
        sp.presence_penalty = static_cast<float>(request.get_number("presence_penalty", 0.0));
        sp.frequency_penalty = static_cast<float>(request.get_number("frequency_penalty", 0.0));
        if (const json::Value* v = request.find("seed"); v && v->is_number()) sp.seed = v->as_integer();
        if (const json::Value* v = request.find("stop"); v) {
            if (v->is_string()) sp.stop_strings.push_back(v->as_string());
            else if (v->is_array())
                for (const auto& s : v->as_array())
                    if (s.is_string()) sp.stop_strings.push_back(s.as_string());
        }
        sp.stop_token_ids = cfg.backend->eos_token_ids();

        const training::CaptureOptions capture =
            training::parse_capture_request(request, cfg.training_actor, cfg.capture_top_logprobs);
        sp.logprobs = capture.logprobs;
        sp.top_logprobs = capture.top_logprobs;
        sp.raw_logprobs = capture.raw;

        bool thinking = request.get_bool("enable_thinking", cfg.enable_thinking_default);
        std::string reasoning_effort = cfg.reasoning_effort_default;
        if (const json::Value* ctk = request.find("chat_template_kwargs"); ctk && ctk->is_object()) {
            if (const json::Value* et = ctk->find("enable_thinking"); et && et->is_bool()) thinking = et->as_bool();
            if (const json::Value* re = ctk->find("reasoning_effort"); re && re->is_string()) reasoning_effort = re->as_string();
        }

        const std::vector<std::int32_t> prompt_ids =
            cfg.backend->apply_chat_template(*messages, tools, true, thinking, reasoning_effort);
        // A request may declare its own logical capacity, so a batch can hold sequences of
        // different lengths. The ceiling is still what the backend was provisioned for, and a
        // request asking above it is refused rather than quietly served something else.
        int requested_limit = 0;
        if (const json::Value* v = request.find("context_limit"); v && v->is_number())
            requested_limit = static_cast<int>(v->as_integer());
        if (requested_limit < 0) throw std::runtime_error("context_limit must not be negative");
        if (requested_limit > cfg.backend->context_window())
            throw std::runtime_error("context_limit " + std::to_string(requested_limit) +
                                     " exceeds the engine's context window (" +
                                     std::to_string(cfg.backend->context_window()) + ")");
        auto session = cfg.backend->create_session(requested_limit);
        struct SessionGuard {
            IServingBackend* b;
            std::unique_ptr<IServingBackend::Session> s;
            // destroy_session() takes ownership of the session; release the
            // unique_ptr so it is not deleted twice.
            ~SessionGuard() { if (s) { b->destroy_session(*s); s.release(); } }
        } guard{cfg.backend.get(), std::move(session)};

        // The limit that actually applies: what the backend granted, or the ceiling for a
        // backend that keeps no per-session figure. Checked against the session rather than the
        // backend, so a sequence that asked for a quarter of the ceiling is held to a quarter of
        // it even though the batch reserved the rest.
        const int session_window =
            guard.s->context_limit() > 0 ? guard.s->context_limit() : cfg.backend->context_window();
        if (static_cast<int>(prompt_ids.size()) > session_window)
            throw std::runtime_error("prompt exceeds this session's context limit (" +
                                     std::to_string(prompt_ids.size()) + " > " +
                                     std::to_string(session_window) + ")");
        if (static_cast<int>(prompt_ids.size()) + sp.max_tokens > session_window)
            sp.max_tokens = session_window - static_cast<int>(prompt_ids.size());
        if (sp.max_tokens < 1) throw std::runtime_error("no room for generation within context window");

        const std::string id = "chatcmpl-" + std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
        const std::int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        GenMetrics gm;
        gm.prompt_tokens = static_cast<int>(prompt_ids.size());
        const auto t0 = std::chrono::steady_clock::now();

        std::vector<float> logits;
        std::int32_t pending_token = -1;  // >= 0 when the backend sampled this step on device
        training::TokenCapture pending_capture;  // the capture that came back with it
        {
            // A batching backend serializes its own steps and needs several request
            // threads inside a forward at once, so the process-wide lock is skipped there.
            std::unique_lock<std::mutex> lock(backend_mu, std::defer_lock);
            if (!cfg.backend->concurrent_forward()) lock.lock();
            const auto prefill_start = std::chrono::steady_clock::now();
            logits = cfg.backend->forward_last_logits(*guard.s, prompt_ids);
            gm.prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - prefill_start).count();
        }
        gm.ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::uint32_t rng_state = sp.seed >= 0 ? static_cast<std::uint32_t>(sp.seed)
                                               : static_cast<std::uint32_t>(std::random_device{}());
        if (rng_state == 0) rng_state = 0x9e3779b9u;
        std::vector<int> counts(static_cast<std::size_t>(cfg.backend->vocab_size()), 0);
        std::vector<std::int32_t> gen_ids;
        // One record per generated token, bounded by max_tokens and released with
        // the request. Standard mode never allocates it.
        std::vector<training::TokenCapture> captures;
        if (sp.logprobs) captures.reserve(static_cast<std::size_t>(sp.max_tokens));
        std::string finish = "stop";
        const auto is_stop_id = [&](std::int32_t t) {
            for (auto e : sp.stop_token_ids) if (e == t) return true;
            return false;
        };
        auto stop_string_hit = [&](const std::string& raw) {
            for (const auto& s : sp.stop_strings)
                if (!s.empty() && raw.size() >= s.size() && raw.compare(raw.size() - s.size(), s.size(), s) == 0)
                    return true;
            return false;
        };

        auto chunk = [&](const json::Value& delta, const std::string& finish_reason,
                         json::Value logprobs = json::Value()) {
            json::Value c = json::Value::object({
                {"id", json::Value::string(id)},
                {"object", json::Value::string("chat.completion.chunk")},
                {"created", json::Value::integer(created)},
                {"model", json::Value::string(model)},
                {"choices", json::Value::array({json::Value::object({
                    {"index", json::Value::integer(0)},
                    {"delta", delta},
                    {"finish_reason", finish_reason.empty() ? json::Value() : json::Value::string(finish_reason)},
                    {"logprobs", std::move(logprobs)},
                })})},
            });
            return "data: " + c.dump() + "\n\n";
        };

        // SSE head
        if (stream) sse_write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
        if (stream) sse_write(chunk(json::Value::object({{"role", json::Value::string("assistant")}}), ""));

        std::string sent_reasoning, sent_content;
        auto emit_text = [&](const std::string& raw) {
            if (!stream) return;
            // While thinking is enabled and no think-close tag has been emitted yet,
            // everything generated so far is reasoning (hold back a tail that could
            // be a partial tag). With thinking disabled, everything is content.
            constexpr std::string_view kClose = "</think>";
            std::string reasoning, content;
            const auto close = thinking ? raw.find(kClose) : std::string::npos;
            if (thinking && close == std::string::npos) {
                reasoning = raw.size() > 8 ? raw.substr(0, raw.size() - 8) : std::string();
            } else if (close != std::string::npos) {
                reasoning = raw.substr(0, close);
                content = raw.substr(close + kClose.size());
            } else {
                content = raw;
            }
            std::string r_emit, c_emit;
            if (reasoning.size() >= sent_reasoning.size()) r_emit = reasoning.substr(sent_reasoning.size());
            sent_reasoning += r_emit;
            if (content.size() >= sent_content.size()) c_emit = content.substr(sent_content.size());
            sent_content += c_emit;
            json::Value delta = json::Value::object({});
            if (!r_emit.empty()) delta.as_object()["reasoning_content"] = json::Value::string(r_emit);
            if (!c_emit.empty()) delta.as_object()["content"] = json::Value::string(c_emit);
            if (!delta.as_object().empty()) sse_write(chunk(delta, ""));
        };

        for (int step = 0; step < sp.max_tokens; ++step) {
            // A device-readout step already produced this token; `logits` is empty then.
            training::TokenCapture captured;
            std::int32_t tok = -1;
            if (pending_token >= 0) {
                tok = pending_token;
                captured = std::move(pending_capture);
                pending_capture = training::TokenCapture{};
            } else if (sp.logprobs) {
                tok = sample_token_captured(logits, sp, counts, rng_state, captured);
            } else {
                tok = sample_token(logits, sp, counts, rng_state);
            }
            pending_token = -1;
            if (is_stop_id(tok)) { finish = "stop"; break; }
            gen_ids.push_back(tok);
            if (sp.logprobs) captures.push_back(std::move(captured));
            ++counts[static_cast<std::size_t>(tok)];
            const std::string raw = cfg.backend->decode(gen_ids, false);
            if (stop_string_hit(raw)) { finish = "stop"; break; }
            emit_text(raw);
            // One event per token keeps the logprob stream in exact token order.
            // The payload carries no content, so a client that only concatenates
            // `delta.content` is unaffected.
            if (sp.logprobs && stream) {
                sse_write(chunk(json::Value::object({}), "",
                                training::build_logprobs({captures.back()}, capture, nullptr)));
            }
            if (step + 1 >= sp.max_tokens) { finish = "length"; break; }
            {
                std::unique_lock<std::mutex> lock(backend_mu, std::defer_lock);
                if (!cfg.backend->concurrent_forward()) lock.lock();
                // The next token is drawn on the device whenever the request's support is
                // reproducible from a per-shard reduction, which also brings its log-prob
                // and candidate list back without the vocabulary row.
                IServingBackend::NextTokenRequest next{};
                next.temperature = sp.temperature;
                next.top_k = sp.top_k;
                next.top_p = sp.top_p;
                next.seed = sp.seed;
                next.capture_top_k = sp.logprobs ? sp.top_logprobs : 0;
                next.capture_logprob = sp.logprobs;
                IServingBackend::NextTokenResult sampled;
                if (device_readout_eligible(sp) &&
                    cfg.backend->forward_next_token_ex(*guard.s, {tok}, next, sampled)) {
                    pending_token = sampled.token_id;
                    pending_capture = training::TokenCapture{};
                    if (sp.logprobs) {
                        pending_capture.token_id = sampled.token_id;
                        pending_capture.processed_logprob = sampled.processed_logprob;
                        pending_capture.top = std::move(sampled.top);
                    }
                    logits.clear();
                } else {
                    logits = cfg.backend->forward_last_logits(*guard.s, {tok});
                }
            }
        }
        gm.completion_tokens = static_cast<int>(gen_ids.size());
        gm.finish_reason = finish;
        gm.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        const std::string raw = cfg.backend->decode(gen_ids, false);
        std::string content_raw = raw;
        const json::Value tool_calls = parse_tool_calls(content_raw);
        const bool has_tools = tool_calls.is_array() && !tool_calls.as_array().empty();
        if (has_tools) finish = "tool_calls";
        std::string reasoning, content;
        if (thinking) {
            const auto pr = split_reasoning(content_raw);
            if (pr.second.empty() && content_raw.find("</think>") == std::string::npos) {
                reasoning = content_raw;  // think never closed (e.g. truncated): all reasoning
            } else {
                reasoning = pr.first;
                content = pr.second;
            }
        } else {
            content = content_raw;
        }

        if (stream) {
            // final content flush: send whatever reasoning/content remains
            if (sent_reasoning.size() < reasoning.size() || sent_content.size() < content.size()) {
                json::Value delta = json::Value::object({});
                if (sent_reasoning.size() < reasoning.size())
                    delta.as_object()["reasoning_content"] = json::Value::string(reasoning.substr(sent_reasoning.size()));
                if (sent_content.size() < content.size())
                    delta.as_object()["content"] = json::Value::string(content.substr(sent_content.size()));
                if (!delta.as_object().empty()) sse_write(chunk(delta, ""));
            }
            json::Value delta = json::Value::object({});
            if (has_tools) delta.as_object()["tool_calls"] = tool_calls;
            sse_write(chunk(delta, finish));
            bool include_usage = false;
            if (const json::Value* so = request.find("stream_options"); so && so->is_object())
                include_usage = so->get_bool("include_usage", false);
            if (include_usage) {
                json::Value c = json::Value::object({
                    {"id", json::Value::string(id)},
                    {"object", json::Value::string("chat.completion.chunk")},
                    {"created", json::Value::integer(created)},
                    {"model", json::Value::string(model)},
                    {"choices", json::Value::array({})},
                    {"usage", json::Value::object({
                        {"prompt_tokens", json::Value::integer(gm.prompt_tokens)},
                        {"completion_tokens", json::Value::integer(gm.completion_tokens)},
                        {"total_tokens", json::Value::integer(gm.prompt_tokens + gm.completion_tokens)},
                    })},
                });
                sse_write("data: " + c.dump() + "\n\n");
            }
            sse_write("data: [DONE]\n\n");
            log_metrics(id, true, gm);
            return HttpResponse{.status = 200, .content_type = "text/event-stream", .body = {}, .sse = true};
        }

        json::Value message = json::Value::object({
            {"role", json::Value::string("assistant")},
            {"content", json::Value::string(content)},
        });
        if (!reasoning.empty()) message.as_object()["reasoning_content"] = json::Value::string(reasoning);
        if (has_tools) message.as_object()["tool_calls"] = tool_calls;

        // Per-token text is only needed when the client did not ask for token ids;
        // the capture pipeline asks for them, so it pays no decode work here.
        std::vector<std::string> token_texts;
        if (sp.logprobs && !capture.token_id_form) {
            token_texts.reserve(gen_ids.size());
            for (std::int32_t t : gen_ids) token_texts.push_back(cfg.backend->decode({t}, false));
        }

        std::map<std::string, json::Value> choice{
            {"index", json::Value::integer(0)},
            {"message", message},
            {"finish_reason", json::Value::string(finish)},
            {"logprobs", json::Value()},
        };
        std::map<std::string, json::Value> body{
            {"id", json::Value::string(id)},
            {"object", json::Value::string("chat.completion")},
            {"created", json::Value::integer(created)},
            {"model", json::Value::string(model)},
            {"usage", json::Value::object({
                {"prompt_tokens", json::Value::integer(gm.prompt_tokens)},
                {"completion_tokens", json::Value::integer(gm.completion_tokens)},
                {"total_tokens", json::Value::integer(gm.prompt_tokens + gm.completion_tokens)},
            })},
        };
        if (sp.logprobs) {
            choice["logprobs"] = training::build_logprobs(
                captures, capture, capture.token_id_form ? nullptr : &token_texts);
            // The engine's own tokenization, so a capture client never has to
            // re-render the conversation.
            std::vector<json::Value> prompt_out;
            prompt_out.reserve(prompt_ids.size());
            for (std::int32_t t : prompt_ids) prompt_out.push_back(json::Value::integer(t));
            std::vector<json::Value> gen_out;
            gen_out.reserve(gen_ids.size());
            for (std::int32_t t : gen_ids) gen_out.push_back(json::Value::integer(t));
            body["prompt_token_ids"] = json::Value::array(std::move(prompt_out));
            choice["token_ids"] = json::Value::array(std::move(gen_out));
            if (cfg.training_actor) {
                body["policy_id"] = json::Value::string(guard.s->policy_id());
                body["policy_name"] = json::Value::string(guard.s->policy_name());
                body["policy_generation"] = json::Value::integer(static_cast<long long>(guard.s->policy_generation()));
            }
        }
        body["choices"] = json::Value::array({json::Value::object(std::move(choice))});

        HttpResponse r;
        r.body = json::Value::object(std::move(body)).dump();
        log_metrics(id, false, gm);
        return r;
    }

    HttpResponse handle_score(const HttpRequest& req) {
        json::Value request = json::Value::parse(req.body);
        if (!request.is_object()) throw std::runtime_error("request body must be a JSON object");

        training::TrajectoryScoreRequest sreq;
        const json::Value* prompt_arr = request.find("prompt_token_ids");
        const json::Value* target_arr = request.find("target_token_ids");
        const json::Value* all_arr = request.find("token_ids");
        if (prompt_arr != nullptr || target_arr != nullptr) {
            if (!prompt_arr || !prompt_arr->is_array() || prompt_arr->as_array().empty())
                throw std::runtime_error("'prompt_token_ids' must be a non-empty array");
            if (!target_arr || !target_arr->is_array() || target_arr->as_array().empty())
                throw std::runtime_error("'target_token_ids' must be a non-empty array");
            for (const auto& v : prompt_arr->as_array()) {
                if (!v.is_number()) throw std::runtime_error("'prompt_token_ids' elements must be integers");
                sreq.prompt_token_ids.push_back(static_cast<std::int32_t>(v.as_integer()));
            }
            for (const auto& v : target_arr->as_array()) {
                if (!v.is_number()) throw std::runtime_error("'target_token_ids' elements must be integers");
                sreq.target_token_ids.push_back(static_cast<std::int32_t>(v.as_integer()));
            }
        } else if (all_arr != nullptr) {
            if (!all_arr->is_array() || all_arr->as_array().size() < 2)
                throw std::runtime_error("'token_ids' must be an array of at least 2 tokens");
            const std::size_t total_len = all_arr->as_array().size();
            const long long start_raw = request.get_integer("score_start", -1);
            if (start_raw < 1 || static_cast<std::size_t>(start_raw) >= total_len) {
                throw std::runtime_error("'score_start' must be in [1, token_ids.size() - 1]");
            }
            const std::size_t start = static_cast<std::size_t>(start_raw);
            sreq.prompt_token_ids.reserve(start);
            sreq.target_token_ids.reserve(total_len - start);
            for (std::size_t i = 0; i < total_len; ++i) {
                const auto& v = all_arr->as_array()[i];
                if (!v.is_number()) throw std::runtime_error("'token_ids' elements must be integers");
                const auto id = static_cast<std::int32_t>(v.as_integer());
                if (i < start) sreq.prompt_token_ids.push_back(id);
                else sreq.target_token_ids.push_back(id);
            }
        } else {
            throw std::runtime_error("provide either ('prompt_token_ids', 'target_token_ids') or ('token_ids', 'score_start')");
        }

        sreq.temperature = static_cast<float>(request.get_number("temperature", 0.0));
        sreq.top_k = static_cast<int>(request.get_integer("top_k", 0));
        sreq.top_p = static_cast<float>(request.get_number("top_p", 1.0));
        sreq.presence_penalty = static_cast<float>(request.get_number("presence_penalty", 0.0));
        sreq.frequency_penalty = static_cast<float>(request.get_number("frequency_penalty", 0.0));
        sreq.top_logprobs = cfg.capture_top_logprobs;
        if (const json::Value* tl = request.find("top_logprobs"); tl && tl->is_number()) {
            const auto req_tl = static_cast<long long>(tl->as_integer());
            sreq.top_logprobs = static_cast<int>(std::min<long long>(
                std::max<long long>(req_tl, 0), training::CaptureOptions::kMaxTopLogprobs));
        }
        const std::string mode_str = request.get_string("mode", "decode");
        if (mode_str == "decode") sreq.mode = training::TeacherForcingMode::DecodeExact;
        else if (mode_str == "prefill") sreq.mode = training::TeacherForcingMode::PrefillChunked;
        else throw std::runtime_error("invalid 'mode': expected 'decode' or 'prefill'");

        sreq.context_limit = static_cast<int>(request.get_integer("context_limit", 0));
        if (sreq.context_limit < 0) throw std::runtime_error("context_limit must not be negative");
        if (const json::Value* ep = request.find("expected_policy_id"); ep && ep->is_string()) {
            sreq.require_policy = true;
            sreq.expected_policy_id = ep->as_string();
        }
        const bool token_id_form = request.get_bool("return_token_ids", true);

        training::TrajectoryScoreResult scored;
        {
            std::unique_lock<std::mutex> lock(backend_mu, std::defer_lock);
            if (!cfg.backend->concurrent_forward()) lock.lock();
            scored = cfg.backend->score_trajectory(sreq);
        }

        std::vector<std::string> token_texts;
        if (!token_id_form) {
            token_texts.reserve(sreq.target_token_ids.size());
            for (std::int32_t t : sreq.target_token_ids) {
                token_texts.push_back(cfg.backend->decode({t}, false));
            }
        }

        std::vector<json::Value> prompt_out, target_out;
        prompt_out.reserve(sreq.prompt_token_ids.size());
        for (std::int32_t t : sreq.prompt_token_ids) prompt_out.push_back(json::Value::integer(t));
        target_out.reserve(sreq.target_token_ids.size());
        for (std::int32_t t : sreq.target_token_ids) target_out.push_back(json::Value::integer(t));

        const std::string model = request.get_string("model", cfg.backend->model_id());
        HttpResponse r;
        r.body = json::Value::object({
            {"object", json::Value::string("score")},
            {"model", json::Value::string(model)},
            {"mode", json::Value::string(scored.mode_used == training::TeacherForcingMode::PrefillChunked ? "prefill" : "decode")},
            {"policy_id", json::Value::string(scored.policy_id)},
            {"policy_name", json::Value::string(scored.policy_name)},
            {"policy_generation", json::Value::integer(static_cast<long long>(scored.policy_generation))},
            {"prompt_token_ids", json::Value::array(std::move(prompt_out))},
            {"target_token_ids", json::Value::array(std::move(target_out))},
            {"logprobs", training::build_score_logprobs(scored.scores, token_id_form,
                                                        token_id_form ? nullptr : &token_texts)},
            {"timings", json::Value::object({
                {"prefill_ms", json::Value::number(scored.prefill_ms)},
                {"score_ms", json::Value::number(scored.score_ms)},
                {"total_ms", json::Value::number(scored.total_ms)},
            })},
        }).dump();
        return r;
    }

    void run() {
        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) throw std::runtime_error("socket() failed");
        int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(static_cast<std::uint16_t>(cfg.port));
        if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0)
            throw std::runtime_error("bind() failed on port " + std::to_string(cfg.port));
        if (::listen(listen_fd, 128) < 0) throw std::runtime_error("listen() failed");
        sockaddr_in bound{};
        socklen_t len = sizeof(bound);
        ::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&bound), &len);
        cfg.port = ntohs(bound.sin_port);
        running = true;
        const int n_workers = std::max(1, cfg.worker_threads);
        for (int i = 0; i < n_workers; ++i)
            workers.emplace_back([this] { worker_loop(); });
        accept_thread = std::thread([this] { accept_loop(); });
    }

    void accept_loop() {
        while (running) {
            const int fd = ::accept(listen_fd, nullptr, nullptr);
            if (fd < 0) {
                if (running) continue;
                break;
            }
            {
                std::lock_guard<std::mutex> lock(queue_mu);
                conn_queue.push(fd);
            }
            queue_cv.notify_one();
        }
    }

    void worker_loop() {
        while (true) {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lock(queue_mu);
                queue_cv.wait(lock, [this] { return !conn_queue.empty() || !running; });
                if (!running && conn_queue.empty()) return;
                fd = conn_queue.front();
                conn_queue.pop();
            }
            ++active_requests;
            try {
                handle_connection(fd);
            } catch (...) {
                ::close(fd);
            }
            --active_requests;
        }
    }

    void stop() {
        if (!running.exchange(false)) {
            if (accept_thread.joinable()) accept_thread.join();
            return;
        }
        if (listen_fd >= 0) { ::shutdown(listen_fd, SHUT_RDWR); ::close(listen_fd); listen_fd = -1; }
        queue_cv.notify_all();
        if (accept_thread.joinable()) accept_thread.join();
        for (auto& w : workers)
            if (w.joinable()) w.join();
        workers.clear();
    }
};

OpenaiServer::OpenaiServer(OpenaiServerConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
OpenaiServer::~OpenaiServer() = default;
void OpenaiServer::run() { impl_->run(); }
void OpenaiServer::stop() { impl_->stop(); }
int OpenaiServer::port() const noexcept { return impl_->cfg.port; }

}  // namespace homeengine::server
