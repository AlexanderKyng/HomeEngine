// Tests for the OpenAI-compatible server: JSON, sampling, tool-call/reasoning
// parsing, and a live HTTP/SSE round-trip against the mock backend.

#include "homeengine/json.hpp"
#include "homeengine/mock_backend.hpp"
#include "homeengine/openai_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace homeengine;
using namespace homeengine::server;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
    std::cout << "ok: " << msg << "\n";
}

void test_json() {
    const std::string src = R"({"a": [1, 2.5, -3, "x\ny", true, null], "b": {"c": "é"}, "big": 9007199254740993})";
    json::Value v = json::Value::parse(src);
    require(v.is_object(), "json object");
    require(v.get("a")->as_array().size() == 6, "json array size");
    require(v.get("a")->as_array()[2].as_number() == -3.0, "json number");
    require(v.get("a")->as_array()[3].as_string() == "x\ny", "json escape");
    require(v.get("b")->get_string("c") == "\xc3\xa9", "json utf8 passthrough");
    require(v.get("a")->as_array()[5].is_null(), "json null");
    const std::string dumped = v.dump();
    json::Value v2 = json::Value::parse(dumped);
    require(v2.get("a")->as_array()[1].as_number() == 2.5, "json roundtrip");
    bool threw = false;
    try { json::Value::parse("{bad"); } catch (...) { threw = true; }
    require(threw, "json parse error throws");
}

void test_sampling() {
    std::vector<float> logits(10, -5.0f);
    logits[3] = 1.0f;
    logits[7] = 2.0f;
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    std::vector<int> counts(10, 0);
    std::uint32_t rng = 42;
    require(sample_token(logits, greedy, counts, rng) == 7, "greedy argmax");
    // top_k=1 forces the max regardless of temperature
    SamplingParams tk;
    tk.temperature = 1.0f;
    tk.top_k = 1;
    require(sample_token(logits, tk, counts, rng) == 7, "top_k=1");
    // top_p tiny keeps only the max
    SamplingParams tp;
    tp.temperature = 1.0f;
    tp.top_p = 0.01f;
    require(sample_token(logits, tp, counts, rng) == 7, "top_p tiny");
    // seeded sampling is deterministic
    SamplingParams s1;
    s1.temperature = 1.0f;
    std::uint32_t r1 = 123, r2 = 123;
    require(sample_token(logits, s1, counts, r1) == sample_token(logits, s1, counts, r2), "seeded determinism");
    // frequency penalty suppresses a token
    SamplingParams fp;
    fp.temperature = 0.0f;
    fp.frequency_penalty = 100.0f;
    std::vector<int> c2(10, 0);
    c2[7] = 3;
    require(sample_token(logits, fp, c2, rng) == 3, "frequency penalty flips argmax");
}

// ---------- training-actor capture ----------

// Analytic reference for the processed distribution: log_softmax(logits / T).
std::vector<double> reference_log_softmax(const std::vector<float>& logits, float temperature) {
    std::vector<double> y(logits.size());
    double m = -1e300;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        y[i] = static_cast<double>(logits[i]) / temperature;
        if (y[i] > m) m = y[i];
    }
    double sum = 0.0;
    for (double v : y) sum += std::exp(v - m);
    const double lse = m + std::log(sum);
    for (double& v : y) v -= lse;
    return y;
}

std::vector<float> capture_fixture_logits() {
    // 64 tokens, strictly decreasing logits so every rank is unambiguous.
    std::vector<float> logits(64);
    for (std::size_t i = 0; i < logits.size(); ++i)
        logits[i] = 6.0f - 0.35f * static_cast<float>(i);
    return logits;
}

void test_capture_sampling() {
    const std::vector<float> logits = capture_fixture_logits();
    const std::vector<int> counts(logits.size(), 0);
    const float temperature = 0.8f;
    const std::vector<double> ref = reference_log_softmax(logits, temperature);

    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.max_tokens = 1;
    sp.logprobs = true;
    sp.top_logprobs = 8;

    // The capture must not move the draw.
    for (std::uint32_t seed = 1; seed <= 64; ++seed) {
        std::uint32_t a = seed, b = seed;
        const std::int32_t plain = sample_token(logits, sp, counts, a);
        training::TokenCapture cap;
        const std::int32_t captured = sample_token_captured(logits, sp, counts, b, cap);
        require(plain == captured, "capture leaves the draw unchanged (seed " + std::to_string(seed) + ")");
        require(cap.token_id == captured, "capture records the drawn token");
        require(std::uint32_t(a) == std::uint32_t(b), "capture consumes one rng step, like the plain draw");
    }

    training::TokenCapture cap;
    std::uint32_t rng = 7;
    const std::int32_t tok = sample_token_captured(logits, sp, counts, rng, cap);

    // processed == log p under the final sampling distribution
    require(std::fabs(cap.processed_logprob - static_cast<float>(ref[tok])) < 2e-5f,
            "processed logprob matches log_softmax(logits/T)");
    require(cap.processed_logprob <= 0.0f, "processed logprob is non-positive");
    require(std::isfinite(cap.processed_logprob), "processed logprob is finite");

    // top-k ordering, contents and exact values
    require(cap.top.size() == 8, "captures the requested top-8");
    for (std::size_t j = 0; j < cap.top.size(); ++j) {
        require(std::fabs(cap.top[j].logprob - static_cast<float>(ref[cap.top[j].token_id])) < 2e-5f,
                "top entry " + std::to_string(j) + " carries its full-vocabulary logprob");
        if (j > 0) require(cap.top[j].logprob <= cap.top[j - 1].logprob, "top entries are strictly ordered");
        require(j == 0 || cap.top[j].token_id != cap.top[j - 1].token_id, "top entries are unique");
    }
    require(cap.top.front().token_id == 0, "the highest-logit token leads the top-k");

    // Not renormalised: the whole support sums to 1, the top-8 does not.
    double all = 0.0;
    for (double v : ref) all += std::exp(v);
    require(std::fabs(all - 1.0) < 1e-6, "reference support sums to one");
    double top8 = 0.0;
    for (const auto& c : cap.top) top8 += std::exp(static_cast<double>(c.logprob));
    require(top8 < 0.999, "top-k values are not renormalised to sum to one");
    double direct = 0.0;
    for (const auto& c : cap.top) direct += std::exp(ref[c.token_id]);
    require(std::fabs(top8 - direct) < 1e-5, "top-k mass equals its reference mass");

    // top-p truncation renormalises over the kept support and hides the rest.
    SamplingParams nucleus = sp;
    nucleus.top_p = 0.5f;
    training::TokenCapture ncap;
    rng = 11;
    const std::int32_t ntok = sample_token_captured(logits, nucleus, counts, rng, ncap);
    double kept_mass = 0.0;
    for (const auto& c : ncap.top) kept_mass += std::exp(static_cast<double>(c.logprob));
    require(std::fabs(kept_mass - 1.0) < 1e-4, "nucleus capture renormalises over the kept support");
    require(ncap.top.size() < 8, "nucleus capture reports only the sampled support");
    require(ncap.processed_logprob > cap.processed_logprob, "truncation raises the kept probabilities");
    bool sampled_present = false;
    for (const auto& c : ncap.top) sampled_present = sampled_present || c.token_id == ntok;
    require(sampled_present, "the sampled token is always inside the captured support");
    const int excluded = static_cast<int>(logits.size()) - 1;  // lowest logit, far outside top_p=0.5
    for (const auto& c : ncap.top) require(c.token_id != excluded, "tokens outside the support are absent");

    // top_k below the requested top_logprobs bounds the support honestly.
    SamplingParams narrow = sp;
    narrow.top_k = 3;
    training::TokenCapture kcap;
    rng = 21;
    sample_token_captured(logits, narrow, counts, rng, kcap);
    require(kcap.top.size() == 3, "top-k truncation bounds the captured support");

    // Greedy is a point mass, not an invented distribution.
    SamplingParams greedy = sp;
    greedy.temperature = 0.0f;
    training::TokenCapture gcap;
    rng = 33;
    const std::int32_t gtok = sample_token_captured(logits, greedy, counts, rng, gcap);
    require(gtok == 0, "greedy capture picks the argmax");
    require(gcap.processed_logprob == 0.0f, "greedy capture is a point mass");
    require(gcap.top.size() == 1 && gcap.top[0].token_id == 0, "greedy support has one element");

    // Raw versus processed: the diagnostic value tracks the untransformed row.
    SamplingParams raw = sp;
    raw.raw_logprobs = true;
    training::TokenCapture rcap;
    rng = 44;
    const std::int32_t rtok = sample_token_captured(logits, raw, counts, rng, rcap);
    const std::vector<double> raw_ref = reference_log_softmax(logits, 1.0f);
    require(rcap.raw_valid, "raw logprob recorded on request");
    require(std::fabs(rcap.raw_logprob - static_cast<float>(raw_ref[rtok])) < 2e-5f,
            "raw logprob is the pre-temperature log-softmax");
    require(rcap.raw_logprob < rcap.processed_logprob,
            "raw and processed differ once temperature is applied");

    // Capture is a no-op unless requested.
    SamplingParams off = sp;
    off.logprobs = false;
    training::TokenCapture offcap;
    rng = 55;
    (void)sample_token_captured(logits, off, counts, rng, offcap);
    require(offcap.token_id == -1 && offcap.top.empty(), "capture stays empty unless requested");

    // Request parsing and the mode gate.
    require(!training::parse_capture_request(json::Value::parse("{\"logprobs\":true}"), false, 8).logprobs,
            "capture request is ignored outside training-actor mode");
    const auto parsed = training::parse_capture_request(
        json::Value::parse("{\"logprobs\":true,\"top_logprobs\":8,\"return_token_ids\":true}"), true, 8);
    require(parsed.logprobs && parsed.top_logprobs == 8 && parsed.token_id_form,
            "capture request parsed in training-actor mode");
    require(training::parse_capture_request(json::Value::parse("{\"logprobs\":true}"), true, 8).top_logprobs == 8,
            "default top_logprobs applied when the request omits it");
    require(training::parse_capture_request(
                json::Value::parse("{\"logprobs\":true,\"top_logprobs\":9999}"), true, 8).top_logprobs ==
                training::CaptureOptions::kMaxTopLogprobs,
            "top_logprobs clamped to the configured maximum");
    require(!training::parse_capture_request(json::Value::parse("{\"logprobs\":false}"), true, 8).logprobs,
            "explicit logprobs=false disables capture");
}

// Cost of the capture at production vocabulary width. The Harness pipeline runs
// temperature 0.8 with top_p 1 and top_k -1, so the host sampler keeps the whole
// row; this measures what adding a top-8 capture costs on top of that.
void test_capture_cost() {
    constexpr int kVocab = 248320;
    std::vector<float> row(kVocab);
    for (int i = 0; i < kVocab; ++i)
        row[static_cast<std::size_t>(i)] = 8.0f * std::sin(static_cast<float>(i) * 7.0e-4f) - 1.0f;
    const std::vector<int> counts(kVocab, 0);

    SamplingParams plain;
    plain.temperature = 0.8f;
    plain.top_p = 1.0f;
    plain.top_k = 0;
    plain.max_tokens = 1;
    SamplingParams captured = plain;
    captured.logprobs = true;
    captured.top_logprobs = 8;

    constexpr int kIters = 5;
    auto measure = [&](bool capture) {
        std::vector<double> samples;
        for (int it = 0; it < kIters + 1; ++it) {
            std::uint32_t rng = 12345u + static_cast<std::uint32_t>(it);
            training::TokenCapture cap;
            const auto t0 = std::chrono::steady_clock::now();
            if (capture) {
                (void)sample_token_captured(row, captured, counts, rng, cap);
            } else {
                (void)sample_token(row, plain, counts, rng);
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (it > 0) samples.push_back(ms);  // first iteration warms the heap
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const double base_ms = measure(false);
    const double capture_ms = measure(true);
    std::cout << "capture cost: host sampler " << base_ms << " ms/token, with top-8 capture "
              << capture_ms << " ms/token (+" << (capture_ms / base_ms - 1.0) * 100.0 << "%)\n";
    require(capture_ms < base_ms * 1.25 + 1.0,
            "top-8 capture adds no more than a quarter of the untruncated host sample");
}

void test_tool_and_reasoning() {
    std::string raw = "some text <tool_call>\n<function=calc>\n<parameter=expr>\n2+2\n</parameter>\n<parameter=n>\n4\n</parameter>\n</function>\n</tool_call> trailing";
    json::Value calls = parse_tool_calls(raw);
    require(calls.is_array() && calls.as_array().size() == 1, "one tool call parsed");
    const auto& fn = calls.as_array()[0].get("function")->as_object();
    require(fn.at("name").as_string() == "calc", "tool name");
    const std::string args = fn.at("arguments").as_string();
    json::Value args_v = json::Value::parse(args);
    require(args_v.get_string("expr") == "2+2", "tool arg string");
    require(args_v.get("n")->as_number() == 4.0, "tool arg number");
    require(raw == "some text  trailing" || raw.find("<tool_call>") == std::string::npos, "tool block stripped from content");

    const auto [r, c] = split_reasoning("\x3c\x74\x68\x69\x6e\x6b\x3e" "let me think</think>final answer");
    require(r == "let me think", "reasoning extracted");
    require(c == "final answer", "content extracted");
    const auto [r2, c2] = split_reasoning("no think tags");
    require(r2.empty() && c2 == "no think tags", "no think tags -> all content");
}

// Minimal HTTP client.
std::string http_post(int port, const std::string& path, const std::string& body, bool& sse_out) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    require(fd >= 0, "socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    require(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "connect");
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    require(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()), "send");
    std::string resp;
    char buf[65536];
    sse_out = false;
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    if (resp.find("Content-Type: text/event-stream") != std::string::npos) sse_out = true;
    return resp;
}

std::string http_get(int port, const std::string& path) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { ::close(fd); return {}; }
    const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    std::string resp;
    char buf[65536];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
        const auto he = resp.find("\r\n\r\n");
        if (he != std::string::npos) {
            const std::string head = resp.substr(0, he);
            std::size_t cl = 0;
            const auto p = head.find("Content-Length: ");
            if (p != std::string::npos) cl = std::stoull(head.substr(p + 16));
            if (resp.size() >= he + 4 + cl) break;
        }
    }
    ::close(fd);
    return resp;
}

std::string body_of(const std::string& resp) {
    const auto p = resp.find("\r\n\r\n");
    return p == std::string::npos ? std::string() : resp.substr(p + 4);
}

void test_server_live() {
    MockBackendConfig mb;
    mb.model_id = "qwen4-35b-a3b-mock";
    mb.tokenizer_dir = std::filesystem::path(HOMEENGINE_SOURCE_DIR) ;  // overridden below if model exists
    const std::filesystem::path model;
    mb.tokenizer_dir = std::filesystem::exists(model) ? model : std::filesystem::path();

    OpenaiServerConfig cfg;
    cfg.port = 0;
    cfg.worker_threads = 4;
    cfg.backend = create_mock_backend(mb);
    cfg.metrics_log_path = "/tmp/openai_server_test_metrics.jsonl";
    std::remove(cfg.metrics_log_path.c_str());
    OpenaiServer server(std::move(cfg));
    std::thread t([&] { server.run(); });
    int port = 0;
    for (int i = 0; i < 200; ++i) {
        port = server.port();
        if (port > 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    require(port > 0, "server bound to ephemeral port");
    std::cout << "port = " << port << std::endl;

    std::cout << "calling /healthz..." << std::endl;
    const std::string health = http_get(port, "/healthz");
    std::cout << "healthz done, " << health.size() << " bytes" << std::endl;
    require(health.find("200 OK") != std::string::npos, "healthz 200");
    require(body_of(health).find("\"status\":\"ok\"") != std::string::npos, "healthz body");

    const std::string models = http_get(port, "/v1/models");
    require(body_of(models).find("qwen4-35b-a3b-mock") != std::string::npos, "models lists mock model");

    const std::string req_body = R"({
        "model": "qwen4-35b-a3b-mock",
        "messages": [{"role": "user", "content": "hello there"}],
        "max_tokens": 24,
        "temperature": 0.0
    })";
    bool sse = false;
    const std::string resp = http_post(port, "/v1/chat/completions", req_body, sse);
    require(!sse, "non-stream response is JSON");
    const json::Value r = json::Value::parse(body_of(resp));
    require(r.get("object")->as_string() == "chat.completion", "completion object");
    const json::Value& choice = r.get("choices")->as_array()[0];
    require(choice.get("message")->get_string("role") == "assistant", "assistant role");
    require(!choice.get("message")->get_string("content").empty(), "non-empty content");
    require(choice.get_string("finish_reason") == "stop" || choice.get_string("finish_reason") == "length", "finish reason");
    const json::Value* usage = r.find("usage");
    require(usage && usage->get_integer("prompt_tokens") > 0 && usage->get_integer("completion_tokens") > 0 &&
                usage->get_integer("total_tokens") ==
                    usage->get_integer("prompt_tokens") + usage->get_integer("completion_tokens"),
            "usage accounting");

    // streaming
    const std::string sreq = R"({
        "model": "qwen4-35b-a3b-mock",
        "messages": [{"role": "user", "content": "stream please"}],
        "max_tokens": 8,
        "stream": true,
        "stream_options": {"include_usage": true}
    })";
    const std::string sresp = http_post(port, "/v1/chat/completions", sreq, sse);
    require(sse, "stream response is SSE");
    require(sresp.find("data: {") != std::string::npos, "SSE data chunks");
    require(sresp.find("data: [DONE]") != std::string::npos, "SSE [DONE]");
    require(sresp.find("chat.completion.chunk") != std::string::npos, "SSE chunk object");

    // stop string
    const std::string stopreq = R"({
        "model": "qwen4-35b-a3b-mock",
        "messages": [{"role": "user", "content": "say mock"}],
        "max_tokens": 64,
        "stop": ["Mock"]
    })";
    const std::string stopresp = http_post(port, "/v1/chat/completions", stopreq, sse);
    const json::Value sr = json::Value::parse(body_of(stopresp));
    require(sr.get("choices")->as_array()[0].get_string("finish_reason") == "stop", "stop string -> finish stop");

    // error path: bad body
    const std::string bad = http_post(port, "/v1/chat/completions", "{not json", sse);
    require(bad.find("400") != std::string::npos, "malformed JSON -> 400");

    // metrics log written
    server.stop();
    t.join();
    require(std::filesystem::exists("/tmp/openai_server_test_metrics.jsonl"), "metrics log exists");
    std::ifstream in("/tmp/openai_server_test_metrics.jsonl");
    std::string line;
    int lines = 0;
    bool has_prefill_metrics = false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        ++lines;
        const auto record = json::Value::parse(line);
        const auto* prefill_ms = record.find("prefill_ms");
        const auto* prefill_tok_s = record.find("prefill_tok_s");
        if (!record.get_bool("error") && prefill_ms && prefill_ms->is_number() &&
            prefill_tok_s && prefill_tok_s->is_number()) {
            require(record.get_integer("prompt_tokens") > 0 && prefill_ms->as_number() > 0.0 &&
                        prefill_tok_s->as_number() > 0.0,
                    "successful metrics include separate prefill timing and throughput");
            has_prefill_metrics = true;
        }
    }
    require(lines >= 3, "metrics log has one line per request");
    require(has_prefill_metrics, "successful metrics include prefill measurements");

    std::cout << "server live tests OK on port " << port << "\n";
}

struct LiveServer {
    OpenaiServer server;
    std::thread runner;
    int port = 0;
    explicit LiveServer(OpenaiServerConfig cfg) : server(std::move(cfg)) {
        runner = std::thread([this] { server.run(); });
        for (int i = 0; i < 200; ++i) {
            port = server.port();
            if (port > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    ~LiveServer() { server.stop(); if (runner.joinable()) runner.join(); }
};

OpenaiServerConfig capture_test_config(bool training_actor, std::string model_id) {
    MockBackendConfig mb;
    mb.model_id = std::move(model_id);
    const std::filesystem::path model;
    mb.tokenizer_dir = std::filesystem::exists(model) ? model : std::filesystem::path();
    OpenaiServerConfig cfg;
    cfg.port = 0;
    cfg.worker_threads = 2;
    cfg.backend = create_mock_backend(mb);
    cfg.training_actor = training_actor;
    cfg.capture_top_logprobs = 8;
    return cfg;
}

const char* kCaptureRequestBody = R"({
    "model": "capture-mock",
    "messages": [{"role": "user", "content": "hello there"}],
    "max_tokens": 12,
    "temperature": 0.8,
    "top_p": 1.0,
    "logprobs": true,
    "top_logprobs": 8,
    "return_token_ids": true
})";

void test_capture_http() {
    LiveServer live(capture_test_config(true, "capture-mock"));
    require(live.port > 0, "capture server bound to ephemeral port");

    const std::string health = http_get(live.port, "/health");
    require(health.find("200 OK") != std::string::npos, "GET /health answers 200");
    require(http_get(live.port, "/healthz").find("200 OK") != std::string::npos,
            "GET /healthz still answers 200");

    const std::string info = body_of(http_get(live.port, "/server_info"));
    require(info.find("\"logprobs_mode\":\"processed_logprobs\"") != std::string::npos,
            "server_info advertises processed logprobs");
    require(info.find("\"training_actor\":true") != std::string::npos,
            "server_info reports training-actor mode");
    require(body_of(http_get(live.port, "/v1/models")).find("\"max_model_len\"") != std::string::npos,
            "models entry carries max_model_len");

    bool sse = false;
    const std::string resp = http_post(live.port, "/v1/chat/completions", kCaptureRequestBody, sse);
    require(!sse, "capture response is non-streaming JSON");
    const json::Value body = json::Value::parse(body_of(resp));

    const json::Value* prompt_ids = body.find("prompt_token_ids");
    require(prompt_ids != nullptr && prompt_ids->is_array() && !prompt_ids->as_array().empty(),
            "response carries the engine's prompt token ids");
    for (const auto& v : prompt_ids->as_array()) require(v.is_number(), "prompt token ids are integers");

    const json::Value& choice = body.get("choices")->as_array()[0];
    const json::Value* token_ids = choice.find("token_ids");
    require(token_ids != nullptr && token_ids->is_array() && !token_ids->as_array().empty(),
            "response carries generated token ids");
    const json::Value* logprobs = choice.find("logprobs");
    require(logprobs != nullptr && logprobs->is_object(), "logprobs is an object, not null");
    const json::Value& content = *logprobs->find("content");
    require(content.is_array(), "logprobs.content is an array");
    require(content.as_array().size() == token_ids->as_array().size(),
            "one logprob entry per generated token");

    for (std::size_t i = 0; i < content.as_array().size(); ++i) {
        const json::Value& entry = content.as_array()[i];
        const auto expected = "token_id:" + std::to_string(token_ids->as_array()[i].as_integer());
        require(entry.get_string("token") == expected,
                "logprob entry " + std::to_string(i) + " names its own token id");
        const double lp = entry.get_number("logprob", 1.0);
        require(std::isfinite(lp) && lp <= 0.0, "logprob " + std::to_string(i) + " is finite and non-positive");

        const json::Value& top = *entry.find("top_logprobs");
        require(top.is_array() && !top.as_array().empty(), "entry carries top_logprobs");
        require(top.as_array().size() <= 8, "top_logprobs respects the requested width");
        for (std::size_t j = 0; j < top.as_array().size(); ++j) {
            const json::Value& cand = top.as_array()[j];
            require(cand.get_string("token").rfind("token_id:", 0) == 0, "candidate token is a token id");
            const double clp = cand.get_number("logprob", 1.0);
            require(std::isfinite(clp) && clp <= 0.0, "candidate logprob is finite and non-positive");
            if (j > 0)
                require(clp <= top.as_array()[j - 1].get_number("logprob", 0.0),
                        "candidates are ordered by descending probability");
            if (cand.get_string("token") == expected) {
                require(std::fabs(clp - lp) < 1e-6,
                        "the sampled token carries the same value in content and top_logprobs");
            }
        }
        require(top.as_array()[0].get_number("logprob", 0.0) >= lp,
                "the best candidate is at least as probable as the sampled token");
    }

    // Non-regression: the same request against a standard server keeps the old shape.
    LiveServer standard(capture_test_config(false, "standard-mock"));
    const std::string plain = http_post(standard.port, "/v1/chat/completions", kCaptureRequestBody, sse);
    const json::Value plain_body = json::Value::parse(body_of(plain));
    const json::Value& plain_choice = plain_body.get("choices")->as_array()[0];
    require(plain_choice.get("logprobs")->is_null(), "standard mode still answers logprobs: null");
    require(plain_body.find("prompt_token_ids") == nullptr, "standard mode emits no prompt token ids");
    require(plain_choice.find("token_ids") == nullptr, "standard mode emits no completion token ids");
    require(standard.port > 0, "standard server bound");
}

void test_score_token_from_logits() {
    const std::vector<float> logits = capture_fixture_logits();
    const std::vector<int> counts(logits.size(), 0);
    const std::vector<double> raw_ref = reference_log_softmax(logits, 1.0f);
    const std::vector<double> t08_ref = reference_log_softmax(logits, 0.8f);

    // 1. Full support T=0.8: matches sample_token_captured across 64 seeds, zero RNG touched.
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.logprobs = true;
    sp.top_logprobs = 8;

    for (std::uint32_t seed = 1; seed <= 64; ++seed) {
        std::uint32_t rng = seed;
        training::TokenCapture cap;
        const std::int32_t tok = sample_token_captured(logits, sp, counts, rng, cap);
        const training::TokenScore sc = score_token_from_logits(logits, tok, sp, counts);
        require(sc.token_id == tok, "score preserves target token id");
        require(sc.in_support, "full-support token is in support");
        require(sc.argmax_token_id == 0, "argmax is token 0");
        require(std::fabs(sc.processed_logprob - cap.processed_logprob) < 1e-5f,
                "score processed_logprob matches sample_token_captured");
        require(std::fabs(sc.raw_logprob - static_cast<float>(raw_ref[tok])) < 2e-5f,
                "score raw_logprob matches untransformed log_softmax");
        require(std::fabs(sc.processed_logprob - static_cast<float>(t08_ref[tok])) < 2e-5f,
                "score processed_logprob matches tempered log_softmax");
        require(sc.top.size() == 8 && sc.top.size() == cap.top.size(), "score top-8 width matches");
        for (std::size_t j = 0; j < sc.top.size(); ++j) {
            require(sc.top[j].token_id == cap.top[j].token_id, "top candidate id matches");
            require(std::fabs(sc.top[j].logprob - cap.top[j].logprob) < 1e-5f,
                    "top candidate logprob matches");
        }
    }

    // 2. Greedy point-mass: target=0 -> in_support=true, processed=0; target=5 -> in_support=false, processed=-inf, raw finite.
    SamplingParams greedy = sp;
    greedy.temperature = 0.0f;
    {
        const auto s0 = score_token_from_logits(logits, 0, greedy, counts);
        require(s0.in_support && s0.processed_logprob == 0.0f, "greedy on argmax gives 0.0");
        const auto s5 = score_token_from_logits(logits, 5, greedy, counts);
        require(!s5.in_support && s5.processed_logprob == -std::numeric_limits<float>::infinity(),
                "greedy off argmax gives -inf processed");
        require(std::isfinite(s5.raw_logprob) && std::fabs(s5.raw_logprob - static_cast<float>(raw_ref[5])) < 2e-5f,
                "greedy off argmax keeps finite raw_logprob");
    }

    // 3. top_k=3 truncation: target=2 in support (renormalised > full support), target=10 out of support.
    SamplingParams tk = sp;
    tk.top_k = 3;
    {
        const auto s2 = score_token_from_logits(logits, 2, tk, counts);
        require(s2.in_support && s2.processed_logprob > static_cast<float>(t08_ref[2]),
                "top_k truncation raises kept processed_logprob");
        const auto s10 = score_token_from_logits(logits, 10, tk, counts);
        require(!s10.in_support && s10.processed_logprob == -std::numeric_limits<float>::infinity(),
                "top_k exclusion sets processed_logprob=-inf");
        require(std::isfinite(s10.raw_logprob), "top_k exclusion keeps finite raw_logprob");
    }

    // 4. Nucleus top_p=0.5: target=63 excluded, target=0 in support.
    SamplingParams np = sp;
    np.top_p = 0.5f;
    {
        const auto s0 = score_token_from_logits(logits, 0, np, counts);
        require(s0.in_support && s0.processed_logprob > static_cast<float>(t08_ref[0]),
                "nucleus truncation raises kept processed_logprob");
        const auto s_last = score_token_from_logits(logits, 63, np, counts);
        require(!s_last.in_support, "nucleus exclusion marks out-of-support");
    }

    // 5. Penalties shift processed distribution while raw_logprob remains untransformed.
    SamplingParams pen = sp;
    pen.presence_penalty = 5.0f;
    std::vector<int> pen_counts(logits.size(), 0);
    pen_counts[0] = 1;
    {
        const auto s0 = score_token_from_logits(logits, 0, pen, pen_counts);
        require(s0.argmax_token_id != 0, "penalty shifts argmax away from token 0");
        require(std::fabs(s0.raw_logprob - static_cast<float>(raw_ref[0])) < 2e-5f,
                "raw_logprob stays untransformed under penalties");
    }
}

void test_score_http() {
    bool sse = false;
    // Standard server (training_actor=false) must return 404 for /v1/score.
    {
        LiveServer standard(capture_test_config(false, "standard-mock"));
        const std::string resp = http_post(
            standard.port, "/v1/score",
            R"({"prompt_token_ids":[1,2,3],"target_token_ids":[4,5]})", sse);
        require(resp.find("404 Not Found") != std::string::npos,
                "standard server returns 404 on /v1/score");
    }

    LiveServer actor(capture_test_config(true, "actor-mock"));
    const std::string info_raw = http_get(actor.port, "/server_info");
    const json::Value info = json::Value::parse(body_of(info_raw));
    require(info.get_bool("teacher_forcing", false), "/server_info advertises teacher_forcing: true");

    // Score using prompt_token_ids + target_token_ids in decode mode.
    const std::string resp1 = http_post(
        actor.port, "/v1/score",
        R"({"prompt_token_ids":[1,100,200],"target_token_ids":[150,151],"temperature":0.8,"top_logprobs":4,"mode":"decode"})",
        sse);
    require(resp1.find("200 OK") != std::string::npos, "/v1/score returns 200 OK");
    const json::Value b1 = json::Value::parse(body_of(resp1));
    require(b1.get_string("object") == "score", "score object tag");
    require(b1.get_string("mode") == "decode", "score mode tag");
    const auto& content1 = b1.find("logprobs")->find("content")->as_array();
    require(content1.size() == 2, "two scored entries");
    require(content1[0].get_string("token") == "token_id:150", "token_id rendering");
    require(content1[0].get_bool("in_support", false), "full-support entry in_support=true");
    require(content1[0].find("logprob")->is_number() && content1[0].find("raw_logprob")->is_number(),
            "both processed and raw logprobs present");
    require(content1[0].get_number("logprob", 0.0) != content1[0].get_number("raw_logprob", 0.0),
            "T=0.8 processed logprob differs from raw_logprob");

    // Score using token_ids + score_start in prefill mode with greedy (likely out of support -> logprob: null).
    const std::string resp2 = http_post(
        actor.port, "/v1/score",
        R"({"token_ids":[1,100,200,150,151],"score_start":3,"temperature":0.0,"mode":"prefill"})",
        sse);
    require(resp2.find("200 OK") != std::string::npos, "/v1/score token_ids+score_start returns 200 OK");
    const json::Value b2 = json::Value::parse(body_of(resp2));
    require(b2.get_string("mode") == "prefill", "prefill mode tag");
    const auto& content2 = b2.find("logprobs")->find("content")->as_array();
    require(content2.size() == 2, "two scored entries from score_start=3");
    if (!content2[0].get_bool("in_support", true)) {
        require(content2[0].find("logprob")->is_null(), "out-of-support logprob serializes as null");
        require(content2[0].find("raw_logprob")->is_number(), "out-of-support raw_logprob remains finite");
    }

    // expected_policy_id mismatch returns 409 Conflict.
    const std::string resp409 = http_post(
        actor.port, "/v1/score",
        R"({"prompt_token_ids":[1,2],"target_token_ids":[3],"expected_policy_id":"wrong-policy"})",
        sse);
    require(resp409.find("409 Conflict") != std::string::npos,
            "/v1/score returns 409 Conflict on expected_policy_id mismatch");
}

}  // namespace

int main() {
    test_json();
    test_sampling();
    test_tool_and_reasoning();
    test_capture_sampling();
    test_capture_cost();
    test_server_live();
    test_capture_http();
    test_score_token_from_logits();
    test_score_http();
    std::cout << "OPENAI_SERVER_TEST_STATUS: PASS\n";
    return 0;
}
