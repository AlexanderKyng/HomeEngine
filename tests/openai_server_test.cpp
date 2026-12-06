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
    const std::filesystem::path model = "local/path";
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

}  // namespace

int main() {
    test_json();
    test_sampling();
    test_tool_and_reasoning();
    test_server_live();
    std::cout << "OPENAI_SERVER_TEST_STATUS: PASS\n";
    return 0;
}
