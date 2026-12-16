#include "homeengine/mock_backend.hpp"
#include "homeengine/chat_worker.hpp"

#include "homeengine/json.hpp"

#include <cstring>
#include <stdexcept>

namespace homeengine::server {

namespace {

std::string b64_encode(std::string_view in) {
    static const char k[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (std::size_t i = 0; i < in.size(); i += 3) {
        const unsigned a = static_cast<unsigned char>(in[i]);
        const unsigned b = i + 1 < in.size() ? static_cast<unsigned char>(in[i + 1]) : 0;
        const unsigned c = i + 2 < in.size() ? static_cast<unsigned char>(in[i + 2]) : 0;
        out.push_back(k[a >> 2]);
        out.push_back(k[((a & 3) << 4) | (b >> 4)]);
        out.push_back(i + 1 < in.size() ? k[((b & 15) << 2) | (c >> 6)] : '=');
        out.push_back(i + 2 < in.size() ? k[c & 63] : '=');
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

class MockBackend : public IServingBackend {
public:
    explicit MockBackend(MockBackendConfig cfg, std::filesystem::path source_dir)
        : cfg_(std::move(cfg)), source_dir_(std::move(source_dir)) {
        if (!cfg_.tokenizer_dir.empty()) worker_ = std::make_unique<ChatWorker>(source_dir_, cfg_.tokenizer_dir);
    }

    [[nodiscard]] std::string model_id() const override { return cfg_.model_id; }
    [[nodiscard]] std::string backend_name() const override { return "mock"; }
    [[nodiscard]] int vocab_size() const override { return cfg_.vocab_size; }
    [[nodiscard]] std::vector<std::int32_t> eos_token_ids() const override { return cfg_.eos_token_ids; }
    [[nodiscard]] int context_window() const override { return cfg_.context_window; }

    [[nodiscard]] std::vector<std::int32_t> apply_chat_template(const json::Value& messages,
                                                                const json::Value* tools,
                                                                bool add_generation_prompt,
                                                                bool enable_thinking,
                                                                const std::string& reasoning_effort) override {
        if (worker_) {
            json::Value req = json::Value::object({
                {"messages", messages},
                {"add_generation_prompt", json::Value::boolean(add_generation_prompt)},
                {"enable_thinking", json::Value::boolean(enable_thinking)},
            });
            if (tools) req.as_object()["tools"] = *tools;
            if (!reasoning_effort.empty()) req.as_object()["reasoning_effort"] = json::Value::string(reasoning_effort);
            const std::string resp = worker_->request("C\t" + b64_encode(req.dump()));
            if (resp.rfind("C\t", 0) != 0) throw std::runtime_error("bad chat worker response");
            return ChatWorker::parse_ids(resp.substr(2));
        }
        // Naive: one token per whitespace-separated word of the concatenated contents.
        std::string text;
        for (const auto& m : messages.as_array()) {
            text += m.get_string("role") + ": ";
            const json::Value* c = m.find("content");
            if (c && c->is_string()) text += c->as_string();
            text += "\n";
        }
        std::vector<std::int32_t> ids{1};
        std::size_t pos = 0;
        while (pos < text.size()) {
            const auto sp = text.find_first_of(" \n", pos);
            const auto word = text.substr(pos, sp == std::string::npos ? std::string::npos : sp - pos);
            std::uint32_t h = 2166136261u;
            for (char ch : word) h = (h ^ static_cast<unsigned char>(ch)) * 16777619u;
            ids.push_back(100 + static_cast<std::int32_t>(h % (cfg_.vocab_size - 200)));
            if (sp == std::string::npos) break;
            pos = sp + 1;
        }
        if (add_generation_prompt) ids.push_back(2);
        return ids;
    }

    [[nodiscard]] std::string decode(const std::vector<std::int32_t>& ids, bool skip_special) override {
        if (worker_) {
            std::string line = (skip_special ? "D\t" : "R\t");
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (i) line.push_back(',');
                line += std::to_string(ids[i]);
            }
            const std::string resp = worker_->request(line);
            if (resp.size() < 2 || resp[1] != '\t') throw std::runtime_error("bad decode response");
            return b64_decode(std::string_view(resp).substr(2));
        }
        std::string out;
        for (auto id : ids) out += "tok_" + std::to_string(id) + " ";
        return out;
    }

    struct MockSession : Session {
        std::vector<std::int32_t> prompt;
        std::vector<std::int32_t> script;  // reply tokens to emit
        std::size_t pos = 0;
    };

    [[nodiscard]] std::unique_ptr<Session> create_session(int /*context_limit*/) override {
        return std::make_unique<MockSession>();
    }
    void destroy_session(Session& s) override { delete &s; }

    std::vector<float> forward_last_logits(Session& session, const std::vector<std::int32_t>& tokens) override {
        auto& ms = static_cast<MockSession&>(session);
        ms.prompt.insert(ms.prompt.end(), tokens.begin(), tokens.end());
        if (tokens.size() == 1 && !ms.script.empty()) ++ms.pos;  // decode step consumed one script token
        if (ms.script.empty()) {
            // Build the reply script once, from the last user-ish content in the prompt text.
            std::string last_user;
            if (worker_) {
                // Decode the prompt without specials and take the last user segment.
                const std::string text = decode(ms.prompt, true);
                const auto u = text.rfind("user\n");
                if (u != std::string::npos) {
                    const auto e = text.find("assistant\n", u);
                    last_user = text.substr(u + 5, e == std::string::npos ? std::string::npos : e - u - 5);
                }
            } else {
                for (auto id : ms.prompt) last_user += "tok_" + std::to_string(id) + " ";
            }
            if (last_user.size() > 60) last_user = last_user.substr(0, 60);
            const std::string reply = cfg_.reply_prefix + last_user + cfg_.reply_suffix;
            if (worker_) {
                const std::string resp = worker_->request("E\t" + b64_encode(reply));
                if (resp.rfind("E\t", 0) != 0) throw std::runtime_error("bad encode response");
                ms.script = ChatWorker::parse_ids(resp.substr(2));
                if (!ms.script.empty() && ms.script.front() == 248044) ms.script.erase(ms.script.begin());  // strip BOS
            } else {
                std::size_t pos = 0;
                while (pos < reply.size()) {
                    const auto sp = reply.find(' ', pos);
                    const auto word = reply.substr(pos, sp == std::string::npos ? std::string::npos : sp - pos);
                    std::uint32_t h = 2166136261u;
                    for (char ch : word) h = (h ^ static_cast<unsigned char>(ch)) * 16777619u;
                    ms.script.push_back(100 + static_cast<std::int32_t>(h % (cfg_.vocab_size - 200)));
                    if (sp == std::string::npos) break;
                    pos = sp + 1;
                }
            }
        }
        std::vector<float> logits(static_cast<std::size_t>(cfg_.vocab_size), -20.0f);
        const std::int32_t next = ms.pos < ms.script.size() ? ms.script[ms.pos] : cfg_.eos_token_ids.front();
        logits[static_cast<std::size_t>(next)] = 10.0f;
        return logits;
    }

private:
    MockBackendConfig cfg_;
    std::filesystem::path source_dir_;
    std::unique_ptr<ChatWorker> worker_;
};

}  // namespace

std::unique_ptr<IServingBackend> create_mock_backend(MockBackendConfig config) {
    return std::make_unique<MockBackend>(std::move(config), std::filesystem::path(HOMEENGINE_SOURCE_DIR));
}

}  // namespace homeengine::server
