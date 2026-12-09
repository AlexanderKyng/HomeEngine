#pragma once

// Persistent subprocess speaking the qwen4_chat_worker.py line protocol
// (C = chat template, D = decode w/o specials, R = raw decode, E = encode, Q = quit).
// Tokenization/chat templating live in the python worker; the C++ inference
// path never depends on Transformers.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>
#include <sys/types.h>

namespace homeengine::server {

class ChatWorker {
public:
    ChatWorker(const std::filesystem::path& source_dir, const std::filesystem::path& checkpoint);
    ~ChatWorker();

    ChatWorker(const ChatWorker&) = delete;
    ChatWorker& operator=(const ChatWorker&) = delete;

    // Sends one request line, returns the response line (without trailing newline).
    std::string request(const std::string& line);

    static std::vector<std::int32_t> parse_ids(const std::string& csv);

private:
    pid_t child_ = -1;
    FILE* in_ = nullptr;
    FILE* out_ = nullptr;
    std::mutex mu_;  // serializes request/response line pairs on the single pipe
};

}  // namespace homeengine::server
