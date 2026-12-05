#include "homeengine/chat_worker.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <stdexcept>

namespace homeengine::server {

ChatWorker::ChatWorker(const std::filesystem::path& source_dir, const std::filesystem::path& checkpoint) {
    int to_child[2], from_child[2];
    if (pipe(to_child) != 0 || pipe(from_child) != 0) throw std::runtime_error("chat worker pipe failed");
    child_ = fork();
    if (child_ < 0) throw std::runtime_error("chat worker fork failed");
    if (child_ == 0) {
        dup2(to_child[0], STDIN_FILENO);
        dup2(from_child[1], STDOUT_FILENO);
        for (int fd : {to_child[0], to_child[1], from_child[0], from_child[1]}) close(fd);
        const auto worker = source_dir / "scripts" / "qwen4_chat_worker.py";
        const auto arg = checkpoint.string();
        const char* python = std::getenv("HOMEENGINE_PYTHON");
        if (python && *python)
            execlp(python, python, worker.c_str(), arg.c_str(), nullptr);
        else {
            execlp("python3", "python3", worker.c_str(), arg.c_str(), nullptr);
            execlp("python", "python", worker.c_str(), arg.c_str(), nullptr);
        }
        _exit(127);
    }
    close(to_child[0]);
    close(from_child[1]);
    in_ = fdopen(to_child[1], "w");
    out_ = fdopen(from_child[0], "r");
    if (!in_ || !out_) throw std::runtime_error("chat worker fdopen failed");
    setvbuf(in_, nullptr, _IOLBF, 0);
}

ChatWorker::~ChatWorker() {
    if (in_) { fputs("Q\n", in_); fclose(in_); }
    if (out_) fclose(out_);
    if (child_ > 0) { int status = 0; waitpid(child_, &status, 0); }
}

std::string ChatWorker::request(const std::string& line) {
    // One request line / one response line on a single pipe: concurrent callers
    // would interleave responses, so the whole exchange is serialized.
    std::lock_guard<std::mutex> lock(mu_);
    if (std::fprintf(in_, "%s\n", line.c_str()) < 0 || std::fflush(in_) != 0)
        throw std::runtime_error("chat worker write failed");
    std::string resp;
    int c;
    while ((c = std::fgetc(out_)) != EOF && c != '\n') resp.push_back(static_cast<char>(c));
    if (c == EOF) throw std::runtime_error("chat worker stopped unexpectedly");
    return resp;
}

std::vector<std::int32_t> ChatWorker::parse_ids(const std::string& csv) {
    std::vector<std::int32_t> ids;
    std::size_t pos = 0;
    while (pos < csv.size()) {
        const auto comma = csv.find(',', pos);
        const auto part = csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!part.empty()) {
            try {
                ids.push_back(static_cast<std::int32_t>(std::stoi(part)));
            } catch (const std::exception&) {
                throw std::runtime_error("chat worker: non-numeric id in response: '" + part + "'");
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return ids;
}

}  // namespace homeengine::server
