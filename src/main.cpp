#include "homeengine/qwen38_flash_next_model.hpp"
#include "homeengine/qwen38_text_runtime.hpp"
#include "homeengine/incremental_text.hpp"
#include "homeengine/looped_qwen4.hpp"
#include "homeengine/mock_backend.hpp"
#include "homeengine/openai_server.hpp"
#include "homeengine/qwen4_looped_backend.hpp"
#include "homeengine/training_actor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <atomic>
#include <csignal>
#include <thread>
#include <vector>

int run_probe();
int run_p2p_benchmark();
int run_memory_benchmark();
int run_looped_qwen4_info(int argc, char** argv);
int run_serve(int argc, char** argv);

namespace {

void cuda_check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

void print_usage(std::ostream& out) {
    out << "Usage:\n"
        << "  homeengine probe\n"
        << "  homeengine bench-p2p\n"
        << "  homeengine bench-memory\n"
        << "  homeengine qwen38-exl3 --checkpoint PATH --token-ids ID[,ID...] [options]\n\n"
        << "  homeengine generate --checkpoint PATH --prompt TEXT [--max-new-tokens N] [--n-cpu-moe N]\n\n"
        << "  homeengine chat --checkpoint PATH [--max-context N] [--max-new-tokens N] [--n-cpu-moe N]\n\n"
        << "Qwen3.8-Flash-Next EXL3 inference options:\n"
        << "  --checkpoint PATH     EXL3 checkpoint directory (or parent containing checkpoint/)\n"
        << "  --token-ids CSV       Prompt token IDs produced by an external tokenizer\n"
        << "  --n-cpu-moe N         Flash-Next only: place routed MoE layers [0,N) on CPU (0..48; default 0)\n"
        << "  --gpu-memory-limit-mib N  Maximum device memory used by inference (default: available VRAM)\n"
        << "  --max-new-tokens N    Greedy decode steps (default 1)\n"
        << "  --help                Show this help\n\n"
        << "  homeengine looped-qwen4-info --adapter PATH.safetensors [--json PATH.json] [--passes N]\n"
        << "      Inspect a native Looped Qwen4 recurrent-depth adapter: loop geometry,\n"
        << "      tensor inventory, pass-gate folding and a deterministic FP32 self-check.\n\n"
        << "  homeengine serve --backend mock|qwen4 [--port N] [options]\n"
        << "      OpenAI-compatible HTTP server (GET /v1/models, GET /healthz,\n"
        << "      POST /v1/chat/completions with streaming SSE). Default port: 8645.\n"
        << "      (8=H, 6=O, 4=M, 5=E -> HOME). Override with --port N.\n"
        << "      --backend qwen4: --checkpoint EXL3_DIR --tokenizer DIR [--adapter A.safetensors]\n"
        << "                       [--lora PEFT_DIR]  apply a PEFT LoRA to the self-attention projections\n"
        << "                       [--lora-swap]      start a swappable policy set on base, ready for /lora/*\n"
        << "                       [--lora-resident N] adapters held in VRAM at once (default 2)\n"
        << "      --loop-passes T (defaults to T=1 without an adapter; recurrent passes require one)\n"
        << "      --loop-cd-omega W (override LoopCD omega, e.g. 0.15; default from adapter JSON)\n"
        << "      --ple / --no-ple (enable/disable INT8 PLE/Engram layer; default enabled)\n"
        << "      --max-context N --prefill-chunk N --metrics-log PATH.jsonl --workers N\n"
        << "      --default-max-tokens N (max_tokens when the request omits it; default 512)\n"
        << "      --max-sessions N       concurrent sessions; sizes per-layer state pools (default 1)\n"
        << "      --multi-sequence      Native multi-sequence execution: several independent\n"
        << "                            sequences share one forward, each with its own context\n"
        << "                            length, KV cursor and recurrent state (default off)\n"
        << "      --multi-sequence-batch N  Batch rows to provision (default 4)\n"
        << "      --no-thinking --reasoning-effort high|xhigh|low|off --model-id STR\n"
        << "      --training-actor      Opt-in post-training actor mode: request-level\n"
        << "                            logprob/top-k capture, plus prompt and generated\n"
        << "                            token IDs in the chat response. Also enabled by\n"
        << "                            HOMEENGINE_TRAINING_ACTOR=1.\n"
        << "      --capture-top-logprobs N  Captured candidates when a logprobs request\n"
        << "                            omits top_logprobs (default 8, max 64)\n";
}

void print_generate_usage(std::ostream& out) {
    out << "Usage: homeengine generate --checkpoint PATH --prompt TEXT [options]\n"
        << "  --checkpoint PATH     Model checkpoint directory\n"
        << "  --tokenizer PATH      Tokenizer directory if separate from --checkpoint\n"
        << "  --prompt TEXT         Raw prompt text; tokenized with checkpoint tokenizer assets\n"
        << "  --max-new-tokens N    Maximum generated tokens (default 128)\n"
        << "  --n-cpu-moe N         Flash-Next only: CPU routed MoE layers [0,N) (0..48; default 0)\n"
        << "  --tp2                 Use TP=2 dual-GPU execution for Qwen3.8-27B\n"
        << "  --w6a8-otf            Use W6A8 OTF INT8 Tensor Core GEMMs for Qwen3.8-27B\n"
        << "  --w6a8-opt3a          Force the opt3a W6A8 prefill fallback\n"
        << "  --gdn-wy-prefill      Force Chunkwise WY v4 GDN prefill on qualified SM86 GPUs (default: auto)\n"
        << "  --gdn-rec-prefill     Force historical FP32 recurrent GDN prefill\n"
        << "  --splitkv-decode      Use split-KV attention for Qwen3.8-27B decode\n"
        << "  --sage-sm86-prefill   Use the SM86 SageAttention candidate for Qwen3.8-27B prefill\n"
        << "  --sage-int8-prefill   Force SM86 SageAttention INT8 for Qwen3.8-27B prefill\n"
        << "  --fa2-bf16-prefill    Force FlashAttention-2 BF16 fallback for Qwen3.8-27B prefill\n"
        << "  --paged-int8-kv       Use block-paged INT8 KV for Qwen3.8-27B\n"
        << "  --kv-backend NAME     KV cache backend: bf16, paged_int8, k8v2_kvarn, k4v2_kvarn\n"
        << "  --k8v2-kvarn          Shorthand for --kv-backend k8v2_kvarn\n"
        << "  --k4v2-kvarn          Shorthand for --kv-backend k4v2_kvarn\n"
        << "  --kvarn-pv-mode NAME  KVarN P x V MMA path: bf16 (default) or int8\n"
        << "  --kvarn-sink-tokens N Protected sink tokens (default 128; multiple of 128)\n"
        << "  --kvarn-sinkhorn-iters N KVarN dual-axis normalization iterations (default 8)\n"
        << "  --kv-page-size N      KV page size (default 16)\n"
        << "  --kv-max-pages N      Physical KV pages per attention layer (default: max context)\n"
        << "  --gpu-memory-limit-mib N  Maximum device memory used by inference (default: available VRAM)\n"
        << "  --logits-output PATH  Optional row-major BF16 prediction logits for fidelity analysis\n"
        << "  --help                Show this help\n";
}

void print_chat_usage(std::ostream& out) {
    out << "Usage: homeengine chat --checkpoint PATH [options]\n"
        << "  --checkpoint PATH      Model checkpoint directory\n"
        << "  --tokenizer PATH       Tokenizer directory if separate from --checkpoint\n"
        << "  --system TEXT          Optional initial system message\n"
        << "  --n-cpu-moe N          Flash-Next only: CPU routed MoE layers [0,N) (0..48; default 0)\n"
        << "  --tp2                  Use TP=2 dual-GPU execution for Qwen3.8-27B\n"
        << "  --w6a8-otf             Use W6A8 OTF INT8 Tensor Core GEMMs for Qwen3.8-27B\n"
        << "  --w6a8-opt3a           Force the opt3a W6A8 prefill fallback\n"
        << "  --gdn-wy-prefill       Force Chunkwise WY v4 GDN prefill on qualified SM86 GPUs (default: auto)\n"
        << "  --gdn-rec-prefill      Force historical FP32 recurrent GDN prefill\n"
        << "  --splitkv-decode       Use split-KV attention for Qwen3.8-27B decode\n"
        << "  --sage-sm86-prefill    Use the SM86 SageAttention candidate for Qwen3.8-27B prefill\n"
        << "  --sage-int8-prefill    Force SM86 SageAttention INT8 for Qwen3.8-27B prefill\n"
        << "  --fa2-bf16-prefill     Force FlashAttention-2 BF16 fallback for Qwen3.8-27B prefill\n"
        << "  --paged-int8-kv        Use block-paged INT8 KV for Qwen3.8-27B\n"
        << "  --kv-backend NAME      KV cache backend: bf16, paged_int8, k8v2_kvarn, k4v2_kvarn\n"
        << "  --k8v2-kvarn           Shorthand for --kv-backend k8v2_kvarn\n"
        << "  --k4v2-kvarn           Shorthand for --kv-backend k4v2_kvarn\n"
        << "  --kvarn-pv-mode NAME   KVarN P x V MMA path: bf16 (default) or int8\n"
        << "  --kvarn-sink-tokens N  Protected sink tokens (default 128; multiple of 128)\n"
        << "  --kvarn-sinkhorn-iters N KVarN dual-axis normalization iterations (default 8)\n"
        << "  --kv-page-size N       KV page size (default 16)\n"
        << "  --kv-max-pages N       Physical KV pages per attention layer (default: max context)\n"
        << "  --gpu-memory-limit-mib N Maximum device memory used by inference (default: available VRAM)\n"
        << "  --max-new-tokens N     Maximum assistant tokens per turn (default 128)\n"
        << "  --no-thinking          Use the checkpoint's no-thinking template variant\n"
        << "  --max-context N        Total conversation tokens (default 4096)\n"
        << "  --max-forward-tokens N Maximum tokens processed by one forward call (default 256)\n"
        << "  --token-trace PATH     Write the exact token sequence consumed by the persistent state\n"
        << "  --verify-reference     Compare final state/logits with a fresh full-transcript session\n"
        << "  /exit                  End the conversation\n";
}

int parse_int(std::string_view value, const char* option);
std::size_t parse_gpu_memory_limit_mib(std::string_view value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string_view::npos)
        throw std::invalid_argument("--gpu-memory-limit-mib expects a positive integer");
    std::size_t used = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(std::string(value), &used);
    } catch (...) {
        throw std::invalid_argument("--gpu-memory-limit-mib expects a positive integer");
    }
    if (used != value.size() || parsed == 0 || parsed > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("--gpu-memory-limit-mib expects a positive integer");
    return static_cast<std::size_t>(parsed);
}

std::string base64_encode(std::string_view input) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    output.reserve((input.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < input.size(); i += 3) {
        const auto a = static_cast<unsigned char>(input[i]);
        const auto b = i + 1 < input.size() ? static_cast<unsigned char>(input[i + 1]) : 0;
        const auto c = i + 2 < input.size() ? static_cast<unsigned char>(input[i + 2]) : 0;
        output.push_back(alphabet[a >> 2]);
        output.push_back(alphabet[((a & 3) << 4) | (b >> 4)]);
        output.push_back(i + 1 < input.size() ? alphabet[((b & 15) << 2) | (c >> 6)] : '=');
        output.push_back(i + 2 < input.size() ? alphabet[c & 63] : '=');
    }
    return output;
}

std::string base64_decode(std::string_view input) {
    std::array<int, 256> values{};
    values.fill(-1);
    const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i)
        values[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    std::string output;
    int accumulator = 0;
    int bits = -8;
    for (const unsigned char c : input) {
        if (c == '=') break;
        if (values[c] < 0) throw std::runtime_error("tokenizer returned invalid base64");
        accumulator = (accumulator << 6) | values[c];
        bits += 6;
        if (bits >= 0) {
            output.push_back(static_cast<char>((accumulator >> bits) & 255));
            bits -= 8;
        }
    }
    return output;
}

std::vector<std::string_view> split_fields(std::string_view line, char separator) {
    std::vector<std::string_view> fields;
    std::size_t begin = 0;
    for (;;) {
        const auto end = line.find(separator, begin);
        fields.push_back(line.substr(begin, end == std::string_view::npos ? line.size() - begin : end - begin));
        if (end == std::string_view::npos) return fields;
        begin = end + 1;
    }
}

class CheckpointTokenizer {
public:
    explicit CheckpointTokenizer(const std::filesystem::path& checkpoint) {
        int to_child[2], from_child[2];
        if (pipe(to_child) != 0 || pipe(from_child) != 0)
            throw std::runtime_error("could not create tokenizer pipes");
        child_ = fork();
        if (child_ < 0) throw std::runtime_error("could not start tokenizer worker");
        if (child_ == 0) {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[0]); close(to_child[1]);
            close(from_child[0]); close(from_child[1]);
            const auto worker = std::filesystem::path(HOMEENGINE_SOURCE_DIR) /
                                "scripts/tokenizer_worker.py";
            const auto checkpoint_arg = checkpoint.string();
            const char* python = std::getenv("HOMEENGINE_PYTHON");
            if (python && *python) {
                execlp(python, python, worker.c_str(), checkpoint_arg.c_str(), nullptr);
            } else {
                execlp("python3", "python3", worker.c_str(), checkpoint_arg.c_str(), nullptr);
                execlp("python", "python", worker.c_str(), checkpoint_arg.c_str(), nullptr);
            }
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        input_ = fdopen(to_child[1], "w");
        output_ = fdopen(from_child[0], "r");
        if (!input_ || !output_) throw std::runtime_error("could not open tokenizer worker pipes");
        setvbuf(input_, nullptr, _IOLBF, 0);
    }

    ~CheckpointTokenizer() {
        if (input_) { fputs("Q\n", input_); fclose(input_); }
        if (output_) fclose(output_);
        if (child_ > 0) { int status = 0; waitpid(child_, &status, 0); }
    }

    std::vector<std::int32_t> encode(std::string_view text, std::vector<int>& eos_ids) {
        request("E\t" + base64_encode(text));
        const auto fields = split_fields(response(), '\t');
        if (fields.size() != 4 || fields[0] != "E") throw std::runtime_error("malformed tokenizer encode response");
        eos_ids = parse_ids(fields[2]);
        return parse_ids32(fields[3]);
    }

    std::string decode(std::span<const int> ids) {
        std::string request_line = "D\t";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) request_line.push_back(',');
            request_line += std::to_string(ids[i]);
        }
        request(request_line);
        const auto fields = split_fields(response(), '\t');
        if (fields.size() != 2 || fields[0] != "D") throw std::runtime_error("malformed tokenizer decode response");
        return base64_decode(fields[1]);
    }

private:
    pid_t child_ = -1;
    FILE* input_ = nullptr;
    FILE* output_ = nullptr;
    std::vector<char> line_;

    void request(const std::string& value) {
        if (!input_ || std::fprintf(input_, "%s\n", value.c_str()) < 0 || std::fflush(input_) != 0)
            throw std::runtime_error("failed to send request to tokenizer worker");
    }

    std::string_view response() {
        line_.clear();
        int c;
        while ((c = std::fgetc(output_)) != EOF && c != '\n') line_.push_back(static_cast<char>(c));
        if (c == EOF) throw std::runtime_error("tokenizer worker stopped unexpectedly");
        return {line_.data(), line_.size()};
    }

    static std::vector<int> parse_ids(std::string_view csv) {
        std::vector<int> ids;
        if (csv.empty()) return ids;
        std::size_t begin = 0;
        while (begin < csv.size()) {
            const auto end = csv.find(',', begin);
            ids.push_back(parse_int(csv.substr(begin, end == std::string_view::npos ? csv.size() - begin : end - begin),
                                    "tokenizer token ID"));
            if (end == std::string_view::npos) break;
            begin = end + 1;
        }
        return ids;
    }

    static std::vector<std::int32_t> parse_ids32(std::string_view csv) {
        const auto parsed = parse_ids(csv);
        return {parsed.begin(), parsed.end()};
    }
};

class CheckpointChatTokenizer {
public:
    explicit CheckpointChatTokenizer(const std::filesystem::path& checkpoint) {
        int to_child[2], from_child[2];
        if (pipe(to_child) != 0 || pipe(from_child) != 0)
            throw std::runtime_error("could not create chat-tokenizer pipes");
        child_ = fork();
        if (child_ < 0) throw std::runtime_error("could not start chat-tokenizer worker");
        if (child_ == 0) {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[0]); close(to_child[1]);
            close(from_child[0]); close(from_child[1]);
            const auto worker = std::filesystem::path(HOMEENGINE_SOURCE_DIR) /
                                "scripts/chat_tokenizer_worker.py";
            const auto checkpoint_arg = checkpoint.string();
            const char* python = std::getenv("HOMEENGINE_PYTHON");
            if (python && *python) {
                execlp(python, python, worker.c_str(), checkpoint_arg.c_str(), nullptr);
            } else {
                execlp("python3", "python3", worker.c_str(), checkpoint_arg.c_str(), nullptr);
                execlp("python", "python", worker.c_str(), checkpoint_arg.c_str(), nullptr);
            }
            _exit(127);
        }
        close(to_child[0]);
        close(from_child[1]);
        input_ = fdopen(to_child[1], "w");
        output_ = fdopen(from_child[0], "r");
        if (!input_ || !output_) throw std::runtime_error("could not open chat-tokenizer pipes");
        setvbuf(input_, nullptr, _IOLBF, 0);
    }

    ~CheckpointChatTokenizer() {
        if (input_) { fputs("Q\n", input_); fclose(input_); }
        if (output_) fclose(output_);
        if (child_ > 0) { int status = 0; waitpid(child_, &status, 0); }
    }

    std::vector<std::int32_t> initial(std::string_view user, std::string_view system, bool enable_thinking) {
        return ids_request("I\t" + base64_encode(json_message(user, system, enable_thinking)));
    }

    std::vector<std::int32_t> next_user(std::string_view user, bool enable_thinking) {
        return ids_request("U\t" + base64_encode(json_message(user, {}, enable_thinking)));
    }

    std::string decode(std::span<const int> ids) {
        std::string line = "D\t";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) line.push_back(',');
            line += std::to_string(ids[i]);
        }
        request(line);
        const auto fields = split_fields(response(), '\t');
        if (fields.size() != 2 || fields[0] != "D") throw std::runtime_error("malformed chat-tokenizer decode response");
        return base64_decode(fields[1]);
    }

private:
    pid_t child_ = -1;
    FILE* input_ = nullptr;
    FILE* output_ = nullptr;
    std::vector<char> line_;

    static std::string json_message(std::string_view user, std::string_view system, bool enable_thinking) {
        auto quote = [](std::string_view value) {
            std::string out = "\"";
            for (unsigned char c : value) {
                if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
                else if (c == '\n') out += "\\n";
                else if (c == '\r') out += "\\r";
                else if (c == '\t') out += "\\t";
                else if (c < 0x20) throw std::invalid_argument("chat message contains an unsupported control character");
                else out.push_back(static_cast<char>(c));
            }
            out.push_back('"');
            return out;
        };
        std::string json = "{\"user\":" + quote(user);
        if (!system.empty()) json += ",\"system\":" + quote(system);
        json += enable_thinking ? ",\"enable_thinking\":true" : ",\"enable_thinking\":false";
        return json + "}";
    }

    std::vector<std::int32_t> ids_request(const std::string& line) {
        request(line);
        const auto fields = split_fields(response(), '\t');
        if (fields.size() != 2 || (fields[0] != "I" && fields[0] != "U"))
            throw std::runtime_error("malformed chat-tokenizer IDs response");
        std::vector<std::int32_t> ids;
        if (fields[1].empty()) return ids;
        for (const auto field : split_fields(fields[1], ','))
            ids.push_back(static_cast<std::int32_t>(parse_int(field, "chat-tokenizer token ID")));
        return ids;
    }

    void request(const std::string& value) {
        if (!input_ || std::fprintf(input_, "%s\n", value.c_str()) < 0 || std::fflush(input_) != 0)
            throw std::runtime_error("failed to send request to chat-tokenizer worker");
    }

    std::string_view response() {
        line_.clear();
        int c;
        while ((c = std::fgetc(output_)) != EOF && c != '\n') line_.push_back(static_cast<char>(c));
        if (c == EOF) throw std::runtime_error("chat-tokenizer worker stopped unexpectedly");
        return {line_.data(), line_.size()};
    }
};

int parse_int(std::string_view value, const char* option) {
    std::size_t used = 0;
    int parsed = 0;
    try {
        parsed = std::stoi(std::string(value), &used);
    } catch (...) {
        throw std::invalid_argument(std::string(option) + " expects an integer");
    }
    if (used != value.size()) throw std::invalid_argument(std::string(option) + " expects an integer");
    return parsed;
}

std::vector<std::int32_t> parse_token_ids(std::string_view csv) {
    std::vector<std::int32_t> ids;
    std::size_t begin = 0;
    while (begin < csv.size()) {
        const auto end = csv.find(',', begin);
        const auto part = csv.substr(begin, end == std::string_view::npos ? csv.size() - begin : end - begin);
        if (part.empty()) throw std::invalid_argument("--token-ids contains an empty token ID");
        const int id = parse_int(part, "--token-ids");
        if (id < 0) throw std::invalid_argument("--token-ids values must be non-negative");
        ids.push_back(id);
        if (end == std::string_view::npos) break;
        begin = end + 1;
    }
    if (ids.empty()) throw std::invalid_argument("--token-ids requires at least one token ID");
    return ids;
}

int greedy_argmax(const std::vector<std::uint16_t>& bf16, std::size_t offset, std::size_t count) {
    if (offset + count > bf16.size()) throw std::runtime_error("logits buffer is too small");
    float best = -std::numeric_limits<float>::infinity();
    int best_id = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float value = std::bit_cast<float>(static_cast<std::uint32_t>(bf16[offset + i]) << 16);
        if (value > best) { best = value; best_id = static_cast<int>(i); }
    }
    return best_id;
}

std::vector<std::size_t> cuda_used_by_device() {
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "query visible CUDA devices for memory sample");
    if (device_count < 1) throw std::runtime_error("no visible CUDA devices for memory sample");
    int original = 0;
    cuda_check(cudaGetDevice(&original), "get CUDA device for memory sample");
    std::vector<std::size_t> used(static_cast<std::size_t>(device_count));
    for (int device = 0; device < device_count; ++device) {
        cuda_check(cudaSetDevice(device), "select CUDA device for memory sample");
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "sample CUDA memory");
        used[static_cast<std::size_t>(device)] = total_bytes - free_bytes;
    }
    cuda_check(cudaSetDevice(original), "restore CUDA device after memory sample");
    return used;
}

std::vector<std::uint8_t> copy_tensor_bytes(const homeengine::cuda::DeviceTensor& tensor) {
    if (!tensor) return {};
    std::vector<std::uint8_t> bytes(tensor.byte_size());
    int original = 0;
    cuda_check(cudaGetDevice(&original), "get CUDA device for state comparison");
    cuda_check(cudaSetDevice(tensor.device()), "select state tensor device");
    cuda_check(cudaMemcpy(bytes.data(), tensor.data(), bytes.size(), cudaMemcpyDeviceToHost),
               "copy state tensor for comparison");
    cuda_check(cudaSetDevice(original), "restore CUDA device after state comparison");
    return bytes;
}

std::uint64_t hash_state(const homeengine::runtime::Qwen38FlashNextTextState& state) {
    std::uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash](const homeengine::cuda::DeviceTensor& tensor) {
        for (const auto value : copy_tensor_bytes(tensor)) {
            hash ^= value;
            hash *= 1099511628211ULL;
        }
    };
    // One M-RoPE table serves every QSA layer of a state set, so mixing it per layer would hash the
    // same bytes ten times and say nothing about the state.
    bool rope_mixed = false;
    for (const auto& layer : state.layers) {
        if (layer.kind == homeengine::runtime::LayerKind::Gdn) {
            mix(layer.gdn.conv_state);
            mix(layer.gdn.recurrent_state);
        } else {
            mix(layer.qsa.k_cache);
            mix(layer.qsa.v_cache);
            mix(layer.qsa.k8_cache);
            mix(layer.qsa.k8_scales);
            mix(layer.qsa.v8_cache);
            mix(layer.qsa.v8_scales);
            mix(layer.qsa.indexer_k_cache);
            if (!rope_mixed && layer.qsa.rope) {
                mix(layer.qsa.pos_cos());
                mix(layer.qsa.pos_sin());
                rope_mixed = true;
            }
            mix(layer.qsa.valid_mask);
            hash ^= static_cast<std::uint64_t>(layer.qsa.current_seq_len);
            hash *= 1099511628211ULL;
        }
    }
    mix(state.ple_conv_state);
    return hash;
}

double cosine_similarity_bf16(std::span<const std::uint16_t> a,
                              std::span<const std::uint16_t> b,
                              float& max_abs,
                              float& rmse) {
    if (a.size() != b.size() || a.empty()) throw std::invalid_argument("logit comparison size mismatch");
    double dot = 0.0, aa = 0.0, bb = 0.0, squared = 0.0;
    max_abs = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float av = std::bit_cast<float>(static_cast<std::uint32_t>(a[i]) << 16);
        const float bv = std::bit_cast<float>(static_cast<std::uint32_t>(b[i]) << 16);
        const double diff = static_cast<double>(av) - bv;
        dot += static_cast<double>(av) * bv;
        aa += static_cast<double>(av) * av;
        bb += static_cast<double>(bv) * bv;
        squared += diff * diff;
        max_abs = std::max(max_abs, static_cast<float>(std::abs(diff)));
    }
    rmse = static_cast<float>(std::sqrt(squared / a.size()));
    return dot / std::sqrt(aa * bb);
}

int run_qwen38_exl3(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") { print_usage(std::cout); return 0; }
    std::filesystem::path checkpoint;
    std::vector<std::int32_t> prompt_ids;
    int n_cpu_moe = 0;
    int max_new_tokens = 1;
    std::size_t gpu_memory_limit_mib = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") { print_usage(std::cout); return 0; }
        if (i + 1 >= argc) throw std::invalid_argument(std::string(arg) + " requires a value");
        const std::string_view value(argv[++i]);
        if (arg == "--checkpoint") checkpoint = value;
        else if (arg == "--token-ids") prompt_ids = parse_token_ids(value);
        else if (arg == "--n-cpu-moe") n_cpu_moe = parse_int(value, "--n-cpu-moe");
        else if (arg == "--gpu-memory-limit-mib") gpu_memory_limit_mib = parse_gpu_memory_limit_mib(value);
        else if (arg == "--max-new-tokens") max_new_tokens = parse_int(value, "--max-new-tokens");
        else throw std::invalid_argument("unknown inference option: " + std::string(arg));
    }
    if (checkpoint.empty()) throw std::invalid_argument("--checkpoint is required");
    if (prompt_ids.empty()) throw std::invalid_argument("--token-ids is required");
    if (n_cpu_moe < 0 || n_cpu_moe > 48)
        throw std::invalid_argument("--n-cpu-moe must be in [0, 48], got " + std::to_string(n_cpu_moe));
    if (max_new_tokens < 0 || max_new_tokens > 4096)
        throw std::invalid_argument("--max-new-tokens must be in [0, 4096]");

    using namespace homeengine::runtime;
    Qwen38AdaptiveRuntimeConfig config;
    config.checkpoint_dir = checkpoint;
    config.max_context = static_cast<int>(prompt_ids.size()) + max_new_tokens + 1;
    config.max_forward_tokens = static_cast<int>(prompt_ids.size());
    config.flash_next_n_cpu_moe = n_cpu_moe;
    config.flash_next_gpu_memory_limit_mib = gpu_memory_limit_mib;
    config.flash_next_caller_logits_tokens = 1;
    Qwen38AdaptiveTextRuntime model(std::move(config));
    const bool use_flash_next_greedy = model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext;
    const auto vocab_size = static_cast<std::size_t>(model.checkpoint_info().vocab_size);
    for (const auto id : prompt_ids) {
        if (static_cast<std::size_t>(id) >= vocab_size)
            throw std::invalid_argument("--token-ids contains an ID outside the checkpoint vocabulary");
    }
    const auto load_start = std::chrono::steady_clock::now();
    model.load();
    const auto load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    auto state = model.create_state();
    std::uint16_t* logits_device = nullptr;
    const std::size_t prefill_logit_count = (use_flash_next_greedy ? 1 : prompt_ids.size()) * vocab_size;
    cuda_check(cudaMalloc(&logits_device, prefill_logit_count * sizeof(std::uint16_t)), "allocate logits output");
    std::vector<std::uint16_t> logits(vocab_size);
    const auto prefill_start = std::chrono::steady_clock::now();
    int prefill_next;
    if (use_flash_next_greedy) {
        prefill_next = model.forward_greedy(prompt_ids, 1, static_cast<int>(prompt_ids.size()), state);
    } else {
        model.forward(prompt_ids, 1, static_cast<int>(prompt_ids.size()), state, logits_device);
    }
    const double prefill_wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - prefill_start).count();
    if (!use_flash_next_greedy) {
        cuda_check(cudaMemcpy(logits.data(), logits_device + (prompt_ids.size() - 1) * vocab_size,
                              vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "copy final prefill logits");
        prefill_next = greedy_argmax(logits, 0, vocab_size);
    }
    const double prefill_ms = model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext
        ? model.flash_next_last_prefill_latency().count() / 1000.0 : prefill_wall_ms;
    std::cout << "prefill_tokens=" << prompt_ids.size() << " prefill_latency_ms=" << prefill_ms
              << " next_token_id=" << prefill_next << '\n';

    std::vector<int> generated;
    generated.reserve(static_cast<std::size_t>(max_new_tokens));
    int token = prefill_next;
    double decode_total_ms = 0.0;
    for (int step = 0; step < max_new_tokens; ++step) {
        generated.push_back(token);
        const std::int32_t decode_token = token;
        const auto decode_start = std::chrono::steady_clock::now();
        if (use_flash_next_greedy) {
            token = model.forward_greedy(std::span<const std::int32_t>(&decode_token, 1), 1, 1, state);
        } else {
            model.forward(std::span<const std::int32_t>(&decode_token, 1), 1, 1, state, logits_device);
        }
        const double latency_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - decode_start).count();
        decode_total_ms += latency_ms;
        if (!use_flash_next_greedy) {
            cuda_check(cudaMemcpy(logits.data(), logits_device, vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                       "copy decode logits");
            token = greedy_argmax(logits, 0, vocab_size);
        }
        std::cout << "decode_step=" << step << " input_token_id=" << generated.back()
                  << " next_token_id=" << token << " latency_ms=" << latency_ms << '\n';
    }
    if (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext) {
        const auto memory = model.flash_next_memory_report(state);
        std::cout << "n_cpu_moe=" << n_cpu_moe << " cpu_moe_layers="
                  << (n_cpu_moe == 0 ? "none" : "0-" + std::to_string(n_cpu_moe - 1))
                  << " routed_experts_cpu=" << 512 * n_cpu_moe
                  << " routed_experts_gpu=" << 512 * (48 - n_cpu_moe) << '\n'
                  << "cpu_moe_compressed_resident_mib=" << memory.cpu_moe_expert_bytes / 1048576.0
                  << " cpu_moe_workspace_mib=" << memory.cpu_moe_workspace_bytes / 1048576.0
                  << " cpu_moe_pinned_workspace_mib=" << memory.cpu_moe_pinned_workspace_bytes / 1048576.0
                  << " host_rss_mib=" << memory.host_rss_bytes / 1048576.0
                  << " host_peak_rss_mib=" << memory.host_peak_rss_bytes / 1048576.0
                  << " cuda_used_mib=" << memory.cuda_used_bytes / 1048576.0 << '\n';
        for (std::size_t i = 0; i < memory.gpu_device_ids.size(); ++i) {
            if (memory.gpu_device_ids[i] < 0) continue;
            std::cout << "gpu_memory device=" << memory.gpu_device_ids[i]
                      << " assigned_layers=" << memory.gpu_layer_counts[i]
                      << " used_mib=" << memory.gpu_used_bytes[i] / 1048576.0
                      << " total_mib=" << memory.gpu_total_bytes[i] / 1048576.0 << '\n';
        }
    } else {
        std::cout << "model_family=Qwen3.8-27B n_cpu_moe=0\n";
    }
    std::cout << "decode_steps=" << max_new_tokens << " decode_total_ms=" << decode_total_ms
              << " decode_mean_ms=" << (max_new_tokens ? decode_total_ms / max_new_tokens : 0.0)
              << " generated_token_ids=";
    for (std::size_t i = 0; i < generated.size(); ++i) std::cout << (i ? "," : "") << generated[i];
    std::cout << '\n';
    cuda_check(cudaFree(logits_device), "free logits output");
    std::cout << "model_load_ms=" << load_ms << " inference_status=PASS\n";
    return 0;
}

int run_generate(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") { print_generate_usage(std::cout); return 0; }
    std::filesystem::path checkpoint;
    std::filesystem::path tokenizer_dir;
    std::filesystem::path logits_output;
    std::string prompt;
    bool prompt_set = false;
    bool enable_tp2 = false;
    bool enable_w6a8_otf = false;
    bool force_w6a8_opt3a_prefill = false;
    bool enable_gdn_wy_prefill = false;
    bool force_gdn_rec_prefill = false;
    bool enable_splitkv_decode = false;
    bool enable_sage_sm86_prefill = false;
    auto prefill_attention_backend = homeengine::runtime::PrefillAttentionBackend::Auto;
    bool enable_paged_int8_kv = false;
    auto kv_cache_backend = homeengine::runtime::KvCacheBackend::ContiguousBf16;
    auto kvarn_pv_mode = homeengine::runtime::KvarnPvMmaMode::Bf16Fp32Mma;
    auto rope_profile = homeengine::runtime::RopeProfile::Native;
    int kvarn_sink_tokens = 128;
    int kvarn_sinkhorn_iters = 8;
    int n_cpu_moe = 0;
    int max_new_tokens = 128;
    int kv_page_size = 16;
    int max_kv_physical_pages = 0;
    std::size_t gpu_memory_limit_mib = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") { print_generate_usage(std::cout); return 0; }
        if (arg == "--tp2") { enable_tp2 = true; continue; }
        if (arg == "--w6a8-otf") { enable_w6a8_otf = true; continue; }
        if (arg == "--w6a8-opt3a") { force_w6a8_opt3a_prefill = true; continue; }
        if (arg == "--gdn-wy-prefill") { enable_gdn_wy_prefill = true; continue; }
        if (arg == "--gdn-rec-prefill") { force_gdn_rec_prefill = true; continue; }
        if (arg == "--splitkv-decode") { enable_splitkv_decode = true; continue; }
        if (arg == "--sage-sm86-prefill") { enable_sage_sm86_prefill = true; continue; }
        if (arg == "--sage-int8-prefill") {
            prefill_attention_backend = homeengine::runtime::PrefillAttentionBackend::SageInt8;
            continue;
        }
        if (arg == "--fa2-bf16-prefill") {
            enable_sage_sm86_prefill = true;
            prefill_attention_backend = homeengine::runtime::PrefillAttentionBackend::FlashAttn2Bf16;
            continue;
        }
        if (arg == "--paged-int8-kv") {
            enable_paged_int8_kv = true;
            kv_cache_backend = homeengine::runtime::KvCacheBackend::PagedInt8;
            continue;
        }
        if (arg == "--k8v2-kvarn") { kv_cache_backend = homeengine::runtime::KvCacheBackend::K8V2Kvarn; continue; }
        if (arg == "--k4v2-kvarn") { kv_cache_backend = homeengine::runtime::KvCacheBackend::K4V2Kvarn; continue; }
        if (arg == "--yarn2") { rope_profile = homeengine::runtime::RopeProfile::Yarn2; continue; }
        if (i + 1 >= argc) throw std::invalid_argument(std::string(arg) + " requires a value");
        const std::string_view value(argv[++i]);
        if (arg == "--checkpoint") checkpoint = value;
        else if (arg == "--tokenizer") tokenizer_dir = value;
        else if (arg == "--prompt") { prompt = value; prompt_set = true; }
        else if (arg == "--n-cpu-moe") n_cpu_moe = parse_int(value, "--n-cpu-moe");
        else if (arg == "--gpu-memory-limit-mib") gpu_memory_limit_mib = parse_gpu_memory_limit_mib(value);
        else if (arg == "--max-new-tokens") max_new_tokens = parse_int(value, "--max-new-tokens");
        else if (arg == "--kv-page-size") kv_page_size = parse_int(value, "--kv-page-size");
        else if (arg == "--kv-max-pages") max_kv_physical_pages = parse_int(value, "--kv-max-pages");
        else if (arg == "--kv-backend") {
            if (value == "bf16") kv_cache_backend = homeengine::runtime::KvCacheBackend::ContiguousBf16;
            else if (value == "paged_int8") { kv_cache_backend = homeengine::runtime::KvCacheBackend::PagedInt8; enable_paged_int8_kv = true; }
            else if (value == "k8v2_kvarn" || value == "k8v2") kv_cache_backend = homeengine::runtime::KvCacheBackend::K8V2Kvarn;
            else if (value == "k4v2_kvarn" || value == "k4v2") kv_cache_backend = homeengine::runtime::KvCacheBackend::K4V2Kvarn;
            else throw std::invalid_argument("unknown --kv-backend value: " + std::string(value));
        }
        else if (arg == "--kvarn-pv-mode") {
            if (value == "bf16") kvarn_pv_mode = homeengine::runtime::KvarnPvMmaMode::Bf16Fp32Mma;
            else if (value == "int8") kvarn_pv_mode = homeengine::runtime::KvarnPvMmaMode::Int8Mma;
            else throw std::invalid_argument("unknown --kvarn-pv-mode value: " + std::string(value));
        }
        else if (arg == "--kvarn-sink-tokens") kvarn_sink_tokens = parse_int(value, "--kvarn-sink-tokens");
        else if (arg == "--kvarn-sinkhorn-iters") kvarn_sinkhorn_iters = parse_int(value, "--kvarn-sinkhorn-iters");
        else if (arg == "--rope-profile") {
            if (value == "native" || value == "default") rope_profile = homeengine::runtime::RopeProfile::Native;
            else if (value == "yarn2") rope_profile = homeengine::runtime::RopeProfile::Yarn2;
            else throw std::invalid_argument("unknown --rope-profile value: " + std::string(value));
        }
        else if (arg == "--logits-output") logits_output = value;
        else throw std::invalid_argument("unknown generation option: " + std::string(arg));
    }
    if (checkpoint.empty()) throw std::invalid_argument("--checkpoint is required");
    if (enable_gdn_wy_prefill && force_gdn_rec_prefill)
        throw std::invalid_argument("--gdn-wy-prefill and --gdn-rec-prefill cannot be used together");
    if (!prompt_set) throw std::invalid_argument("--prompt is required");
    if (n_cpu_moe < 0 || n_cpu_moe > 48)
        throw std::invalid_argument("--n-cpu-moe must be in [0, 48], got " + std::to_string(n_cpu_moe));
    if (max_new_tokens < 0 || max_new_tokens > 4096)
        throw std::invalid_argument("--max-new-tokens must be in [0, 4096]");

    CheckpointTokenizer tokenizer(tokenizer_dir.empty() ? checkpoint : tokenizer_dir);
    std::vector<int> eos_ids;
    const auto prompt_ids = tokenizer.encode(prompt, eos_ids);
    if (prompt_ids.empty()) throw std::invalid_argument("prompt produced no tokens");
    const auto max_seq = prompt_ids.size() + static_cast<std::size_t>(max_new_tokens);
    if (max_seq > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("prompt and generation length exceed runtime position limits");

    using namespace homeengine::runtime;
    Qwen38AdaptiveRuntimeConfig config;
    config.checkpoint_dir = checkpoint;
    config.max_context = std::max(static_cast<int>(max_seq), 2);
    config.max_forward_tokens = static_cast<int>(prompt_ids.size());
    config.flash_next_n_cpu_moe = n_cpu_moe;
    config.flash_next_gpu_memory_limit_mib = gpu_memory_limit_mib;
    config.flash_next_caller_logits_tokens = logits_output.empty() ? 1 : prompt_ids.size();
    config.enable_splitkv_decode = enable_splitkv_decode;
    config.enable_tp2 = enable_tp2;
    config.enable_w6a8_otf = enable_w6a8_otf;
    config.force_w6a8_opt3a_prefill = force_w6a8_opt3a_prefill;
    config.gdn_prefill_backend = force_gdn_rec_prefill
        ? GdnPrefillBackend::RecurrenceFp32
        : (enable_gdn_wy_prefill ? GdnPrefillBackend::WyV4 : GdnPrefillBackend::Auto);
    config.enable_gdn_wy_prefill = enable_gdn_wy_prefill;
    config.enable_sage_sm86_prefill = enable_sage_sm86_prefill;
    config.prefill_attention_backend = prefill_attention_backend;
    config.enable_paged_int8_kv = enable_paged_int8_kv;
    config.kv_page_size = kv_page_size;
    config.max_kv_physical_pages = max_kv_physical_pages;
    config.kv_cache_backend = kv_cache_backend;
    config.kvarn_pv_mma_mode = kvarn_pv_mode;
    config.kvarn_sink_tokens = kvarn_sink_tokens;
    config.kvarn_sinkhorn_iters = kvarn_sinkhorn_iters;
    config.rope_profile = rope_profile;

    Qwen38AdaptiveTextRuntime model(std::move(config));
    const auto vocab_size = static_cast<std::size_t>(model.checkpoint_info().vocab_size);
    const bool use_flash_next_greedy = logits_output.empty() &&
        model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext;
    const auto load_start = std::chrono::steady_clock::now();
    auto* standard_output = std::cout.rdbuf(std::cerr.rdbuf());
    model.load();
    std::cout.rdbuf(standard_output);
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start).count();
    auto state = model.create_state();
    std::uint16_t* logits_device = nullptr;
    const std::size_t caller_logit_rows = use_flash_next_greedy ? 1 : prompt_ids.size();
    cuda_check(cudaMalloc(&logits_device, caller_logit_rows * vocab_size * sizeof(std::uint16_t)),
               "allocate generation logits");
    std::vector<std::uint16_t> logits(vocab_size);
    std::ofstream logits_file;
    if (!logits_output.empty()) {
        logits_file.open(logits_output, std::ios::binary | std::ios::trunc);
        if (!logits_file) throw std::runtime_error("could not create logits output: " + logits_output.string());
    }
    const auto prefill_start = std::chrono::steady_clock::now();
    int next_token;
    if (use_flash_next_greedy) {
        next_token = model.forward_greedy(prompt_ids, 1, static_cast<int>(prompt_ids.size()), state);
    } else {
        model.forward(prompt_ids, 1, static_cast<int>(prompt_ids.size()), state, logits_device);
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - prefill_start).count();
    if (!use_flash_next_greedy) {
        const auto* last_logits = logits_device + (prompt_ids.size() - 1) * vocab_size;
        cuda_check(cudaMemcpy(logits.data(), last_logits, vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                   "copy final prefill logits");
        next_token = greedy_argmax(logits, 0, vocab_size);
        if (logits_file) logits_file.write(reinterpret_cast<const char*>(logits.data()),
                                           static_cast<std::streamsize>(logits.size() * sizeof(std::uint16_t)));
    }
    const auto cuda_used_after_prefill = cuda_used_by_device();
    auto cuda_used_decode_min = cuda_used_after_prefill;
    auto cuda_used_decode_max = cuda_used_after_prefill;

    std::vector<int> generated;
    generated.reserve(static_cast<std::size_t>(max_new_tokens));
    std::string emitted;
    double decode_total_ms = 0.0;
    double ttft_ms = 0.0;
    std::size_t decode_calls = 0;
    for (int step = 0; step < max_new_tokens; ++step) {
        const int token = next_token;
        generated.push_back(token);
        if (std::find(eos_ids.begin(), eos_ids.end(), token) == eos_ids.end()) {
            const std::string decoded = tokenizer.decode(generated);
            const auto complete = homeengine::complete_utf8_prefix(decoded);
            if (!std::string_view(decoded).starts_with(emitted))
                throw std::runtime_error("incremental tokenizer decode changed already emitted text");
            if (complete > emitted.size()) {
                const auto delta = std::string_view(decoded).substr(emitted.size(), complete - emitted.size());
                std::cout.write(delta.data(), static_cast<std::streamsize>(delta.size()));
                std::cout.flush();
                emitted.append(delta);
            }
        }
        if (step == 0) {
            ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - prefill_start).count();
        }
        if (std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end() || step + 1 == max_new_tokens) break;

        const std::int32_t decode_token = token;
        const auto decode_start = std::chrono::steady_clock::now();
        if (use_flash_next_greedy) {
            next_token = model.forward_greedy(std::span<const std::int32_t>(&decode_token, 1), 1, 1, state);
        } else {
            model.forward(std::span<const std::int32_t>(&decode_token, 1), 1, 1, state, logits_device);
            cuda_check(cudaMemcpy(logits.data(), logits_device, vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                       "copy decode logits");
            if (logits_file) logits_file.write(reinterpret_cast<const char*>(logits.data()),
                                               static_cast<std::streamsize>(logits.size() * sizeof(std::uint16_t)));
            next_token = greedy_argmax(logits, 0, vocab_size);
        }
        const auto cuda_used = cuda_used_by_device();
        for (std::size_t device = 0; device < cuda_used.size(); ++device) {
            cuda_used_decode_min[device] = std::min(cuda_used_decode_min[device], cuda_used[device]);
            cuda_used_decode_max[device] = std::max(cuda_used_decode_max[device], cuda_used[device]);
        }
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - decode_start).count();
        decode_total_ms += elapsed;
        ++decode_calls;
    }
    const bool terminated = !generated.empty() &&
        std::find(eos_ids.begin(), eos_ids.end(), generated.back()) != eos_ids.end();
    if (!terminated && !generated.empty()) {
        const auto final_text = tokenizer.decode(generated);
        if (!std::string_view(final_text).starts_with(emitted))
            throw std::runtime_error("final tokenizer decode changed already emitted text");
        const auto tail = std::string_view(final_text).substr(emitted.size());
        std::cout.write(tail.data(), static_cast<std::streamsize>(tail.size()));
        std::cout.flush();
        emitted.append(tail);
    }
    std::cout << '\n';

    const auto memory = model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext
        ? model.flash_next_memory_report(state) : Qwen38FlashNextTextMemoryReport{};
    std::size_t gdn_ready = 0;
    int qsa_cached = 0;
    if (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext) {
        const auto& flash_state = std::get<Qwen38FlashNextTextState>(state);
        for (const auto& layer : flash_state.layers) {
            if (layer.kind == LayerKind::Gdn) gdn_ready += layer.gdn.has_previous_state ? 1 : 0;
            else qsa_cached = std::max(qsa_cached, layer.qsa.current_seq_len);
        }
    }
    std::cerr << "generation_status=PASS model_family="
              << (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38_27B
                      ? "Qwen3.8-27B" : "Qwen3.8-Flash-Next")
              << " prompt_tokens=" << prompt_ids.size()
              << " generated_tokens=" << generated.size() << " terminated=" << (terminated ? "true" : "false")
              << " n_cpu_moe=" << n_cpu_moe << " model_initializations=1 model_loads=1 state_instances=1 model_load_ms=" << load_ms
              << " prefill_ms=" << prefill_ms
              << " prefill_tokens_per_second=" << (prefill_ms > 0 ? prompt_ids.size() * 1000.0 / prefill_ms : 0.0)
              << " ttft_ms=" << ttft_ms << " decode_calls=" << decode_calls
              << " decode_tokens_per_second=" << (decode_total_ms > 0 ? decode_calls * 1000.0 / decode_total_ms : 0.0)
              << " decode_total_ms=" << decode_total_ms;
    if (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext) {
        std::cerr << " gdn_states_ready=" << gdn_ready
                  << " gpu_resident_weights_mib=" << memory.resident_layer_weight_bytes / 1048576.0
                  << " qsa_cached_tokens=" << qsa_cached
                  << " ple_history=" << std::get<Qwen38FlashNextTextState>(state).ple_token_history[0]
                  << ',' << std::get<Qwen38FlashNextTextState>(state).ple_token_history[1]
                  << " host_rss_mib=" << memory.host_rss_bytes / 1048576.0
                  << " host_peak_rss_mib=" << memory.host_peak_rss_bytes / 1048576.0
                  << " cpu_moe_compressed_mib=" << memory.cpu_moe_expert_bytes / 1048576.0
                  << " cpu_moe_workspace_mib=" << memory.cpu_moe_workspace_bytes / 1048576.0;
    } else {
        std::cerr << " dense_state_tokens=" << std::get<Qwen35DenseTextState>(state).sequence_length;
    }
    std::cerr << '\n';
    if (logits_file) {
        logits_file.flush();
        if (!logits_file) throw std::runtime_error("failed while writing generation logits");
        std::cerr << "logits_output=" << logits_output << " logits_rows=" << generated.size()
                  << " logits_dtype=bf16 vocab_size=" << vocab_size << '\n';
    }
    std::cerr << "generated_token_ids=";
    for (std::size_t i = 0; i < generated.size(); ++i) std::cerr << (i ? "," : "") << generated[i];
    std::cerr << '\n';
    for (std::size_t i = 0; i < memory.gpu_device_ids.size(); ++i) {
        if (memory.gpu_device_ids[i] < 0) continue;
        std::cerr << "gpu_memory device=" << memory.gpu_device_ids[i]
                  << " used_mib=" << memory.gpu_used_bytes[i] / 1048576.0
                  << " total_mib=" << memory.gpu_total_bytes[i] / 1048576.0
                  << " after_prefill_used_mib=" << cuda_used_after_prefill[i] / 1048576.0
                  << " decode_used_min_mib=" << cuda_used_decode_min[i] / 1048576.0
                  << " decode_used_max_mib=" << cuda_used_decode_max[i] / 1048576.0
                  << " decode_used_delta_max_mib="
                  << (static_cast<double>(cuda_used_decode_max[i]) - cuda_used_after_prefill[i]) / 1048576.0 << '\n';
    }
    cuda_check(cudaFree(logits_device), "free generation logits");
    return 0;
}

int run_chat(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[2]) == "--help") { print_chat_usage(std::cout); return 0; }
    std::filesystem::path checkpoint;
    std::filesystem::path tokenizer_dir;
    std::filesystem::path token_trace;
    std::string system_message;
    int n_cpu_moe = 0;
    int max_new_tokens = 128;
    int max_context = 4096;
    int max_forward_tokens = 256;
    int kv_page_size = 16;
    int max_kv_physical_pages = 0;
    std::size_t gpu_memory_limit_mib = 0;
    bool verify_reference = false;
    bool enable_thinking = true;
    bool enable_tp2 = false;
    bool enable_w6a8_otf = false;
    bool force_w6a8_opt3a_prefill = false;
    bool enable_gdn_wy_prefill = false;
    bool force_gdn_rec_prefill = false;
    bool enable_splitkv_decode = false;
    bool enable_sage_sm86_prefill = false;
    auto prefill_attention_backend = homeengine::runtime::PrefillAttentionBackend::Auto;
    bool enable_paged_int8_kv = false;
    auto kv_cache_backend = homeengine::runtime::KvCacheBackend::ContiguousBf16;
    auto kvarn_pv_mode = homeengine::runtime::KvarnPvMmaMode::Bf16Fp32Mma;
    auto rope_profile = homeengine::runtime::RopeProfile::Native;
    int kvarn_sink_tokens = 128;
    int kvarn_sinkhorn_iters = 8;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") { print_chat_usage(std::cout); return 0; }
        if (arg == "--verify-reference") { verify_reference = true; continue; }
        if (arg == "--no-thinking") { enable_thinking = false; continue; }
        if (arg == "--tp2") { enable_tp2 = true; continue; }
        if (arg == "--w6a8-otf") { enable_w6a8_otf = true; continue; }
        if (arg == "--w6a8-opt3a") { force_w6a8_opt3a_prefill = true; continue; }
        if (arg == "--gdn-wy-prefill") { enable_gdn_wy_prefill = true; continue; }
        if (arg == "--gdn-rec-prefill") { force_gdn_rec_prefill = true; continue; }
        if (arg == "--splitkv-decode") { enable_splitkv_decode = true; continue; }
        if (arg == "--sage-sm86-prefill") { enable_sage_sm86_prefill = true; continue; }
        if (arg == "--sage-int8-prefill") {
            prefill_attention_backend = homeengine::runtime::PrefillAttentionBackend::SageInt8;
            continue;
        }
        if (arg == "--fa2-bf16-prefill") {
            enable_sage_sm86_prefill = true;
            prefill_attention_backend = homeengine::runtime::PrefillAttentionBackend::FlashAttn2Bf16;
            continue;
        }
        if (arg == "--paged-int8-kv") {
            enable_paged_int8_kv = true;
            kv_cache_backend = homeengine::runtime::KvCacheBackend::PagedInt8;
            continue;
        }
        if (arg == "--k8v2-kvarn") { kv_cache_backend = homeengine::runtime::KvCacheBackend::K8V2Kvarn; continue; }
        if (arg == "--k4v2-kvarn") { kv_cache_backend = homeengine::runtime::KvCacheBackend::K4V2Kvarn; continue; }
        if (arg == "--yarn2") { rope_profile = homeengine::runtime::RopeProfile::Yarn2; continue; }
        if (i + 1 >= argc) throw std::invalid_argument(std::string(arg) + " requires a value");
        const std::string_view value(argv[++i]);
        if (arg == "--checkpoint") checkpoint = value;
        else if (arg == "--tokenizer") tokenizer_dir = value;
        else if (arg == "--system") system_message = value;
        else if (arg == "--n-cpu-moe") n_cpu_moe = parse_int(value, "--n-cpu-moe");
        else if (arg == "--gpu-memory-limit-mib") gpu_memory_limit_mib = parse_gpu_memory_limit_mib(value);
        else if (arg == "--max-new-tokens") max_new_tokens = parse_int(value, "--max-new-tokens");
        else if (arg == "--max-context") max_context = parse_int(value, "--max-context");
        else if (arg == "--max-forward-tokens") max_forward_tokens = parse_int(value, "--max-forward-tokens");
        else if (arg == "--kv-page-size") kv_page_size = parse_int(value, "--kv-page-size");
        else if (arg == "--kv-max-pages") max_kv_physical_pages = parse_int(value, "--kv-max-pages");
        else if (arg == "--kv-backend") {
            if (value == "bf16") kv_cache_backend = homeengine::runtime::KvCacheBackend::ContiguousBf16;
            else if (value == "paged_int8") { kv_cache_backend = homeengine::runtime::KvCacheBackend::PagedInt8; enable_paged_int8_kv = true; }
            else if (value == "k8v2_kvarn" || value == "k8v2") kv_cache_backend = homeengine::runtime::KvCacheBackend::K8V2Kvarn;
            else if (value == "k4v2_kvarn" || value == "k4v2") kv_cache_backend = homeengine::runtime::KvCacheBackend::K4V2Kvarn;
            else throw std::invalid_argument("unknown --kv-backend value: " + std::string(value));
        }
        else if (arg == "--kvarn-pv-mode") {
            if (value == "bf16") kvarn_pv_mode = homeengine::runtime::KvarnPvMmaMode::Bf16Fp32Mma;
            else if (value == "int8") kvarn_pv_mode = homeengine::runtime::KvarnPvMmaMode::Int8Mma;
            else throw std::invalid_argument("unknown --kvarn-pv-mode value: " + std::string(value));
        }
        else if (arg == "--kvarn-sink-tokens") kvarn_sink_tokens = parse_int(value, "--kvarn-sink-tokens");
        else if (arg == "--kvarn-sinkhorn-iters") kvarn_sinkhorn_iters = parse_int(value, "--kvarn-sinkhorn-iters");
        else if (arg == "--token-trace") token_trace = value;
        else throw std::invalid_argument("unknown chat option: " + std::string(arg));
    }
    if (checkpoint.empty()) throw std::invalid_argument("--checkpoint is required");
    if (enable_gdn_wy_prefill && force_gdn_rec_prefill)
        throw std::invalid_argument("--gdn-wy-prefill and --gdn-rec-prefill cannot be used together");
    if (n_cpu_moe < 0 || n_cpu_moe > 48)
        throw std::invalid_argument("--n-cpu-moe must be in [0, 48], got " + std::to_string(n_cpu_moe));
    if (max_new_tokens < 1 || max_new_tokens > 4096)
        throw std::invalid_argument("--max-new-tokens must be in [1, 4096]");
    if (max_context < 2 || max_context > 524288)
        throw std::invalid_argument("--max-context must be in [2, 524288]");
    if (max_forward_tokens < 1 || max_forward_tokens > max_context)
        throw std::invalid_argument("--max-forward-tokens must be in [1, --max-context]");

    CheckpointChatTokenizer tokenizer(tokenizer_dir.empty() ? checkpoint : tokenizer_dir);
    std::cout << "HomeEngine chat ready. Enter /exit to finish.\n> " << std::flush;
    std::string user_text;
    if (!std::getline(std::cin, user_text) || user_text == "/exit") return 0;
    auto input_ids = tokenizer.initial(user_text, system_message, enable_thinking);
    std::vector<std::int32_t> conversation_tokens = input_ids;
    if (input_ids.empty()) throw std::invalid_argument("chat template produced no tokens");
    if (input_ids.size() > static_cast<std::size_t>(max_context))
        throw std::runtime_error("context limit is too small for the initial chat-template prompt (" +
                                 std::to_string(input_ids.size()) + " tokens > " + std::to_string(max_context) + ")");
    if (input_ids.size() > static_cast<std::size_t>(max_forward_tokens))
        throw std::runtime_error("initial chat-template prompt exceeds --max-forward-tokens; increase that limit");

    using namespace homeengine::runtime;
    Qwen38AdaptiveRuntimeConfig config;
    config.checkpoint_dir = checkpoint;
    config.max_context = max_context;
    config.max_forward_tokens = max_forward_tokens;
    config.flash_next_n_cpu_moe = n_cpu_moe;
    config.flash_next_gpu_memory_limit_mib = gpu_memory_limit_mib;
    config.flash_next_caller_logits_tokens = verify_reference
        ? static_cast<std::size_t>(max_forward_tokens) : 1;
    config.enable_splitkv_decode = enable_splitkv_decode;
    config.enable_tp2 = enable_tp2;
    config.enable_w6a8_otf = enable_w6a8_otf;
    config.force_w6a8_opt3a_prefill = force_w6a8_opt3a_prefill;
    config.gdn_prefill_backend = force_gdn_rec_prefill
        ? GdnPrefillBackend::RecurrenceFp32
        : (enable_gdn_wy_prefill ? GdnPrefillBackend::WyV4 : GdnPrefillBackend::Auto);
    config.enable_gdn_wy_prefill = enable_gdn_wy_prefill;
    config.enable_sage_sm86_prefill = enable_sage_sm86_prefill;
    config.prefill_attention_backend = prefill_attention_backend;
    config.enable_paged_int8_kv = enable_paged_int8_kv;
    config.kv_page_size = kv_page_size;
    config.max_kv_physical_pages = max_kv_physical_pages;
    config.kv_cache_backend = kv_cache_backend;
    config.kvarn_pv_mma_mode = kvarn_pv_mode;
    config.kvarn_sink_tokens = kvarn_sink_tokens;
    config.kvarn_sinkhorn_iters = kvarn_sinkhorn_iters;
    config.rope_profile = rope_profile;
    Qwen38AdaptiveTextRuntime model(std::move(config));
    const auto vocab_size = static_cast<std::size_t>(model.checkpoint_info().vocab_size);
    const bool use_flash_next_greedy = !verify_reference &&
        model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext;
    if (verify_reference && model.checkpoint_info().family == Qwen38ModelFamily::Qwen38_27B)
        throw std::invalid_argument("--verify-reference is currently available only for Flash-Next");

    const auto load_start = std::chrono::steady_clock::now();
    auto* standard_output = std::cout.rdbuf(std::cerr.rdbuf());
    model.load();
    std::cout.rdbuf(standard_output);
    const double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start).count();
    auto state = model.create_state();
    std::uint16_t* logits_device = nullptr;
    const std::size_t caller_logit_rows = use_flash_next_greedy ? 1 : static_cast<std::size_t>(max_forward_tokens);
    cuda_check(cudaMalloc(&logits_device, caller_logit_rows * vocab_size * sizeof(std::uint16_t)),
               "allocate chat logits");
    std::vector<std::uint16_t> logits(vocab_size);
    const auto initial_start = std::chrono::steady_clock::now();
    int next_token;
    if (use_flash_next_greedy) {
        next_token = model.forward_greedy(input_ids, 1, static_cast<int>(input_ids.size()), state);
    } else {
        model.forward(input_ids, 1, static_cast<int>(input_ids.size()), state, logits_device);
        cuda_check(cudaMemcpy(logits.data(), logits_device + (input_ids.size() - 1) * vocab_size,
                              vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "copy chat prefill logits");
        next_token = greedy_argmax(logits, 0, vocab_size);
    }
    double first_prefill_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - initial_start).count();
    std::size_t sequence_tokens = input_ids.size();
    std::vector<std::size_t> forward_chunks{input_ids.size()};
    std::size_t total_prefill_tokens = input_ids.size();
    double total_prefill_ms = first_prefill_ms;
    std::size_t total_decode_tokens = 0;
    double total_decode_ms = 0.0;
    double first_ttft_ms = 0.0;
    bool first_token_seen = false;
    int completed_turns = 0;
    bool pending_token = false;
    std::int32_t pending_id = 0;
    bool previous_was_im_end = false;
    bool end_of_text = false;
    bool context_error = false;
    auto cuda_min = cuda_used_by_device();
    auto cuda_max = cuda_min;

    for (;;) {
        std::vector<int> generated;
        generated.reserve(static_cast<std::size_t>(max_new_tokens));
        std::string emitted;
        double decode_ms = 0.0;
        std::size_t decode_calls = 0;
        bool context_stopped = false;
        for (int step = 0; step < max_new_tokens; ++step) {
            const int token = next_token;
            generated.push_back(token);
            if (!first_token_seen) {
                first_token_seen = true;
                first_ttft_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - initial_start).count();
            }
            if (token == 248044) { end_of_text = true; break; }
            if (token == 248046) {
                previous_was_im_end = true;
                pending_token = true;
                pending_id = token;
                break;
            }

            const std::string decoded = tokenizer.decode(generated);
            const auto complete = homeengine::complete_utf8_prefix(decoded);
            if (!std::string_view(decoded).starts_with(emitted))
                throw std::runtime_error("incremental chat decode changed already emitted UTF-8 text");
            if (complete > emitted.size()) {
                const auto delta = std::string_view(decoded).substr(emitted.size(), complete - emitted.size());
                std::cout.write(delta.data(), static_cast<std::streamsize>(delta.size()));
                std::cout.flush();
                emitted.append(delta);
            }

            if (step + 1 == max_new_tokens || sequence_tokens >= static_cast<std::size_t>(max_context)) {
                pending_token = true;
                pending_id = token;
                context_stopped = sequence_tokens >= static_cast<std::size_t>(max_context);
                break;
            }
            const auto decode_start = std::chrono::steady_clock::now();
            const std::int32_t decode_token = token;
            if (use_flash_next_greedy) {
                next_token = model.forward_greedy(std::span<const std::int32_t>(&decode_token, 1), 1, 1, state);
            } else {
                model.forward(std::span<const std::int32_t>(&decode_token, 1), 1, 1, state, logits_device);
            }
            conversation_tokens.push_back(decode_token);
            if (!use_flash_next_greedy) {
                cuda_check(cudaMemcpy(logits.data(), logits_device, vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                           "copy chat decode logits");
                next_token = greedy_argmax(logits, 0, vocab_size);
            }
            ++sequence_tokens;
            forward_chunks.push_back(1);
            ++decode_calls;
            const double elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - decode_start).count();
            decode_ms += elapsed;
            const auto current_cuda = cuda_used_by_device();
            for (std::size_t d = 0; d < current_cuda.size(); ++d) {
                cuda_min[d] = std::min(cuda_min[d], current_cuda[d]);
                cuda_max[d] = std::max(cuda_max[d], current_cuda[d]);
            }
        }
        if (!end_of_text && !generated.empty()) {
            const std::string final_text = tokenizer.decode(generated);
            if (!std::string_view(final_text).starts_with(emitted))
                throw std::runtime_error("final chat decode changed already emitted UTF-8 text");
            const auto tail = std::string_view(final_text).substr(emitted.size());
            std::cout.write(tail.data(), static_cast<std::streamsize>(tail.size()));
            std::cout.flush();
        }
        ++completed_turns;
        total_decode_tokens += decode_calls;
        total_decode_ms += decode_ms;
        std::cout << '\n';
        int qsa_seq_min = std::numeric_limits<int>::max();
        int qsa_seq_max = 0;
        int qsa_layers = 0;
        int gdn_ready = 0;
        if (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38FlashNext) {
            const auto& flash_state = std::get<Qwen38FlashNextTextState>(state);
            for (const auto& layer : flash_state.layers) {
                if (layer.kind == LayerKind::Gdn) {
                    gdn_ready += layer.gdn.has_previous_state ? 1 : 0;
                } else {
                    qsa_seq_min = std::min(qsa_seq_min, layer.qsa.current_seq_len);
                    qsa_seq_max = std::max(qsa_seq_max, layer.qsa.current_seq_len);
                    ++qsa_layers;
                }
            }
            if (qsa_layers == 0 || qsa_seq_min != static_cast<int>(sequence_tokens) ||
                qsa_seq_max != static_cast<int>(sequence_tokens) || gdn_ready == 0)
                throw std::runtime_error("chat model state length/readiness does not match the continuous token sequence");
        } else if (std::get<Qwen35DenseTextState>(state).sequence_length !=
                   static_cast<int>(sequence_tokens)) {
            throw std::runtime_error("Qwen3.8-27B chat state length does not match the token sequence");
        }
        double allocation_delta_mib = 0.0;
        for (std::size_t d = 0; d < cuda_max.size(); ++d)
            allocation_delta_mib = std::max(allocation_delta_mib,
                (static_cast<double>(cuda_max[d]) - cuda_min[d]) / 1048576.0);
        std::cerr << "chat_turn=" << completed_turns << " model_family="
                  << (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38_27B
                          ? "Qwen3.8-27B" : "Qwen3.8-Flash-Next")
                  << " response_tokens=" << generated.size()
                  << " decode_calls=" << decode_calls << " decode_ms=" << decode_ms
                  << " decode_tokens_per_second=" << (decode_ms > 0 ? decode_calls * 1000.0 / decode_ms : 0.0)
                  << " context_tokens=" << sequence_tokens
                  << " qsa_layers=" << qsa_layers << " qsa_seq_min=" << qsa_seq_min
                  << " qsa_seq_max=" << qsa_seq_max << " gdn_states_ready=" << gdn_ready
                  << " cuda_delta_max_mib=" << allocation_delta_mib << '\n';
        std::cerr << "chat_generated_token_ids=";
        for (std::size_t i = 0; i < generated.size(); ++i)
            std::cerr << (i ? "," : "") << generated[i];
        std::cerr << '\n';

        if (end_of_text) {
            std::cerr << "assistant_eos=endoftext conversation_end=true\n";
            break;
        }
        if (context_stopped)
            std::cerr << "context_limit_reached=true; response stopped before another model-state append\n";

        std::cout << "> " << std::flush;
        if (!std::getline(std::cin, user_text) || user_text == "/exit") break;
        auto suffix = tokenizer.next_user(user_text, enable_thinking);
        std::vector<std::int32_t> append;
        append.reserve((pending_token ? 1U : 0U) + (previous_was_im_end ? 0U : 1U) + 1U + suffix.size());
        if (pending_token) append.push_back(pending_id);
        if (!previous_was_im_end) append.push_back(248046);
        append.push_back(198);  // The checkpoint template places a newline after every completed turn.
        append.insert(append.end(), suffix.begin(), suffix.end());
        if (append.empty() || append.size() > static_cast<std::size_t>(max_forward_tokens)) {
            std::cerr << "context_limit_error: next chat-template suffix needs " << append.size()
                      << " tokens, exceeding --max-forward-tokens=" << max_forward_tokens << '\n';
            context_error = true;
            break;
        }
        if (sequence_tokens + append.size() > static_cast<std::size_t>(max_context)) {
            std::cerr << "context_limit_error: conversation needs " << (sequence_tokens + append.size())
                      << " tokens but --max-context=" << max_context
                      << "; history was preserved and no tokens were appended\n";
            context_error = true;
            break;
        }
        const auto append_start = std::chrono::steady_clock::now();
        if (use_flash_next_greedy) {
            next_token = model.forward_greedy(append, 1, static_cast<int>(append.size()), state);
        } else {
            model.forward(append, 1, static_cast<int>(append.size()), state, logits_device);
        }
        conversation_tokens.insert(conversation_tokens.end(), append.begin(), append.end());
        sequence_tokens += append.size();
        forward_chunks.push_back(append.size());
        if (!use_flash_next_greedy) {
            cuda_check(cudaMemcpy(logits.data(), logits_device + (append.size() - 1) * vocab_size,
                                  vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                       "copy appended chat logits");
            next_token = greedy_argmax(logits, 0, vocab_size);
        }
        const double append_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - append_start).count();
        total_prefill_ms += append_ms;
        total_prefill_tokens += append.size();
        pending_token = false;
        previous_was_im_end = false;
        std::cerr << "chat_prefill turn=" << (completed_turns + 1) << " appended_tokens=" << append.size()
                  << " prefill_ms=" << append_ms
                  << " prefill_tokens_per_second=" << append.size() * 1000.0 / std::max(append_ms, 1e-9)
                  << " context_tokens=" << sequence_tokens << '\n';
    }

    bool reference_ok = true;
    if (verify_reference) {
        auto& flash_state = std::get<Qwen38FlashNextTextState>(state);
        if (conversation_tokens.size() != sequence_tokens)
            throw std::runtime_error("chat trace length differs from the persistent model-state length");
        const std::vector<std::uint16_t> incremental_logits = logits;
        const std::uint64_t incremental_state_hash = hash_state(flash_state);
        auto reset_state = [&] {
            for (auto& layer : flash_state.layers) {
                if (layer.kind == LayerKind::Gdn) layer.gdn.reset();
                else layer.qsa.reset();
            }
            flash_state.ple_conv_state.zero_async(nullptr);
            cuda_check(cudaDeviceSynchronize(), "reset PLE state for fresh-session reference");
            flash_state.ple_token_history = {248044, 248044};
            flash_state.ple_history_initialized = false;
        };
        auto run_reference = [&] {
            std::size_t offset = 0;
            while (offset < conversation_tokens.size()) {
                const std::size_t count = std::min(
                    static_cast<std::size_t>(max_forward_tokens), conversation_tokens.size() - offset);
                const auto chunk = std::span<const std::int32_t>(conversation_tokens).subspan(offset, count);
                model.forward(chunk, 1, static_cast<int>(count), state, logits_device);
                offset += count;
            }
            cuda_check(cudaMemcpy(logits.data(),
                logits_device + ((conversation_tokens.size() - 1) % max_forward_tokens) * vocab_size,
                vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                "copy fresh-session reference logits");
        };
        auto run_replay = [&] {
            std::size_t offset = 0;
            for (const auto count : forward_chunks) {
                if (count == 0 || offset + count > conversation_tokens.size())
                    throw std::runtime_error("invalid recorded chat forward boundary");
                const auto chunk = std::span<const std::int32_t>(conversation_tokens).subspan(offset, count);
                model.forward(chunk, 1, static_cast<int>(count), state, logits_device);
                offset += count;
            }
            if (offset != conversation_tokens.size())
                throw std::runtime_error("recorded chat forward boundaries do not cover the token trace");
            cuda_check(cudaMemcpy(logits.data(),
                logits_device + ((forward_chunks.back() - 1) * vocab_size),
                vocab_size * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                "copy fresh-session replay logits");
        };

        reset_state();
        const auto reference_start = std::chrono::steady_clock::now();
        run_reference();
        const double reference_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - reference_start).count();
        const std::uint64_t reference_state_hash = hash_state(flash_state);
        float max_abs = 0.0f, rmse = 0.0f;
        const double cosine = cosine_similarity_bf16(
            std::span<const std::uint16_t>(logits), std::span<const std::uint16_t>(incremental_logits), max_abs, rmse);
        bool qsa_lengths_match = true;
        for (const auto& layer : flash_state.layers)
            if (layer.kind == LayerKind::FullAttention)
                qsa_lengths_match &= layer.qsa.current_seq_len == static_cast<int>(conversation_tokens.size());

        const std::vector<std::uint16_t> first_reference_logits = logits;
        reset_state();
        run_reference();
        const std::uint64_t repeat_state_hash = hash_state(flash_state);
        const bool full_reference_deterministic =
            logits == first_reference_logits && repeat_state_hash == reference_state_hash;

        reset_state();
        run_replay();
        const std::uint64_t replay_state_hash = hash_state(flash_state);
        const bool replay_logits_match = logits == incremental_logits;
        bool replay_lengths_match = true;
        for (const auto& layer : flash_state.layers)
            if (layer.kind == LayerKind::FullAttention)
                replay_lengths_match &= layer.qsa.current_seq_len == static_cast<int>(conversation_tokens.size());
        const std::vector<std::uint16_t> first_replay_logits = logits;
        reset_state();
        run_replay();
        const std::uint64_t replay_repeat_hash = hash_state(flash_state);
        const bool deterministic_replay =
            logits == first_replay_logits && replay_repeat_hash == replay_state_hash;
        reference_ok = qsa_lengths_match && replay_lengths_match && replay_logits_match &&
                       replay_state_hash == incremental_state_hash && full_reference_deterministic &&
                       deterministic_replay;
        std::cerr << "chat_reference_status=" << (reference_ok ? "PASS" : "HOLD")
                  << " sequence_tokens=" << conversation_tokens.size()
                  << " reference_chunks=" << (conversation_tokens.size() + max_forward_tokens - 1) / max_forward_tokens
                  << " replay_calls=" << forward_chunks.size()
                  << " reference_ms=" << reference_ms << " full_prefill_logits_cosine=" << cosine
                  << " logits_max_abs=" << max_abs << " logits_rmse=" << rmse
                  << " incremental_state_hash=" << incremental_state_hash
                  << " reference_state_hash=" << reference_state_hash
                  << " full_prefill_state_hash_equal=" << (incremental_state_hash == reference_state_hash)
                  << " reference_repeat_state_hash=" << repeat_state_hash
                  << " deterministic_full_reference=" << full_reference_deterministic
                  << " replay_state_hash=" << replay_state_hash
                  << " replay_state_match=" << (replay_state_hash == incremental_state_hash)
                  << " replay_logits_match=" << replay_logits_match
                  << " deterministic_replay=" << deterministic_replay
                  << " qsa_lengths_match=" << qsa_lengths_match
                  << " replay_lengths_match=" << replay_lengths_match << '\n';
        if (!reference_ok) context_error = true;
    }
    std::cerr << "chat_status=" << (context_error ? "HOLD" : "PASS") << " model_family="
              << (model.checkpoint_info().family == Qwen38ModelFamily::Qwen38_27B
                      ? "Qwen3.8-27B" : "Qwen3.8-Flash-Next")
              << " turns=" << completed_turns
              << " model_initializations=1 model_loads=1 model_load_ms=" << load_ms
              << " first_ttft_ms=" << first_ttft_ms
              << " prefill_tokens=" << total_prefill_tokens << " prefill_ms=" << total_prefill_ms
              << " prefill_tokens_per_second=" << (total_prefill_ms > 0 ? total_prefill_tokens * 1000.0 / total_prefill_ms : 0.0)
              << " decode_tokens=" << total_decode_tokens << " decode_ms=" << total_decode_ms
              << " decode_tokens_per_second=" << (total_decode_ms > 0 ? total_decode_tokens * 1000.0 / total_decode_ms : 0.0)
              << " context_tokens=" << sequence_tokens << " n_cpu_moe=" << n_cpu_moe << '\n';
    cuda_check(cudaFree(logits_device), "free chat logits");
    if (!token_trace.empty()) {
        std::ofstream trace(token_trace, std::ios::trunc);
        if (!trace) throw std::runtime_error("could not create chat token trace: " + token_trace.string());
        for (std::size_t i = 0; i < conversation_tokens.size(); ++i)
            trace << (i ? "," : "") << conversation_tokens[i];
        trace << '\n';
        if (!trace) throw std::runtime_error("failed while writing chat token trace");
        std::cerr << "chat_token_trace=" << token_trace << " tokens=" << conversation_tokens.size() << '\n';
    }
    return context_error ? 1 : 0;
}

} // namespace

int run_looped_qwen4_info(int argc, char** argv) {
    std::string adapter_path, json_path;
    int passes = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--adapter") adapter_path = next("--adapter");
        else if (arg == "--json") json_path = next("--json");
        else if (arg == "--passes") passes = std::stoi(next("--passes"));
        else if (arg == "--help") {
            std::cout << "Usage: homeengine looped-qwen4-info --adapter PATH.safetensors [--json PATH.json] [--passes N]\n";
            return 0;
        } else {
            throw std::runtime_error("unknown option: " + std::string(arg));
        }
    }
    if (adapter_path.empty()) throw std::runtime_error("--adapter is required");

    auto adapter = homeengine::looped::LoopedQwen4Adapter::load(adapter_path,
                                                                json_path.empty()
                                                                    ? std::filesystem::path{}
                                                                    : std::filesystem::path(json_path));
    const auto& lc = adapter.loop_config();
    std::cout << "LOOPED_QWEN4_INFO_STATUS: PASS\n"
              << "adapter: " << adapter_path << "\n"
              << "num_tensors: " << adapter.num_tensors() << "\n"
              << "num_parameters: " << adapter.parameter_count() << "\n"
              << "zero_lora_only: " << (adapter.zero_lora_only() ? 1 : 0) << "\n"
              << "num_hidden_layers: " << lc.num_hidden_layers << "\n"
              << "core_start: " << lc.core_start << "\n"
              << "core_end: " << lc.core_end << "\n"
              << "num_passes: " << lc.num_passes << "\n"
              << "max_passes: " << lc.max_passes << "\n"
              << "max_trained_passes: " << lc.max_trained_passes << "\n"
              << "hc_count: " << lc.hc_count << "\n"
              << "hidden_size: " << lc.hidden_size << "\n"
              << "entry_rank: " << lc.entry_rank << "\n"
              << "mixer_rank: " << lc.mixer_rank << "\n"
              << "mixer_layers:";
    for (int l : lc.mixer_layers) std::cout << " " << l;
    std::cout << "\nmixer_source: " << lc.mixer_source << "\n"
              << "s_hat_mode: " << lc.s_hat_mode << "\n"
              << "delta_rms_match: " << (lc.delta_rms_match ? 1 : 0) << "\n"
              << "per_pass_conditioning: " << (lc.per_pass_conditioning ? 1 : 0) << "\n"
              << "loop_cd_omega: " << lc.loop_cd_omega << "\n"
              << "loop_cd_ref: " << lc.loop_cd_ref << "\n"
              << "loop_cd_rms_match: " << (lc.loop_cd_rms_match ? 1 : 0) << "\n"
              << "loop_cd_rms_mode: " << lc.loop_cd_rms_mode << "\n";

    const int requested = passes > 0 ? passes : lc.num_passes;
    const auto sched = homeengine::looped::LoopedQwen4Schedule::plan(lc, requested);
    std::cout << "requested_passes: " << requested << "\n"
              << "effective_passes: " << sched.passes << "\n"
              << "clamped_to_trained: " << (sched.clamped ? 1 : 0) << "\n"
              << "entry_passes:";
    for (int p : sched.entry_passes) std::cout << " " << p;
    std::cout << "\napply_loop_cd: " << (sched.apply_loop_cd ? 1 : 0) << "\n";

    // Deterministic FP32 self-check on a fixed pattern so an external reference
    // (e.g. NumPy over the same adapter) can reproduce these numbers.
    const int rows = 2;
    const int total = lc.hc_count * lc.hidden_size;
    std::vector<float> anchor(static_cast<std::size_t>(rows) * total),
        s_prev(static_cast<std::size_t>(rows) * total), x(static_cast<std::size_t>(rows) * total),
        m_prev(static_cast<std::size_t>(rows) * total);
    for (std::size_t i = 0; i < anchor.size(); ++i) {
        anchor[i] = 0.01f * static_cast<float>((i * 2654435761u) % 1000u) - 5.0f;
        s_prev[i] = 0.02f * static_cast<float>((i * 40503u) % 997u) - 4.0f;
        x[i] = anchor[i] * 0.5f + 0.25f;
        m_prev[i] = s_prev[i] * 0.75f - 0.125f;
    }
    auto print_stats = [](const char* name, const std::vector<float>& v) {
        double sum = 0.0, sumsq = 0.0;
        for (float f : v) {
            sum += f;
            sumsq += static_cast<double>(f) * f;
        }
        std::cout << name << " sum=" << std::fixed << std::setprecision(9) << sum
                  << " sumsq=" << sumsq << " first=" << v[0] << " last=" << v.back() << "\n";
    };
    for (int p = 1; p < sched.passes; ++p) {
        std::vector<float> out(static_cast<std::size_t>(rows) * total);
        adapter.workspace_entry_f32(anchor.data(), s_prev.data(), rows, p, sched.passes, out.data());
        print_stats(("workspace_entry p=" + std::to_string(p)).c_str(), out);
        for (int slot = 0; slot < static_cast<int>(lc.mixer_layers.size()); ++slot) {
            std::vector<float> mout(static_cast<std::size_t>(rows) * total);
            adapter.cross_pass_mixer_f32(slot, x.data(), m_prev.data(), rows, p, sched.passes,
                                         mout.data());
            print_stats(("mixer slot=" + std::to_string(slot) + " p=" + std::to_string(p)).c_str(), mout);
        }
    }
    if (sched.passes > 1) {
        std::vector<float> cd(static_cast<std::size_t>(rows) * total);
        adapter.loop_cd_hidden_f32(anchor.data(), s_prev.data(), rows, lc.loop_cd_omega, cd.data());
        print_stats("loop_cd omega=adapter", cd);
        adapter.loop_cd_hidden_f32(anchor.data(), s_prev.data(), rows, 0.15, cd.data());
        print_stats("loop_cd omega=0.15", cd);
    }
    return 0;
}


int run_serve(int argc, char** argv) {
    homeengine::server::OpenaiServerConfig cfg;
    cfg.port = 8645;  // default HomeEngine endpoint port (8645 = HOME); --port overrides
    std::string backend = "mock";
    std::string model_id;
    std::filesystem::path checkpoint, adapter, adapter_json, tokenizer, lora;
    homeengine::server::Qwen4LoopedBackendConfig q4;
    homeengine::server::MockBackendConfig mock;
    int workers = 8;
    bool no_thinking = false;
    std::string reasoning_effort;
    // Post-training actor mode is opt-in and off by default, so `serve` keeps its
    // current behaviour, request shapes and response bodies unless it is asked for.
    bool training_actor = homeengine::training::capture_enabled_by_env();
    int capture_top_logprobs = 8;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " expects a value");
            return argv[++i];
        };
        if (arg == "--help") { print_usage(std::cout); return 0; }
        else if (arg == "--backend") backend = next();
        else if (arg == "--port") cfg.port = parse_int(next(), "--port");
        else if (arg == "--model-id") { model_id = next(); }
        else if (arg == "--workers") workers = parse_int(next(), "--workers");
        else if (arg == "--metrics-log") cfg.metrics_log_path = next();
        else if (arg == "--default-max-tokens") cfg.default_max_tokens = parse_int(next(), "--default-max-tokens");
        else if (arg == "--max-sessions") q4.max_sessions = parse_int(next(), "--max-sessions");
        else if (arg == "--no-thinking") no_thinking = true;
        else if (arg == "--reasoning-effort") reasoning_effort = next();
        else if (arg == "--training-actor") training_actor = true;
        else if (arg == "--no-training-actor") training_actor = false;
        else if (arg == "--capture-top-logprobs") capture_top_logprobs = parse_int(next(), "--capture-top-logprobs");
        else if (arg == "--checkpoint") checkpoint = next();
        else if (arg == "--adapter") adapter = next();
        else if (arg == "--lora") lora = next();
        else if (arg == "--lora-swap") q4.lora_hot_swap = true;
        else if (arg == "--lora-resident") q4.lora_resident = parse_int(next(), "--lora-resident");
        else if (arg == "--adapter-json") adapter_json = next();
        else if (arg == "--tokenizer") tokenizer = next();
        else if (arg == "--loop-passes") q4.loop_passes = parse_int(next(), "--loop-passes");
        else if (arg == "--loop-cd-omega") q4.loop_cd_omega = std::stod(next());
        else if (arg == "--ple") q4.enable_ple = true;
        else if (arg == "--no-ple") q4.enable_ple = false;
        else if (arg == "--max-context") q4.max_context = parse_int(next(), "--max-context");
        else if (arg == "--prefill-chunk") q4.prefill_chunk = parse_int(next(), "--prefill-chunk");
        else if (arg == "--split-layer") q4.split_layer = parse_int(next(), "--split-layer");
        else if (arg == "--gpu-memory-limit-mib") q4.gpu_memory_limit_mib = static_cast<std::size_t>(parse_int(next(), "--gpu-memory-limit-mib"));
        else if (arg == "--multi-sequence") q4.multi_sequence = true;
        else if (arg == "--no-multi-sequence") q4.multi_sequence = false;
        else if (arg == "--multi-sequence-batch") q4.multi_sequence_batch = parse_int(next(), "--multi-sequence-batch");
        else throw std::invalid_argument("unknown serve option: " + arg);
    }
    cfg.worker_threads = workers;
    cfg.enable_thinking_default = !no_thinking;
    cfg.reasoning_effort_default = reasoning_effort;
    cfg.training_actor = training_actor;
    if (capture_top_logprobs < 0 || capture_top_logprobs > homeengine::training::CaptureOptions::kMaxTopLogprobs)
        throw std::invalid_argument("--capture-top-logprobs must be within 0.." +
                                    std::to_string(homeengine::training::CaptureOptions::kMaxTopLogprobs));
    cfg.capture_top_logprobs = capture_top_logprobs;

    if (backend == "mock") {
        mock.model_id = model_id.empty() ? "homeengine-mock" : model_id;
        if (!tokenizer.empty()) mock.tokenizer_dir = tokenizer;
        cfg.backend = homeengine::server::create_mock_backend(mock);
    } else if (backend == "qwen4") {
        if (checkpoint.empty() || tokenizer.empty())
            throw std::invalid_argument("serve --backend qwen4 requires --checkpoint and --tokenizer");
        if (adapter.empty() && !adapter_json.empty())
            throw std::invalid_argument("serve --backend qwen4 --adapter-json requires --adapter");
        q4.checkpoint_dir = checkpoint;
        q4.lora_dir = lora;
        // A startup adapter is itself a swappable policy: the same descriptor path serves it,
        // so a server asked for an adapter can replace it without a restart.
        if (!lora.empty()) q4.lora_hot_swap = true;
        if (q4.lora_resident < 1 || q4.lora_resident > 2)
            throw std::invalid_argument("--lora-resident must be 1 or 2");
        q4.adapter_path = adapter;
        q4.adapter_json = adapter_json;
        q4.tokenizer_dir = tokenizer;
        // The device sampler reserves this many candidates per decode step; a request
        // asking for more falls back to the host sampler.
        q4.capture_top_k = std::max(1, cfg.capture_top_logprobs);
        if (q4.multi_sequence && q4.multi_sequence_batch < 1)
            throw std::invalid_argument("--multi-sequence-batch must be at least 1");
        q4.model_id = model_id.empty()
            ? (adapter.empty() ? "Qwen4-35B-A3B" : "Qwen4-35B-A3B-looped")
            : model_id;
        cfg.backend = homeengine::server::create_qwen4_looped_backend(q4);
    } else {
        throw std::invalid_argument("unknown --backend: " + backend + " (expected mock|qwen4)");
    }

    std::string backend_name = cfg.backend->backend_name();
    std::string served_model = cfg.backend->model_id();
    homeengine::server::OpenaiServer server(std::move(cfg));
    std::atomic<bool> stop_flag{false};
    auto on_signal = [](int) { /* handled via stop_flag below */ };
    (void)on_signal;
    std::thread runner([&] { server.run(); });
    // wait for bind
    int port = 0;
    for (int i = 0; i < 200; ++i) {
        port = server.port();
        if (port > 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (port <= 0) throw std::runtime_error("serve: server failed to bind");
    std::cout << "homeengine serve: backend=" << backend_name
              << " model=" << served_model
              << " listening on 0.0.0.0:" << port
              << " (OpenAI-compatible: GET /v1/models, GET /healthz, POST /v1/chat/completions)"
              << std::endl;
    if (training_actor)
        std::cout << "homeengine serve: training-actor mode enabled (logprobs capture, top_logprobs="
                  << capture_top_logprobs << ")" << std::endl;
    // block until SIGINT/SIGTERM
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    int sig = 0;
    while (sigwait(&set, &sig) != 0) {}
    std::cout << "homeengine serve: shutting down (signal " << sig << ")" << std::endl;
    server.stop();
    runner.join();
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "probe") {
        return run_probe();
    }
    if (argc == 2 && std::string_view(argv[1]) == "bench-p2p") {
        return run_p2p_benchmark();
    }
    if (argc == 2 && std::string_view(argv[1]) == "bench-memory") {
        return run_memory_benchmark();
    }
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "qwen38-exl3") return run_qwen38_exl3(argc, argv);
        if (argc >= 2 && std::string_view(argv[1]) == "generate") return run_generate(argc, argv);
        if (argc >= 2 && std::string_view(argv[1]) == "chat") return run_chat(argc, argv);
        if (argc >= 2 && std::string_view(argv[1]) == "looped-qwen4-info") return run_looped_qwen4_info(argc, argv);
        if (argc >= 2 && std::string_view(argv[1]) == "serve") return run_serve(argc, argv);
        print_usage(std::cerr);
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "homeengine: " << e.what() << '\n';
        return 2;
    }
}
