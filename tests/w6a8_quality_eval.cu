#include "homeengine/qwen35_text_model.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace homeengine;

void cuda_ok(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

__global__ void cross_entropy_rows_bf16_kernel(const __nv_bfloat16* logits,
                                               const std::int32_t* targets,
                                               int rows,
                                               int vocab_size,
                                               double* out_nll,
                                               int* out_nonfinite) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* row_ptr = logits + static_cast<std::size_t>(row) * vocab_size;

    __shared__ double smem[256];
    float local_max = -INFINITY;
    int local_nonfinite = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float v = __bfloat162float(row_ptr[i]);
        if (!isfinite(v)) {
            local_nonfinite = 1;
        } else if (v > local_max) {
            local_max = v;
        }
    }
    smem[tid] = static_cast<double>(local_max);
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    const double row_max = smem[0];
    __syncthreads();

    // Reduce nonfinite flag via smem
    smem[tid] = static_cast<double>(local_nonfinite);
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0 && smem[0] > 0.0) {
        atomicAdd(out_nonfinite, static_cast<int>(smem[0]));
    }
    __syncthreads();

    const int target = targets[row];
    if (target < 0 || target >= vocab_size) {
        if (tid == 0) out_nll[row] = 0.0;
        return;
    }

    double local_sum = 0.0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const double v = static_cast<double>(__bfloat162float(row_ptr[i]));
        local_sum += exp(v - row_max);
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double target_logit = static_cast<double>(__bfloat162float(row_ptr[target]));
        out_nll[row] = log(smem[0]) + row_max - target_logit;
    }
}

struct Args {
    std::string backend;
    std::string mode;
    std::filesystem::path checkpoint;
    std::filesystem::path manifest;
    std::filesystem::path ppl_manifest;
    std::filesystem::path gen_manifest;
    std::filesystem::path out_dir;
    int max_forward_tokens = 2048;
    int max_seq_len = 32768;
    bool bf16_prefill_attention = false;
    bool gdn_rec_prefill = false;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto val = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("missing value for " + key);
            return argv[i];
        };
        if (key == "--backend") args.backend = val();
        else if (key == "--mode") args.mode = val();
        else if (key == "--checkpoint") args.checkpoint = val();
        else if (key == "--manifest") args.manifest = val();
        else if (key == "--ppl-manifest") args.ppl_manifest = val();
        else if (key == "--gen-manifest") args.gen_manifest = val();
        else if (key == "--out-dir") args.out_dir = val();
        else if (key == "--max-forward-tokens") args.max_forward_tokens = std::stoi(val());
        else if (key == "--max-seq-len") args.max_seq_len = std::stoi(val());
        else if (key == "--bf16-prefill-attention") args.bf16_prefill_attention = true;
        else if (key == "--gdn-rec-prefill") args.gdn_rec_prefill = true;
        else throw std::invalid_argument("unknown arg: " + key);
    }
    const bool has_manifest = (args.mode == "both")
        ? (!args.ppl_manifest.empty() || !args.gen_manifest.empty())
        : (!args.manifest.empty() || !args.ppl_manifest.empty() || !args.gen_manifest.empty());
    if ((args.backend != "exl3" && args.backend != "native") ||
        (args.mode != "ppl" && args.mode != "gen" && args.mode != "both") ||
        args.checkpoint.empty() || !has_manifest || args.out_dir.empty()) {
        throw std::invalid_argument(
            "usage: w6a8_quality_eval --backend exl3|native --mode ppl|gen|both "
            "--checkpoint PATH (--manifest PATH | --ppl-manifest PATH --gen-manifest PATH) --out-dir PATH "
            "[--max-forward-tokens N] [--max-seq-len N] [--bf16-prefill-attention] [--gdn-rec-prefill]");
    }
    return args;
}

std::vector<std::int32_t> read_i32_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open token file: " + path.string());
    const auto sz = static_cast<std::size_t>(in.tellg());
    if (sz == 0 || (sz % sizeof(std::int32_t)) != 0) {
        throw std::runtime_error("invalid i32 file size: " + path.string());
    }
    in.seekg(0);
    std::vector<std::int32_t> data(sz / sizeof(std::int32_t));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz));
    return data;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    if (s.empty() || s == "-") return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

struct DispatchTotals {
    std::uint64_t exl3_temp_i8 = 0;
    std::uint64_t exl3_opt3a = 0;
    std::uint64_t exl3_fp16_fallback = 0;
    std::uint64_t native_w6a8 = 0;
    std::uint64_t native_bf16 = 0;
    std::uint64_t native_a8_calls = 0;
    std::uint64_t native_a8_reused = 0;
};

void verify_chunk_dispatch(const runtime::Qwen35StageTimingsMs& t,
                           const std::string& backend,
                           bool sage_int8_enabled,
                           int past_seq_len,
                           int chunk_t,
                           bool last_token_only,
                           DispatchTotals& totals) {
    constexpr int kGatherCap = 32;
    const std::uint64_t expected_lm_slices =
        last_token_only ? 1ULL : static_cast<std::uint64_t>((chunk_t + kGatherCap - 1) / kGatherCap);

    if (t.exl3_fp16_fallback_calls != 0) {
        throw std::runtime_error("Forbidden EXL3 FP16 fallback detected: calls=" +
                                 std::to_string(t.exl3_fp16_fallback_calls));
    }
    if (backend == "exl3") {
        const bool expect_temp_i8 =
            sage_int8_enabled && (chunk_t >= 1024) && (past_seq_len + chunk_t <= 32768);
        const std::uint64_t expected_temp = expect_temp_i8 ? 400ULL : 0ULL;
        const std::uint64_t expected_opt3a = (expect_temp_i8 ? 0ULL : 400ULL) + expected_lm_slices;
        if (t.exl3_temp_i8_calls != expected_temp || t.exl3_w6a8_opt3a_calls != expected_opt3a) {
            throw std::runtime_error(
                "EXL3 dispatch mismatch (past=" + std::to_string(past_seq_len) +
                ", chunk_t=" + std::to_string(chunk_t) + "): temp_i8=" +
                std::to_string(t.exl3_temp_i8_calls) + " (exp " + std::to_string(expected_temp) +
                "), opt3a=" + std::to_string(t.exl3_w6a8_opt3a_calls) + " (exp " +
                std::to_string(expected_opt3a) + ")");
        }
        if (t.native_w6a8_calls != 0 || t.native_bf16_calls != 0) {
            throw std::runtime_error("Unexpected native calls during EXL3 run");
        }
    } else {
        const std::uint64_t exp_a8_calls = (chunk_t > 1) ? 256ULL : 496ULL;
        const std::uint64_t exp_a8_reused = (chunk_t > 1) ? 240ULL : 0ULL;
        if (t.exl3_temp_i8_calls != 0 || t.exl3_w6a8_opt3a_calls != 0 ||
            t.native_w6a8_calls != 496ULL || t.native_bf16_calls != expected_lm_slices ||
            t.native_a8_quant_calls != exp_a8_calls || t.native_a8_quant_reused != exp_a8_reused) {
            throw std::runtime_error(
                "Native dispatch mismatch (past=" + std::to_string(past_seq_len) +
                ", chunk_t=" + std::to_string(chunk_t) + "): native_w6a8=" +
                std::to_string(t.native_w6a8_calls) + ", native_bf16=" +
                std::to_string(t.native_bf16_calls) + " (exp " + std::to_string(expected_lm_slices) +
                "), a8_calls=" + std::to_string(t.native_a8_quant_calls) + ", a8_reused=" +
                std::to_string(t.native_a8_quant_reused));
        }
    }
    totals.exl3_temp_i8 += t.exl3_temp_i8_calls;
    totals.exl3_opt3a += t.exl3_w6a8_opt3a_calls;
    totals.exl3_fp16_fallback += t.exl3_fp16_fallback_calls;
    totals.native_w6a8 += t.native_w6a8_calls;
    totals.native_bf16 += t.native_bf16_calls;
    totals.native_a8_calls += t.native_a8_quant_calls;
    totals.native_a8_reused += t.native_a8_quant_reused;
}

struct PplCase {
    std::string doc_id;
    std::filesystem::path token_file;
    int length = 0;
    std::vector<int> sample_positions;
    std::filesystem::path logits_out;
};

std::vector<PplCase> load_ppl_manifest(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open ppl manifest: " + path.string());
    std::vector<PplCase> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string doc_id, tok_path, len_s, pos_s, out_s;
        std::getline(ss, doc_id, '\t');
        std::getline(ss, tok_path, '\t');
        std::getline(ss, len_s, '\t');
        std::getline(ss, pos_s, '\t');
        std::getline(ss, out_s, '\t');
        PplCase c;
        c.doc_id = doc_id;
        c.token_file = tok_path;
        c.length = std::stoi(len_s);
        c.sample_positions = parse_csv_ints(pos_s);
        c.logits_out = out_s;
        cases.push_back(std::move(c));
    }
    return cases;
}

struct GenCase {
    std::string case_id;
    std::filesystem::path token_file;
    int max_new_tokens = 32;
    bool stop_on_eos = true;
    std::filesystem::path logits_out;
};

std::vector<GenCase> load_gen_manifest(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open gen manifest: " + path.string());
    std::vector<GenCase> cases;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        std::string id, tok_path, max_tok_s, eos_s, out_s;
        std::getline(ss, id, '\t');
        std::getline(ss, tok_path, '\t');
        std::getline(ss, max_tok_s, '\t');
        std::getline(ss, eos_s, '\t');
        std::getline(ss, out_s, '\t');
        GenCase c;
        c.case_id = id;
        c.token_file = tok_path;
        c.max_new_tokens = std::stoi(max_tok_s);
        c.stop_on_eos = (std::stoi(eos_s) != 0);
        if (!out_s.empty() && out_s != "-") c.logits_out = out_s;
        cases.push_back(std::move(c));
    }
    return cases;
}

void run_ppl_mode(runtime::Qwen35DenseTextModel& model, const Args& args, const std::filesystem::path& manifest) {
    const auto cases = load_ppl_manifest(manifest);
    const int V = model.config().model.vocab_size;
    const int max_chunk = model.config().max_forward_tokens;

    cuda_ok(cudaSetDevice(0), "set dev 0");
    __nv_bfloat16* d_logits = nullptr;
    std::int32_t* d_targets = nullptr;
    double* d_nll = nullptr;
    int* d_nonfinite = nullptr;
    cuda_ok(cudaMalloc(&d_logits, static_cast<std::size_t>(max_chunk) * V * sizeof(__nv_bfloat16)), "alloc d_logits");
    cuda_ok(cudaMalloc(&d_targets, static_cast<std::size_t>(max_chunk) * sizeof(std::int32_t)), "alloc d_targets");
    cuda_ok(cudaMalloc(&d_nll, static_cast<std::size_t>(max_chunk) * sizeof(double)), "alloc d_nll");
    cuda_ok(cudaMalloc(&d_nonfinite, sizeof(int)), "alloc d_nonfinite");

    std::ofstream jsonl(args.out_dir / ("ppl_" + args.backend + ".jsonl"));
    if (!jsonl) throw std::runtime_error("cannot open ppl jsonl output");

    for (const auto& c : cases) {
        const auto ids = read_i32_file(c.token_file);
        if (static_cast<int>(ids.size()) != c.length) {
            throw std::runtime_error("length mismatch for " + c.doc_id);
        }
        if (c.length > model.config().max_seq_len) {
            throw std::runtime_error("doc length exceeds max_seq_len for " + c.doc_id);
        }

        auto state = model.create_state(1, c.length);
        DispatchTotals totals;
        double nll_sum = 0.0;
        int n_tokens = 0;
        int nonfinite_total = 0;

        std::vector<float> sampled_f32;
        sampled_f32.reserve(c.sample_positions.size() * static_cast<std::size_t>(V));
        std::vector<__nv_bfloat16> row_bf16(static_cast<std::size_t>(V));
        std::size_t sample_cursor = 0;

        const auto t0 = std::chrono::steady_clock::now();
        for (int begin = 0; begin < c.length;) {
            const int len = std::min(max_chunk, c.length - begin);
            const int past = state.sequence_length;
            model.forward_batched(
                std::span<const std::int32_t>(ids.data() + begin, static_cast<std::size_t>(len)),
                1, len, state, d_logits, /*last_token_logits_only=*/false, nullptr);
            verify_chunk_dispatch(model.last_stage_timings(), args.backend,
                                  model.using_sage_int8_sm86_prefill(), past, len, false, totals);

            std::vector<std::int32_t> targets(static_cast<std::size_t>(len), -1);
            for (int r = 0; r < len; ++r) {
                const int global_pos = begin + r;
                if (global_pos + 1 < c.length) {
                    targets[static_cast<std::size_t>(r)] = ids[static_cast<std::size_t>(global_pos + 1)];
                }
            }
            cuda_ok(cudaSetDevice(0), "set dev 0");
            cuda_ok(cudaMemcpy(d_targets, targets.data(), static_cast<std::size_t>(len) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice), "copy targets");
            cuda_ok(cudaMemset(d_nonfinite, 0, sizeof(int)), "zero nonfinite");
            cross_entropy_rows_bf16_kernel<<<len, 256>>>(d_logits, d_targets, len, V, d_nll, d_nonfinite);
            cuda_ok(cudaGetLastError(), "launch cross_entropy_rows_bf16_kernel");
            cuda_ok(cudaDeviceSynchronize(), "sync cross_entropy");

            int chunk_nonfinite = 0;
            cuda_ok(cudaMemcpy(&chunk_nonfinite, d_nonfinite, sizeof(int), cudaMemcpyDeviceToHost), "copy nonfinite");
            nonfinite_total += chunk_nonfinite;

            std::vector<double> host_nll(static_cast<std::size_t>(len));
            cuda_ok(cudaMemcpy(host_nll.data(), d_nll, static_cast<std::size_t>(len) * sizeof(double),
                               cudaMemcpyDeviceToHost), "copy nll");
            for (int r = 0; r < len; ++r) {
                if (targets[static_cast<std::size_t>(r)] >= 0) {
                    nll_sum += host_nll[static_cast<std::size_t>(r)];
                    ++n_tokens;
                }
            }

            while (sample_cursor < c.sample_positions.size() &&
                   c.sample_positions[sample_cursor] < begin + len) {
                const int pos = c.sample_positions[sample_cursor];
                if (pos < begin) {
                    throw std::runtime_error("sample_positions must be sorted and unique");
                }
                const int local_row = pos - begin;
                cuda_ok(cudaMemcpy(row_bf16.data(),
                                   d_logits + static_cast<std::size_t>(local_row) * V,
                                   static_cast<std::size_t>(V) * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost),
                        "copy sampled logit row");
                for (int j = 0; j < V; ++j) {
                    sampled_f32.push_back(__bfloat162float(row_bf16[static_cast<std::size_t>(j)]));
                }
                ++sample_cursor;
            }
            begin += len;
        }
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        if (!c.logits_out.empty()) {
            std::filesystem::create_directories(c.logits_out.parent_path());
            std::ofstream out_bin(c.logits_out, std::ios::binary);
            if (!out_bin) throw std::runtime_error("cannot write logits out: " + c.logits_out.string());
            out_bin.write(reinterpret_cast<const char*>(sampled_f32.data()),
                          static_cast<std::streamsize>(sampled_f32.size() * sizeof(float)));
        }

        const double mean_ce = nll_sum / static_cast<double>(n_tokens);
        const double ppl = std::exp(mean_ce);
        jsonl << std::setprecision(10)
              << "{\"doc_id\":\"" << c.doc_id << "\""
              << ",\"backend\":\"" << args.backend << "\""
              << ",\"length\":" << c.length
              << ",\"n_tokens\":" << n_tokens
              << ",\"nll_sum\":" << nll_sum
              << ",\"cross_entropy\":" << mean_ce
              << ",\"perplexity\":" << ppl
              << ",\"num_sampled\":" << c.sample_positions.size()
              << ",\"nonfinite\":" << nonfinite_total
              << ",\"elapsed_ms\":" << elapsed_ms
              << ",\"dispatch\":{\"exl3_temp_i8\":" << totals.exl3_temp_i8
              << ",\"exl3_opt3a\":" << totals.exl3_opt3a
              << ",\"exl3_fp16_fallback\":" << totals.exl3_fp16_fallback
              << ",\"native_w6a8\":" << totals.native_w6a8
              << ",\"native_bf16\":" << totals.native_bf16
              << ",\"native_a8_calls\":" << totals.native_a8_calls
              << ",\"native_a8_reused\":" << totals.native_a8_reused << "}}\n"
              << std::flush;
        std::cout << "[PPL " << args.backend << "] " << c.doc_id
                  << " len=" << c.length << " ce=" << std::setprecision(6) << mean_ce
                  << " ppl=" << ppl << " nonfinite=" << nonfinite_total
                  << " temp_i8=" << totals.exl3_temp_i8 << " opt3a=" << totals.exl3_opt3a
                  << " native_w6a8=" << totals.native_w6a8 << " a8_reused=" << totals.native_a8_reused
                  << " (" << std::setprecision(1) << std::fixed << elapsed_ms << " ms)\n"
                  << std::flush;
    }

    cudaFree(d_logits);
    cudaFree(d_targets);
    cudaFree(d_nll);
    cudaFree(d_nonfinite);
}

void run_gen_mode(runtime::Qwen35DenseTextModel& model, const Args& args, const std::filesystem::path& manifest) {
    const auto cases = load_gen_manifest(manifest);
    const int V = model.config().model.vocab_size;
    const int max_chunk = model.config().max_forward_tokens;

    cuda_ok(cudaSetDevice(0), "set dev 0");
    __nv_bfloat16* d_logits = nullptr;
    cuda_ok(cudaMalloc(&d_logits, static_cast<std::size_t>(V) * sizeof(__nv_bfloat16)), "alloc d_logits_1");
    std::vector<__nv_bfloat16> host_bf16(static_cast<std::size_t>(V));
    std::vector<float> host_f32(static_cast<std::size_t>(V));

    auto top5_from_logits = [&](std::vector<int>& top_ids, std::vector<float>& top_vals, int& nonfinite) {
        top_ids.assign(5, -1);
        top_vals.assign(5, -std::numeric_limits<float>::infinity());
        nonfinite = 0;
        for (int i = 0; i < V; ++i) {
            const float f = __bfloat162float(host_bf16[static_cast<std::size_t>(i)]);
            host_f32[static_cast<std::size_t>(i)] = f;
            if (!std::isfinite(f)) {
                ++nonfinite;
                continue;
            }
            if (f > top_vals[4]) {
                int pos = 4;
                while (pos > 0 && f > top_vals[static_cast<std::size_t>(pos - 1)]) {
                    top_vals[static_cast<std::size_t>(pos)] = top_vals[static_cast<std::size_t>(pos - 1)];
                    top_ids[static_cast<std::size_t>(pos)] = top_ids[static_cast<std::size_t>(pos - 1)];
                    --pos;
                }
                top_vals[static_cast<std::size_t>(pos)] = f;
                top_ids[static_cast<std::size_t>(pos)] = i;
            }
        }
    };

    std::ofstream jsonl(args.out_dir / ("gen_" + args.backend + ".jsonl"));
    if (!jsonl) throw std::runtime_error("cannot open gen jsonl output");

    for (const auto& c : cases) {
        const auto prompt = read_i32_file(c.token_file);
        const int prompt_len = static_cast<int>(prompt.size());
        if (prompt_len + c.max_new_tokens > model.config().max_seq_len) {
            throw std::runtime_error("gen case exceeds max_seq_len: " + c.case_id);
        }

        auto state = model.create_state(1, prompt_len + c.max_new_tokens);
        DispatchTotals totals;

        const auto t0 = std::chrono::steady_clock::now();
        for (int begin = 0; begin < prompt_len;) {
            const int len = std::min(max_chunk, prompt_len - begin);
            const int past = state.sequence_length;
            model.forward_batched(
                std::span<const std::int32_t>(prompt.data() + begin, static_cast<std::size_t>(len)),
                1, len, state, d_logits, /*last_token_logits_only=*/true, nullptr);
            verify_chunk_dispatch(model.last_stage_timings(), args.backend,
                                  model.using_sage_int8_sm86_prefill(), past, len, true, totals);
            begin += len;
        }
        cuda_ok(cudaSetDevice(0), "set dev 0");
        cuda_ok(cudaDeviceSynchronize(), "sync prefill");
        const double prefill_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        cuda_ok(cudaMemcpy(host_bf16.data(), d_logits, static_cast<std::size_t>(V) * sizeof(__nv_bfloat16),
                           cudaMemcpyDeviceToHost), "copy prefill logits");

        std::vector<int> prefill_top5_ids;
        std::vector<float> prefill_top5_vals;
        int nonfinite_total = 0;
        int nf = 0;
        top5_from_logits(prefill_top5_ids, prefill_top5_vals, nf);
        nonfinite_total += nf;

        if (!c.logits_out.empty()) {
            std::filesystem::create_directories(c.logits_out.parent_path());
            std::ofstream out_bin(c.logits_out, std::ios::binary);
            if (!out_bin) throw std::runtime_error("cannot write gen logits: " + c.logits_out.string());
            out_bin.write(reinterpret_cast<const char*>(host_f32.data()),
                          static_cast<std::streamsize>(host_f32.size() * sizeof(float)));
        }

        std::vector<int> generated_ids;
        bool eos_reached = false;
        int next_id = prefill_top5_ids[0];
        for (int step = 0; step < c.max_new_tokens; ++step) {
            generated_ids.push_back(next_id);
            if (c.stop_on_eos && (next_id == 248044 || next_id == 248046)) {
                eos_reached = true;
                break;
            }
            if (step + 1 == c.max_new_tokens) break;
            const std::int32_t tok = static_cast<std::int32_t>(next_id);
            const int past = state.sequence_length;
            model.forward_batched(std::span<const std::int32_t>(&tok, 1),
                                  1, 1, state, d_logits, true, nullptr);
            verify_chunk_dispatch(model.last_stage_timings(), args.backend,
                                  model.using_sage_int8_sm86_prefill(), past, 1, true, totals);
            cuda_ok(cudaSetDevice(0), "set dev 0");
            cuda_ok(cudaMemcpy(host_bf16.data(), d_logits, static_cast<std::size_t>(V) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost), "copy decode logits");
            std::vector<int> step_ids;
            std::vector<float> step_vals;
            top5_from_logits(step_ids, step_vals, nf);
            nonfinite_total += nf;
            next_id = step_ids[0];
        }

        jsonl << "{\"case_id\":\"" << c.case_id << "\""
              << ",\"backend\":\"" << args.backend << "\""
              << ",\"prompt_len\":" << prompt_len
              << ",\"eos_reached\":" << (eos_reached ? "true" : "false")
              << ",\"nonfinite\":" << nonfinite_total
              << ",\"prefill_ms\":" << std::setprecision(2) << std::fixed << prefill_ms
              << ",\"prefill_top5_ids\":[";
        for (std::size_t i = 0; i < prefill_top5_ids.size(); ++i)
            jsonl << (i ? "," : "") << prefill_top5_ids[i];
        jsonl << "],\"prefill_top5_logits\":[";
        for (std::size_t i = 0; i < prefill_top5_vals.size(); ++i)
            jsonl << (i ? "," : "") << std::setprecision(6) << prefill_top5_vals[i];
        jsonl << "],\"generated_ids\":[";
        for (std::size_t i = 0; i < generated_ids.size(); ++i)
            jsonl << (i ? "," : "") << generated_ids[i];
        jsonl << "],\"dispatch\":{\"exl3_temp_i8\":" << totals.exl3_temp_i8
              << ",\"exl3_opt3a\":" << totals.exl3_opt3a
              << ",\"exl3_fp16_fallback\":" << totals.exl3_fp16_fallback
              << ",\"native_w6a8\":" << totals.native_w6a8
              << ",\"native_bf16\":" << totals.native_bf16
              << ",\"native_a8_calls\":" << totals.native_a8_calls
              << ",\"native_a8_reused\":" << totals.native_a8_reused << "}}\n"
              << std::flush;
        std::cout << "[GEN " << args.backend << "] " << c.case_id
                  << " len=" << prompt_len << " gen=" << generated_ids.size()
                  << " top1=" << prefill_top5_ids[0] << " eos=" << eos_reached
                  << " nf=" << nonfinite_total << "\n" << std::flush;
    }

    cudaFree(d_logits);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        std::filesystem::create_directories(args.out_dir);

        const bool is_native = (args.backend == "native");
        const auto info = is_native
            ? runtime::inspect_qwen38_homequant_checkpoint(args.checkpoint)
            : runtime::inspect_qwen38_checkpoint(args.checkpoint);
        if (info.family != runtime::Qwen38ModelFamily::Qwen38_27B) {
            throw std::runtime_error("Expected Qwen3.8-27B checkpoint");
        }

        runtime::Qwen35DenseTextModelConfig cfg;
        cfg.model.checkpoint_dir = args.checkpoint;
        cfg.model.hidden_size = info.hidden_size;
        cfg.model.intermediate_size = info.intermediate_size;
        cfg.model.vocab_size = info.vocab_size;
        cfg.model.num_hidden_layers = info.num_hidden_layers;
        cfg.model.num_attention_heads = info.num_attention_heads;
        cfg.model.num_key_value_heads = info.num_key_value_heads;
        cfg.model.head_dim = info.head_dim;
        cfg.model.linear_num_key_heads = info.linear_num_key_heads;
        cfg.model.linear_key_head_dim = info.linear_key_head_dim;
        cfg.model.linear_num_value_heads = info.linear_num_value_heads;
        cfg.model.linear_value_head_dim = info.linear_value_head_dim;
        cfg.model.linear_conv_kernel_dim = info.linear_conv_kernel_dim;
        cfg.model.rms_norm_eps = info.rms_norm_eps;
        cfg.max_seq_len = args.max_seq_len;
        cfg.max_forward_tokens = args.max_forward_tokens;
        cfg.max_batch_size = 1;
        cfg.device_id = 0;
        cfg.enable_tp2 = true;
        cfg.tp_devices = {0, 1};
        cfg.enable_homequant_native_w6a8 = is_native;
        cfg.enable_w6a8_otf = !is_native;
        cfg.enable_w6a8_temp_i8_prefill = !is_native;
        cfg.force_w6a8_opt3a_prefill = false;
        cfg.kv_cache_backend = runtime::KvCacheBackend::ContiguousBf16;
        cfg.rope_profile = runtime::RopeProfile::Native;
        cfg.enable_prefill_cuda_graph = false;
        cfg.enable_sage_sm86_prefill = true;
        cfg.prefill_attention_backend = args.bf16_prefill_attention
            ? runtime::PrefillAttentionBackend::FlashAttn2Bf16
            : runtime::PrefillAttentionBackend::SageInt8;
        cfg.sage_int8_pv_mode = 1;
        cfg.sage_int8_k_smooth_mode = 0;
        cfg.gdn_prefill_backend = args.gdn_rec_prefill
            ? runtime::GdnPrefillBackend::RecurrenceFp32
            : runtime::GdnPrefillBackend::WyV4;
        cfg.enable_gdn_wy_prefill = !args.gdn_rec_prefill;
        cfg.enable_splitkv_decode = true;
        cfg.enable_stage_profiling = false;

        runtime::Qwen35DenseTextModel model(std::move(cfg));
        const auto load_t0 = std::chrono::steady_clock::now();
        model.load();
        const double load_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
        std::cout << "LOADED backend=" << args.backend << " load_s=" << std::setprecision(2) << std::fixed
                  << load_s << " sage_int8=" << model.using_sage_int8_sm86_prefill()
                  << " gdn_wy=" << model.using_gdn_wy_prefill() << "\n" << std::flush;

        if (args.mode == "ppl") {
            run_ppl_mode(model, args, args.ppl_manifest.empty() ? args.manifest : args.ppl_manifest);
        } else if (args.mode == "gen") {
            run_gen_mode(model, args, args.gen_manifest.empty() ? args.manifest : args.gen_manifest);
        } else {
            if (!args.ppl_manifest.empty()) run_ppl_mode(model, args, args.ppl_manifest);
            if (!args.gen_manifest.empty()) run_gen_mode(model, args, args.gen_manifest);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "W6A8_QUALITY_EVAL_FAIL: " << e.what() << "\n";
        return 1;
    }
}
