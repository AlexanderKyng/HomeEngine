#include "homeengine/json.hpp"
#include "homeengine/qsa_attention.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using homeengine::json::Value;
constexpr double kTcMaxRelativeL2 = 0.003;
constexpr double kTcMinCosine = 0.99999;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    void* data = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        if (bytes != 0) cuda_check(cudaMalloc(&data, bytes), "cudaMalloc capture replay");
    }
    ~DeviceBuffer() {
        if (data) cudaFree(data);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct ArrayInfo {
    std::size_t offset = 0;
    std::vector<std::size_t> shape;
    std::size_t elements = 0;
};

ArrayInfo get_array(const Value& root, const char* name) {
    const Value* arrays = root.find("arrays");
    const Value* item = arrays ? arrays->find(name) : nullptr;
    if (!item || !item->is_object()) throw std::runtime_error(std::string("missing capture array: ") + name);
    const Value* shape = item->find("shape");
    if (!shape || !shape->is_array()) throw std::runtime_error(std::string("missing shape for: ") + name);

    ArrayInfo info;
    info.offset = static_cast<std::size_t>(item->get_integer("offset", -1));
    info.elements = 1;
    for (const auto& dim : shape->as_array()) {
        const auto size = dim.as_integer();
        if (size < 0) throw std::runtime_error("negative capture dimension");
        info.shape.push_back(static_cast<std::size_t>(size));
        info.elements *= static_cast<std::size_t>(size);
    }
    return info;
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    const auto size = std::filesystem::file_size(path);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    std::ifstream input(path, std::ios::binary);
    if (!input || !input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        throw std::runtime_error("failed to read capture binary: " + path.string());
    }
    return bytes;
}

void check_range(const std::vector<std::uint8_t>& bytes, const ArrayInfo& array,
                 std::size_t element_size, const char* name) {
    const std::size_t size = array.elements * element_size;
    if (array.offset > bytes.size() || size > bytes.size() - array.offset) {
        throw std::runtime_error(std::string("capture array outside binary: ") + name);
    }
}

float bf16_to_float(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

struct ErrorMetrics {
    double cosine = 1.0;
    double relative_l2 = 0.0;
    double max_abs = 0.0;
    std::size_t bit_exact = 0;
    std::size_t elements = 0;
};

ErrorMetrics compare(const std::vector<std::uint16_t>& actual,
                     const std::uint16_t* expected,
                     std::size_t count) {
    ErrorMetrics result;
    double dot = 0.0;
    double actual_norm = 0.0;
    double expected_norm = 0.0;
    double error_norm = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const float a = bf16_to_float(actual[i]);
        const float e = bf16_to_float(expected[i]);
        const double diff = static_cast<double>(a) - e;
        dot += static_cast<double>(a) * e;
        actual_norm += static_cast<double>(a) * a;
        expected_norm += static_cast<double>(e) * e;
        error_norm += diff * diff;
        result.max_abs = std::max(result.max_abs, std::abs(diff));
        result.bit_exact += actual[i] == expected[i];
    }
    result.elements = count;
    const double denom = std::sqrt(actual_norm * expected_norm);
    result.cosine = denom > 0.0 ? dot / denom : 1.0;
    result.relative_l2 = expected_norm > 0.0 ? std::sqrt(error_norm / expected_norm) : std::sqrt(error_norm);
    return result;
}

double percentile(std::vector<float> samples, double quantile) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const auto index = static_cast<std::size_t>(std::ceil(quantile * samples.size())) - 1;
    return samples[std::min(index, samples.size() - 1)];
}

struct Options {
    std::filesystem::path capture_dir = ".agents/progress/qsa-int8-phase0/captures/all-captures";
    std::filesystem::path output;
    std::string kernel = "reference";
    std::string scenario_contains;
    int warmups = 5;
    int iterations = 30;
    int device_override = -1;
    int capture_limit = 0;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--capture-dir") options.capture_dir = value("--capture-dir");
        else if (arg == "--output") options.output = value("--output");
        else if (arg == "--kernel") options.kernel = value("--kernel");
        else if (arg == "--scenario-contains") options.scenario_contains = value("--scenario-contains");
        else if (arg == "--warmups") options.warmups = std::stoi(value("--warmups"));
        else if (arg == "--iterations") options.iterations = std::stoi(value("--iterations"));
        else if (arg == "--device") options.device_override = std::stoi(value("--device"));
        else if (arg == "--limit-captures") options.capture_limit = std::stoi(value("--limit-captures"));
        else if (arg == "--help") {
            std::cout << "qsa_qwen4_capture_bench [--capture-dir DIR] [--output CSV] [--kernel reference|tc] "
                         "[--scenario-contains TEXT] [--warmups N] [--iterations N] [--device N] [--limit-captures N]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.warmups < 0 || options.iterations <= 0 || options.capture_limit < 0) {
        throw std::runtime_error("warmups must be >= 0 and iterations must be > 0");
    }
    if (options.kernel != "reference" && options.kernel != "tc") {
        throw std::runtime_error("--kernel must be reference or tc");
    }
    return options;
}

struct CaseResult {
    std::string scenario;
    std::string filename;
    std::string kernel;
    int device = 0;
    int layer = 0;
    int pass = -1;
    std::string mode;
    int context = 0;
    int seq_len = 0;
    int rows = 0;
    int max_selected = 0;
    int min_count = 0;
    int max_count = 0;
    double mean_count = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    ErrorMetrics error;
    std::size_t transient_bytes = 0;
};

CaseResult run_case(const std::filesystem::path& json_path, const Options& options,
                    int device_count, cudaStream_t stream, cudaEvent_t start, cudaEvent_t stop) {
    std::ifstream json_file(json_path);
    if (!json_file) throw std::runtime_error("failed to open capture metadata: " + json_path.string());
    std::string json_text((std::istreambuf_iterator<char>(json_file)), std::istreambuf_iterator<char>());
    const Value metadata = Value::parse(json_text);
    const auto bin_path = json_path.parent_path() / (json_path.stem().string() + ".bin");
    const auto binary = read_file(bin_path);

    const int recorded_device = static_cast<int>(metadata.get_integer("device", -1));
    const int device = options.device_override >= 0 ? options.device_override : recorded_device;
    if (device < 0 || device >= device_count) throw std::runtime_error("capture selects unavailable GPU");
    cuda_check(cudaSetDevice(device), "cudaSetDevice capture device");

    const int batch = static_cast<int>(metadata.get_integer("batch_size"));
    const int seq_len = static_cast<int>(metadata.get_integer("seq_len"));
    const int context = static_cast<int>(metadata.get_integer("context_tokens"));
    const int cache_len = static_cast<int>(metadata.get_integer("cache_len", context));
    const int q_heads = static_cast<int>(metadata.get_integer("num_q_heads"));
    const int kv_heads = static_cast<int>(metadata.get_integer("num_kv_heads"));
    const int head_dim = static_cast<int>(metadata.get_integer("head_dim"));
    const int max_selected = static_cast<int>(metadata.get_integer("max_selected"));
    const int layer = static_cast<int>(metadata.get_integer("layer"));
    const int pass = static_cast<int>(metadata.get_integer("pass", -1));
    const std::string scenario = metadata.get_string("scenario");
    const std::string mode = metadata.get_string("mode");
    if (batch != 1 || seq_len <= 0 || context <= 0 || q_heads <= 0 || kv_heads <= 0 ||
        head_dim != 256 || max_selected <= 0) {
        throw std::runtime_error("unsupported QSA capture shape: " + json_path.string());
    }

    const ArrayInfo q = get_array(metadata, "q");
    const ArrayInfo gate = get_array(metadata, "gate");
    const ArrayInfo selected = get_array(metadata, "selected_indices");
    const ArrayInfo counts = get_array(metadata, "selected_counts");
    const ArrayInfo compact_k = get_array(metadata, "k_cache");
    const ArrayInfo compact_v = get_array(metadata, "v_cache");
    const ArrayInfo expected = get_array(metadata, "output");
    for (const auto& entry : {std::pair{&q, "q"}, std::pair{&gate, "gate"},
                              std::pair{&selected, "selected_indices"}, std::pair{&counts, "selected_counts"},
                              std::pair{&compact_k, "k_cache"}, std::pair{&compact_v, "v_cache"},
                              std::pair{&expected, "output"}}) {
        const std::size_t element_size = (std::string(entry.second) == "selected_indices" ||
                                          std::string(entry.second) == "selected_counts")
            ? sizeof(std::int32_t) : sizeof(std::uint16_t);
        check_range(binary, *entry.first, element_size, entry.second);
    }

    const std::size_t rows = static_cast<std::size_t>(batch) * seq_len;
    if (q.elements != rows * q_heads * head_dim || gate.elements != q.elements ||
        selected.elements != rows * max_selected || counts.elements != rows || expected.elements != q.elements) {
        throw std::runtime_error("QSA capture array shape mismatch: " + json_path.string());
    }
    if (selected.shape.size() != 2 || selected.shape[1] != static_cast<std::size_t>(max_selected) ||
        compact_k.shape.size() != 4 || compact_v.shape.size() != 4 || compact_k.shape != compact_v.shape ||
        compact_k.shape[2] != static_cast<std::size_t>(kv_heads) || compact_k.shape[3] != static_cast<std::size_t>(head_dim)) {
        throw std::runtime_error("unexpected QSA cache layout: " + json_path.string());
    }

    const Value* positions_value = metadata.find("cache_positions");
    if (!positions_value || !positions_value->is_array()) throw std::runtime_error("missing cache_positions");
    const auto& positions = positions_value->as_array();
    const std::size_t cache_row_values = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::size_t cache_row_bytes = cache_row_values * sizeof(std::uint16_t);
    if (positions.size() != compact_k.shape[1]) throw std::runtime_error("cache_positions length mismatch");
    const std::size_t max_seq_len = std::max<std::size_t>(cache_len, context);
    std::vector<std::uint16_t> dense_k(max_seq_len * cache_row_values, 0);
    std::vector<std::uint16_t> dense_v(max_seq_len * cache_row_values, 0);
    const auto* compact_k_data = binary.data() + compact_k.offset;
    const auto* compact_v_data = binary.data() + compact_v.offset;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto position = positions[i].as_integer();
        if (position < 0 || static_cast<std::size_t>(position) >= max_seq_len) {
            throw std::runtime_error("cache position outside recorded sequence");
        }
        std::memcpy(dense_k.data() + static_cast<std::size_t>(position) * cache_row_values,
                    compact_k_data + i * cache_row_bytes, cache_row_bytes);
        std::memcpy(dense_v.data() + static_cast<std::size_t>(position) * cache_row_values,
                    compact_v_data + i * cache_row_bytes, cache_row_bytes);
    }

    const auto* h_q = binary.data() + q.offset;
    const auto* h_gate = binary.data() + gate.offset;
    const auto* h_selected = binary.data() + selected.offset;
    const auto* h_counts = binary.data() + counts.offset;
    std::vector<std::uint16_t> expected_host(expected.elements);
    std::memcpy(expected_host.data(), binary.data() + expected.offset,
                expected_host.size() * sizeof(std::uint16_t));
    std::vector<std::int32_t> count_host(counts.elements);
    std::memcpy(count_host.data(), h_counts, count_host.size() * sizeof(std::int32_t));

    std::size_t free_before = 0, total = 0, free_after = 0;
    cuda_check(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo before replay allocations");

    DeviceBuffer d_q(q.elements * sizeof(std::uint16_t));
    DeviceBuffer d_gate(gate.elements * sizeof(std::uint16_t));
    DeviceBuffer d_selected(selected.elements * sizeof(std::int32_t));
    DeviceBuffer d_counts(counts.elements * sizeof(std::int32_t));
    DeviceBuffer d_k(dense_k.size() * sizeof(std::uint16_t));
    DeviceBuffer d_v(dense_v.size() * sizeof(std::uint16_t));
    DeviceBuffer d_output(expected.elements * sizeof(std::uint16_t));
    const std::size_t partial_bytes = options.kernel == "tc"
        ? homeengine::runtime::qsa_sparse_gqa_tc_workspace_bytes(
              static_cast<int>(rows), max_selected, q_heads, head_dim)
        : 0;
    DeviceBuffer d_partial(partial_bytes);
    cuda_check(cudaMemcpyAsync(d_q.data, h_q, q.elements * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream), "copy Q");
    cuda_check(cudaMemcpyAsync(d_gate.data, h_gate, gate.elements * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream), "copy gate");
    cuda_check(cudaMemcpyAsync(d_selected.data, h_selected, selected.elements * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "copy selected indices");
    cuda_check(cudaMemcpyAsync(d_counts.data, h_counts, counts.elements * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream), "copy selected counts");
    cuda_check(cudaMemcpyAsync(d_k.data, dense_k.data(), dense_k.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream), "copy K cache");
    cuda_check(cudaMemcpyAsync(d_v.data, dense_v.data(), dense_v.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream), "copy V cache");
    cuda_check(cudaStreamSynchronize(stream), "synchronize capture setup");

    auto invoke = [&]() {
        homeengine::runtime::launch_qsa_sparse_gqa_forward(
            d_q.data, d_gate.data, d_k.data, d_v.data,
            static_cast<const std::int32_t*>(d_selected.data),
            static_cast<const std::int32_t*>(d_counts.data), d_output.data,
            batch, seq_len, static_cast<int>(max_seq_len), max_selected,
            q_heads, kv_heads, head_dim, context - seq_len, layer, stream,
            d_partial.data, partial_bytes);
    };
    for (int i = 0; i < options.warmups; ++i) invoke();
    cuda_check(cudaStreamSynchronize(stream), "synchronize QSA warmups");
    std::vector<float> times;
    times.reserve(static_cast<std::size_t>(options.iterations));
    for (int i = 0; i < options.iterations; ++i) {
        cuda_check(cudaEventRecord(start, stream), "record QSA start");
        invoke();
        cuda_check(cudaEventRecord(stop, stream), "record QSA stop");
        cuda_check(cudaEventSynchronize(stop), "wait for QSA replay");
        float elapsed = 0.0f;
        cuda_check(cudaEventElapsedTime(&elapsed, start, stop), "read QSA event time");
        times.push_back(elapsed);
    }

    std::vector<std::uint16_t> actual(expected.elements);
    cuda_check(cudaMemcpyAsync(actual.data(), d_output.data, actual.size() * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, stream), "copy QSA output");
    cuda_check(cudaStreamSynchronize(stream), "synchronize QSA output");
    cuda_check(cudaMemGetInfo(&free_after, &total), "cudaMemGetInfo after replay allocations");

    int min_count = max_selected;
    int max_count = 0;
    std::int64_t count_sum = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        min_count = std::min(min_count, count_host[row]);
        max_count = std::max(max_count, count_host[row]);
        count_sum += count_host[row];
    }

    CaseResult result;
    result.scenario = scenario;
    result.filename = json_path.filename().string();
    result.kernel = options.kernel;
    result.device = device;
    result.layer = layer;
    result.pass = pass;
    result.mode = mode;
    result.context = context;
    result.seq_len = seq_len;
    result.rows = static_cast<int>(rows);
    result.max_selected = max_selected;
    result.min_count = min_count;
    result.max_count = max_count;
    result.mean_count = static_cast<double>(count_sum) / rows;
    result.p50_ms = percentile(times, 0.50);
    result.p95_ms = percentile(times, 0.95);
    result.error = compare(actual, expected_host.data(), expected.elements);
    result.transient_bytes = free_before >= free_after ? free_before - free_after : 0;
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (!std::filesystem::is_directory(options.capture_dir)) {
            throw std::runtime_error("capture directory does not exist: " + options.capture_dir.string());
        }
        int device_count = 0;
        cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count < 2) throw std::runtime_error("Qwen4 capture replay requires both RTX 3090 devices");

        std::vector<std::filesystem::path> captures;
        for (const auto& entry : std::filesystem::directory_iterator(options.capture_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".json") captures.push_back(entry.path());
        }
        std::sort(captures.begin(), captures.end());
        if (captures.size() != 280) {
            throw std::runtime_error("expected 280 QSA metadata captures, found " + std::to_string(captures.size()));
        }
        if (!options.scenario_contains.empty()) {
            captures.erase(std::remove_if(captures.begin(), captures.end(), [&](const auto& path) {
                std::ifstream metadata_file(path);
                if (!metadata_file) throw std::runtime_error("failed to open capture metadata: " + path.string());
                std::string metadata_text((std::istreambuf_iterator<char>(metadata_file)), std::istreambuf_iterator<char>());
                const auto metadata = Value::parse(metadata_text);
                return metadata.get_string("scenario").find(options.scenario_contains) == std::string::npos;
            }), captures.end());
            if (captures.empty()) throw std::runtime_error("scenario filter selected no captures");
        }
        const std::size_t expected_captures = options.capture_limit > 0
            ? std::min(captures.size(), static_cast<std::size_t>(options.capture_limit))
            : captures.size();
        captures.resize(expected_captures);

        std::ofstream file_output;
        std::ostream* output = &std::cout;
        if (!options.output.empty()) {
            file_output.open(options.output, std::ios::trunc);
            if (!file_output) throw std::runtime_error("could not create CSV: " + options.output.string());
            output = &file_output;
        }
        *output << "scenario,file,kernel,device,layer,pass,mode,context,seq_len,rows,max_selected,min_count,max_count,mean_count,p50_ms,p95_ms,bit_exact_fraction,cosine,relative_l2,max_abs,transient_vram_mib\n";
        *output << std::setprecision(9);

        std::map<int, cudaStream_t> streams;
        std::map<int, cudaEvent_t> starts;
        std::map<int, cudaEvent_t> stops;
        std::map<std::string, std::vector<float>> scenario_times;
        std::map<int, std::size_t> peak_transient;
        std::size_t completed = 0;
        double worst_l2 = 0.0;
        double worst_max_abs = 0.0;
        double min_cosine = 1.0;
        std::size_t bit_exact_elements = 0;
        std::size_t total_elements = 0;
        int count_max = 0;
        for (const auto& path : captures) {
            // Capture metadata assigns each case to its original rank/device.
            std::ifstream metadata_file(path);
            if (!metadata_file) throw std::runtime_error("failed to open capture metadata: " + path.string());
            std::string metadata_text((std::istreambuf_iterator<char>(metadata_file)), std::istreambuf_iterator<char>());
            const auto metadata = Value::parse(metadata_text);
            const int recorded = static_cast<int>(metadata.get_integer("device", -1));
            const int device = options.device_override >= 0 ? options.device_override : recorded;
            if (device < 0 || device >= device_count) throw std::runtime_error("capture selects unavailable GPU");
            if (!streams.count(device)) {
                cuda_check(cudaSetDevice(device), "cudaSetDevice event setup");
                cudaStream_t stream = nullptr;
                cudaEvent_t start = nullptr, stop = nullptr;
                cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create QSA replay stream");
                cuda_check(cudaEventCreate(&start), "create QSA start event");
                cuda_check(cudaEventCreate(&stop), "create QSA stop event");
                streams.emplace(device, stream);
                starts.emplace(device, start);
                stops.emplace(device, stop);
            }
            const auto result = run_case(path, options, device_count, streams.at(device), starts.at(device), stops.at(device));
            *output << result.scenario << ',' << result.filename << ',' << result.kernel << ','
                    << result.device << ',' << result.layer << ','
                    << result.pass << ',' << result.mode << ',' << result.context << ',' << result.seq_len << ','
                    << result.rows << ',' << result.max_selected << ',' << result.min_count << ',' << result.max_count << ','
                    << result.mean_count << ',' << result.p50_ms << ',' << result.p95_ms << ','
                    << static_cast<double>(result.error.bit_exact) / result.error.elements << ','
                    << result.error.cosine << ',' << result.error.relative_l2 << ',' << result.error.max_abs << ','
                    << static_cast<double>(result.transient_bytes) / (1024.0 * 1024.0) << '\n';
            scenario_times[result.scenario].push_back(static_cast<float>(result.p50_ms));
            peak_transient[result.device] = std::max(peak_transient[result.device], result.transient_bytes);
            worst_l2 = std::max(worst_l2, result.error.relative_l2);
            worst_max_abs = std::max(worst_max_abs, result.error.max_abs);
            min_cosine = std::min(min_cosine, result.error.cosine);
            bit_exact_elements += result.error.bit_exact;
            total_elements += result.error.elements;
            count_max = std::max(count_max, result.max_count);
            ++completed;
            if (completed % 20 == 0) {
                std::cerr << "replayed " << completed << "/" << captures.size() << " captures\n";
            }
        }
        if (file_output) file_output.flush();
        for (const auto& [device, stream] : streams) {
            cuda_check(cudaSetDevice(device), "cudaSetDevice teardown");
            cuda_check(cudaStreamSynchronize(stream), "synchronize replay teardown");
            cudaEventDestroy(starts.at(device));
            cudaEventDestroy(stops.at(device));
            cudaStreamDestroy(stream);
        }

        std::cout << std::setprecision(6)
                  << "QSA_CAPTURE_REPLAY_KERNEL: " << options.kernel << '\n'
                  << "QSA_CAPTURE_REPLAY_NUMERICAL_LIMITS: relative_l2<=" << kTcMaxRelativeL2
                  << " cosine>=" << kTcMinCosine << '\n'
                  << "QSA_CAPTURE_REPLAY_STATUS: "
                  << ((options.kernel == "reference"
                           ? worst_l2 == 0.0 && min_cosine >= 0.999999 && bit_exact_elements == total_elements
                           : worst_l2 <= kTcMaxRelativeL2 && min_cosine >= kTcMinCosine)
                          ? "PASS"
                          : "FAIL")
                  << " captures=" << completed
                  << " bit_exact_fraction=" << static_cast<double>(bit_exact_elements) / total_elements
                  << " minimum_cosine=" << min_cosine << " worst_relative_l2=" << worst_l2
                  << " worst_max_abs=" << worst_max_abs << " max_selected_count=" << count_max << '\n';
        for (const auto& [scenario, samples] : scenario_times) {
            std::cout << "QSA_CAPTURE_REPLAY_SCENARIO: " << scenario
                      << " captures=" << samples.size()
                      << " p50_ms=" << percentile(samples, 0.50)
                      << " p95_ms=" << percentile(samples, 0.95) << '\n';
        }
        for (const auto& [device, bytes] : peak_transient) {
            std::cout << "QSA_CAPTURE_REPLAY_VRAM: device=" << device
                      << " max_case_transient_mib=" << static_cast<double>(bytes) / (1024.0 * 1024.0) << '\n';
        }
        const bool reference_ok = worst_l2 == 0.0 && min_cosine >= 0.999999 && bit_exact_elements == total_elements;
        const bool tc_ok = worst_l2 <= kTcMaxRelativeL2 && min_cosine >= kTcMinCosine;
        if (completed != expected_captures || (options.kernel == "reference" ? !reference_ok : !tc_ok)) {
            std::cerr << "QSA capture replay exceeded the configured numerical fidelity tolerance\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "QSA_CAPTURE_REPLAY_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
