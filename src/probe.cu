#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t kPeerTransferBytes = 4096;

bool cuda_ok(cudaError_t status, std::string_view operation) {
    if (status == cudaSuccess) {
        return true;
    }
    std::cerr << "ERROR: " << operation << ": " << cudaGetErrorString(status)
              << " (CUDA error " << static_cast<int>(status) << ")\n";
    return false;
}

// Read Linux PCIe negotiated link properties for an explicit sysfs device path.
std::string read_pcie_link(const cudaDeviceProp& properties, bool& available) {
    std::ostringstream base;
    base << "/sys/bus/pci/devices/" << std::hex << std::setfill('0') << std::setw(4)
         << properties.pciDomainID << ':' << std::setw(2) << properties.pciBusID << ':'
         << std::setw(2) << properties.pciDeviceID << ".0";
    std::ifstream speed(base.str() + "/current_link_speed");
    std::ifstream width(base.str() + "/current_link_width");
    std::string speed_value;
    std::string width_value;
    if (!(speed >> speed_value) || !(width >> width_value)) {
        available = false;
        return "unavailable (PCIe sysfs current link fields not readable)";
    }
    available = true;
    return "negotiated " + speed_value + ", x" + width_value;
}

std::vector<std::string> words(const std::string& line) {
    std::istringstream input(line);
    std::vector<std::string> result;
    for (std::string word; input >> word;) {
        result.push_back(std::move(word));
    }
    return result;
}

std::string without_ansi(const std::string& text) {
    std::string clean;
    clean.reserve(text.size());
    int escape_state = 0;
    for (char character : text) {
        if (escape_state == 1) {
            escape_state = character == '[' ? 2 : 0;
            continue;
        }
        if (escape_state == 2) {
            if (character >= '@' && character <= '~') {
                escape_state = 0;
            }
            continue;
        }
        if (character == '\x1b') {
            escape_state = 1;
            continue;
        }
        clean.push_back(character);
    }
    return clean;
}

bool query_topology(std::string& pair_link) {
    FILE* pipe = popen("nvidia-smi topo -m 2>&1", "r");
    if (pipe == nullptr) {
        std::cerr << "ERROR: cannot start `nvidia-smi topo -m`; PCIe/NVLink matrix unavailable\n";
        return false;
    }

    std::string output;
    std::array<char, 512> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    const int command_status = pclose(pipe);
    output = without_ansi(output);
    std::cout << "TOPOLOGY_MATRIX_BEGIN (nvidia-smi topo -m)\n" << output
              << "TOPOLOGY_MATRIX_END\n";
    if (command_status != 0) {
        std::cerr << "ERROR: `nvidia-smi topo -m` failed with status " << command_status << '\n';
        return false;
    }

    std::vector<std::string> header;
    std::vector<std::string> row0;
    std::vector<std::string> row1;
    std::istringstream lines(output);
    for (std::string line; std::getline(lines, line);) {
        const auto tokens = words(line);
        if (!tokens.empty() && tokens.front() == "GPU0") {
            if (header.empty()) {
                header = tokens;
            } else {
                row0 = tokens;
            }
        } else if (!tokens.empty() && tokens.front() == "GPU1") {
            row1 = tokens;
        }
    }

    auto link_from_row = [&header](const std::vector<std::string>& row,
                                   const std::string& gpu) -> std::string {
        for (std::size_t column = 0; column < header.size(); ++column) {
            if (header[column] == gpu && column + 1 < row.size()) {
                return row[column + 1];
            }
        }
        return {};
    };
    const std::string link01 = link_from_row(row0, "GPU1");
    const std::string link10 = link_from_row(row1, "GPU0");
    if (link01.empty() || link10.empty() || link01 != link10) {
        std::cerr << "ERROR: could not resolve a symmetric GPU0/GPU1 entry in `nvidia-smi topo -m`\n";
        return false;
    }
    pair_link = link01;
    return true;
}

bool peer_copy_test(int source, int destination) {
    int can_access_peer = 0;
    if (!cuda_ok(cudaDeviceCanAccessPeer(&can_access_peer, destination, source),
                 "cudaDeviceCanAccessPeer(destination, source)")) {
        return false;
    }
    std::cout << "P2P capability GPU" << source << " -> GPU" << destination << ": "
              << (can_access_peer ? "available" : "unavailable") << '\n';
    if (!can_access_peer) {
        return false;
    }

    if (!cuda_ok(cudaSetDevice(destination), "cudaSetDevice(destination)")) {
        return false;
    }
    const cudaError_t enable_status = cudaDeviceEnablePeerAccess(source, 0);
    if (enable_status != cudaSuccess && enable_status != cudaErrorPeerAccessAlreadyEnabled) {
        return cuda_ok(enable_status, "cudaDeviceEnablePeerAccess(source)");
    }
    if (enable_status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    }

    void* source_buffer = nullptr;
    void* destination_buffer = nullptr;
    bool success = false;
    std::vector<unsigned char> sent(kPeerTransferBytes);
    std::vector<unsigned char> received(kPeerTransferBytes);
    for (std::size_t i = 0; i < sent.size(); ++i) {
        sent[i] = static_cast<unsigned char>((i * 37U + source * 11U + destination) & 0xffU);
    }

    if (!cuda_ok(cudaSetDevice(source), "cudaSetDevice(source)") ||
        !cuda_ok(cudaMalloc(&source_buffer, kPeerTransferBytes), "cudaMalloc(source)")) {
        goto cleanup;
    }
    if (!cuda_ok(cudaMemcpy(source_buffer, sent.data(), kPeerTransferBytes, cudaMemcpyHostToDevice),
                 "cudaMemcpy(host to source GPU)") ||
        !cuda_ok(cudaSetDevice(destination), "cudaSetDevice(destination)") ||
        !cuda_ok(cudaMalloc(&destination_buffer, kPeerTransferBytes), "cudaMalloc(destination)")) {
        goto cleanup;
    }
    if (!cuda_ok(cudaMemcpyPeer(destination_buffer, destination, source_buffer, source,
                               kPeerTransferBytes),
                 "cudaMemcpyPeer")) {
        goto cleanup;
    }
    if (!cuda_ok(cudaMemcpy(received.data(), destination_buffer, kPeerTransferBytes,
                           cudaMemcpyDeviceToHost),
                 "cudaMemcpy(destination GPU to host)")) {
        goto cleanup;
    }
    success = sent == received;
    std::cout << "P2P transfer GPU" << source << " -> GPU" << destination << ": "
              << (success ? "PASS (4096 bytes, verified)" : "FAIL (payload mismatch)") << '\n';

cleanup:
    if (destination_buffer != nullptr) {
        (void)cudaSetDevice(destination);
        (void)cudaFree(destination_buffer);
    }
    if (source_buffer != nullptr) {
        (void)cudaSetDevice(source);
        (void)cudaFree(source_buffer);
    }
    return success;
}

}  // namespace

int run_probe() {
    int device_count = 0;
    if (!cuda_ok(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount")) {
        return 1;
    }
    std::cout << "CUDA devices detected: " << device_count << '\n';
    if (device_count == 0) {
        std::cerr << "ERROR: no CUDA-capable devices detected\n";
        return 1;
    }

    bool expected_devices = device_count == 2;
    bool pcie_ok = true;
    for (int device = 0; device < device_count; ++device) {
        cudaDeviceProp properties{};
        if (!cuda_ok(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties")) {
            return 1;
        }
        std::uint64_t free_bytes = 0;
        std::uint64_t total_bytes = 0;
        if (!cuda_ok(cudaSetDevice(device), "cudaSetDevice") ||
            !cuda_ok(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo")) {
            return 1;
        }
        const bool is_rtx3090 = std::string(properties.name).find("RTX 3090") != std::string::npos;
        expected_devices = expected_devices && is_rtx3090;
        bool pcie_available = false;
        const std::string pcie = read_pcie_link(properties, pcie_available);
        pcie_ok = pcie_ok && pcie_available;
        std::cout << "GPU" << device << ": " << properties.name
                  << " | compute capability " << properties.major << '.' << properties.minor
                  << " | PCI " << std::hex << std::setfill('0') << std::setw(4)
                  << properties.pciDomainID << ':' << std::setw(2) << properties.pciBusID << ':'
                  << std::setw(2) << properties.pciDeviceID << ".0"
                  << std::dec << " | memory available " << free_bytes / (1024 * 1024)
                  << " MiB / " << total_bytes / (1024 * 1024) << " MiB"
                  << " | PCIe " << pcie << '\n';
    }

    if (!pcie_ok) {
        std::cerr << "ERROR: PCIe negotiated speed/width could not be read for every GPU\n";
    }

    if (!expected_devices) {
        std::cerr << "ERROR: expected exactly two devices whose names identify RTX 3090\n";
    }

    std::string topology_link;
    const bool topology_ok = query_topology(topology_link);
    if (topology_ok) {
        std::cout << "GPU0 <-> GPU1 topology: " << topology_link;
        if (topology_link.rfind("NV", 0) == 0) {
            std::cout << " (NVLink path reported by nvidia-smi)";
        }
        std::cout << '\n';
    }

    bool p2p_ok = false;
    if (device_count == 2) {
        const bool forward = peer_copy_test(0, 1);
        const bool reverse = peer_copy_test(1, 0);
        p2p_ok = forward && reverse;
    } else {
        std::cerr << "ERROR: bidirectional P2P test requires exactly two GPUs\n";
    }

    if (!expected_devices || !pcie_ok || !topology_ok || !p2p_ok ||
        topology_link.rfind("NV", 0) != 0) {
        std::cerr << "PROBE_STATUS: FAIL\n";
        return 1;
    }
    std::cout << "PROBE_STATUS: PASS\n";
    return 0;
}
