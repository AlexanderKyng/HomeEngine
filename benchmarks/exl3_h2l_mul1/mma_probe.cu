// Empirical probe of mma A-fragment layouts on SM86 (B and C layouts per PTX ISA):
//  - mma.m16n8k32.s8 : B b0 = B[k=4*tig+i][n=g], b1 = B[k=16+4*tig+i][n=g]
//  - mma.m16n8k64.s4 : B b0 = B[k=8*tig+i][n=g],  b1 = B[k=32+8*tig+i][n=g]
//  - C: c0=(row g, col 2*tig), c1=(row g, col 2*tig+1), c2=(row g+8, col 2*tig), c3=(+1)
// Solves: which (reg, slot) of the A fragment holds A[row][k].
#include <cstdio>
#include <cstdint>
#include <vector>

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), \
                         __FILE__, __LINE__);                                    \
            std::exit(1);                                                       \
        }                                                                        \
    } while (0)

__device__ __forceinline__ void mma_s8(std::int32_t d[4], const std::uint32_t a[4],
                                       std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s4(std::int32_t d[4], const std::uint32_t a[4],
                                       std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// out[(half*16 + row) * 64 + k] = id of (reg,slot) holding A[row][k]; half 0: c0 rows, 1: c2 rows.
__global__ void probe_s8(int* out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    for (int k0 = 0; k0 < 32; ++k0) {
        std::uint32_t b0 = 0, b1 = 0;
        for (int i = 0; i < 4; ++i) {
            if (4 * tig + i == k0) b0 |= 1u << (8 * i);
            if (16 + 4 * tig + i == k0) b1 |= 1u << (8 * i);
        }
        for (int reg = 0; reg < 4; ++reg) {
            for (int slot = 0; slot < 4; ++slot) {
                std::uint32_t a[4] = {0, 0, 0, 0};
                a[reg] = 1u << (8 * slot);  // byte value 1 (all lanes identical)
                std::int32_t c[4] = {0, 0, 0, 0};
                mma_s8(c, a, b0, b1);
                const int id = reg * 4 + slot + 1;
                if (c[0] != 0) out[(0 * 16 + g) * 32 + k0] = id;
                if (c[2] != 0) out[(1 * 16 + g) * 32 + k0] = id;
            }
        }
    }
}

__global__ void probe_s4(int* out) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    for (int k0 = 0; k0 < 64; ++k0) {
        std::uint32_t b0 = 0, b1 = 0;
        for (int i = 0; i < 8; ++i) {
            if (8 * tig + i == k0) b0 |= 1u << (4 * i);
            if (32 + 8 * tig + i == k0) b1 |= 1u << (4 * i);
        }
        for (int reg = 0; reg < 4; ++reg) {
            for (int slot = 0; slot < 8; ++slot) {
                std::uint32_t a[4] = {0, 0, 0, 0};
                a[reg] = 1u << (4 * slot);
                std::int32_t c[4] = {0, 0, 0, 0};
                mma_s4(c, a, b0, b1);
                const int id = reg * 8 + slot + 1;
                if (c[0] != 0) out[(0 * 16 + g) * 64 + k0] = id;
                if (c[2] != 0) out[(1 * 16 + g) * 64 + k0] = id;
            }
        }
    }
}

int main() {
    std::vector<int> h8(2 * 16 * 32, 0), h4(2 * 16 * 64, 0);
    int* d;
    CUDA_CHECK(cudaMalloc(&d, h4.size() * sizeof(int)));

    CUDA_CHECK(cudaMemset(d, 0, h8.size() * sizeof(int)));
    probe_s8<<<1, 32>>>(d);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h8.data(), d, h8.size() * sizeof(int), cudaMemcpyDeviceToHost));
    std::printf("=== m16n8k32.s8 A layout: (row,k) -> (reg,slot) id = reg*4+slot+1 ===\n");
    for (int half = 0; half < 2; ++half)
        for (int g = 0; g < 8; ++g) {
            std::printf("row=%d :", half == 0 ? g : g + 8);
            for (int k = 0; k < 32; ++k) std::printf(" %2d", h8[(half * 16 + g) * 32 + k]);
            std::printf("\n");
        }

    CUDA_CHECK(cudaMemset(d, 0, h4.size() * sizeof(int)));
    probe_s4<<<1, 32>>>(d);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h4.data(), d, h4.size() * sizeof(int), cudaMemcpyDeviceToHost));
    std::printf("=== m16n8k64.s4 A layout: (row,k) -> (reg,slot) id = reg*8+slot+1 ===\n");
    for (int half = 0; half < 2; ++half)
        for (int g = 0; g < 8; ++g) {
            std::printf("row=%d :", half == 0 ? g : g + 8);
            for (int k = 0; k < 64; ++k) std::printf(" %2d", h4[(half * 16 + g) * 64 + k]);
            std::printf("\n");
        }
    CUDA_CHECK(cudaFree(d));
    return 0;
}
