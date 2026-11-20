#pragma once

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define HOMEENGINE_HAS_NVTX3 1
#else
#define HOMEENGINE_HAS_NVTX3 0
#endif

namespace homeengine::runtime {

// Lightweight zero-synchronization RAII NVTX range wrapper for Nsight Systems.
class NvtxRange {
public:
    explicit NvtxRange(const char* name) noexcept {
#if HOMEENGINE_HAS_NVTX3
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~NvtxRange() {
#if HOMEENGINE_HAS_NVTX3
        nvtxRangePop();
#endif
    }

    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace homeengine::runtime
