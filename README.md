# HomeEngine

HomeEngine is a C++20/CUDA command-line tool. The initial command probes the local NVIDIA GPUs, PCIe/NVLink topology, free device memory, and bidirectional peer-to-peer transfer availability.

## Build and run

Requires CMake 3.24 or newer, a CUDA Toolkit 13.x installation, and an NVIDIA driver. On Linux, `nvidia-smi` and PCI device sysfs entries are used to report the observed topology and negotiated PCIe link.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/homeengine probe
ctest --test-dir build --output-on-failure
```

The probe exits successfully when it finds exactly two RTX 3090 GPUs, reads each negotiated PCIe link, detects an NVLink path, and verifies a peer copy in both directions. The CTest smoke test runs the same hardware probe.
