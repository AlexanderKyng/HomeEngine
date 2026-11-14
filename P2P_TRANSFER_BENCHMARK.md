# CUDA P2P transfer benchmark

## Reproduction

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/homeengine bench-p2p
```

The benchmark transfers device buffers with `cudaMemcpyPeerAsync`. CUDA Events bracket each individual copy on a nonblocking stream belonging to the destination GPU. For each direction and payload size, it submits 20 warmup copies, synchronizes, then gathers 50 event-timed samples and reports their median. The reported bandwidth is decimal Go/s (`payload bytes / median seconds / 1e9`). Buffer allocation and host-to-device initialization are outside the timed region. After timing, it copies the final destination buffer back and compares every byte with the deterministic source payload.

## Measured run

- Date: 2026-11-14
- Repository revision before benchmark changes: `71a5a91` (`master`)
- Hardware: 2 × NVIDIA GeForce RTX 3090, compute capability 8.6
- Interconnect: `NV4` reported by `nvidia-smi topo -m`
- Driver: `595.99.02`
- CUDA Toolkit: `13.4.92`
- Warmup / measured copies: `20 / 50` per direction and size
- Integrity: all six source/destination and size combinations passed byte-for-byte comparison

| Direction | Payload | Median latency (µs) | Bandwidth (Go/s) | Integrity |
|---|---:|---:|---:|---|
| GPU0 → GPU1 | 4 KiB | 4.096 | 1.000 | PASS |
| GPU0 → GPU1 | 1 MiB | 24.416 | 42.946 | PASS |
| GPU0 → GPU1 | 64 MiB | 1,272.256 | 52.748 | PASS |
| GPU1 → GPU0 | 4 KiB | 8.352 | 0.490 | PASS |
| GPU1 → GPU0 | 1 MiB | 32.768 | 32.000 | PASS |
| GPU1 → GPU0 | 64 MiB | 1,280.000 | 52.429 | PASS |

These values are the output of one invocation on the listed machine. They describe the isolated peer-copy operation, not end-to-end inference performance.

## Compatibility check

After the change, `homeengine probe` completed successfully on both RTX 3090s, reported the `NV4` path, and verified its bidirectional 4,096-byte P2P copies (`PROBE_STATUS: PASS`).
