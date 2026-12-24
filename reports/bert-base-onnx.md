# TensorTrace report - onnx/bert-base

**Run ID:** `run-20261224-181248-onnx-bert-base`  
**Generated:** 2026-12-24T18:12:52.513283+00:00

## Environment

| Field | Value |
| --- | --- |
| Run ID | run-20261224-181248-onnx-bert-base |
| Platform | Linux-7.0.0-1020-azure-aarch64-with-glibc2.39 |
| Host OS | Linux 7.0.0-1020-azure |
| CPU model | Arm Neoverse-V3 |
| Physical / logical cores | 4 / 4 |
| Affinity | mask=f cpus=[0, 1, 2, 3] |
| NUMA | available |
| Cache topology | available |
| Python | 3.12.16 |
| perf stat | available |
| procfs | available |
| Measured at | 2026-12-24T18:12:48.127265+00:00 |
| torch | 2.14.1+cpu |
| onnxruntime | 1.31.0 |
| numpy | 2.4.6 |
| psutil | 7.2.2 |

## Configuration

| Field | Value |
| --- | --- |
| Backend | onnx |
| Model | bert-base |
| Batch size | 1 |
| Iterations | 30 |
| Warmup iterations | 5 |
| Threads requested | 0 |
| Threads effective | 4 |
| bfloat16 kernels | off |
| Seed | 42 |
| Input shape | [1, 128] |
| Parameters | 109,480,704 |

## Latency summary

| Metric | Value |
| --- | --- |
| Iterations | 30 |
| Mean | 129.952 ms |
| Median | 128.725 ms |
| p95 | 135.447 ms |
| Stddev | 2.442 ms |
| Min / max | 128.002 / 136.476 ms |
| Throughput | 7.695 inferences/s |

## Top 10 layers by total latency

| # | Layer | Operation | Mean ms | Total ms | % of total | Output bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | /layers.3/expand/MatMul/MatMulAddFusion | Gemm | 3.377 | 101.296 | 2.6 | 1,572,864 |
| 2 | /layers.0/shrink/MatMul/MatMulAddFusion | Gemm | 3.372 | 101.169 | 2.6 | 393,216 |
| 3 | /layers.5/expand/MatMul/MatMulAddFusion | Gemm | 3.348 | 100.447 | 2.6 | 1,572,864 |
| 4 | /layers.5/shrink/MatMul/MatMulAddFusion | Gemm | 3.306 | 99.191 | 2.6 | 393,216 |
| 5 | /layers.9/shrink/MatMul/MatMulAddFusion | Gemm | 3.293 | 98.798 | 2.6 | 393,216 |
| 6 | /layers.2/shrink/MatMul/MatMulAddFusion | Gemm | 3.260 | 97.804 | 2.5 | 393,216 |
| 7 | /layers.11/expand/MatMul/MatMulAddFusion | Gemm | 3.255 | 97.641 | 2.5 | 1,572,864 |
| 8 | /layers.10/expand/MatMul/MatMulAddFusion | Gemm | 3.238 | 97.140 | 2.5 | 1,572,864 |
| 9 | /layers.3/shrink/MatMul/MatMulAddFusion | Gemm | 3.225 | 96.743 | 2.5 | 393,216 |
| 10 | /layers.8/expand/MatMul/MatMulAddFusion | Gemm | 3.223 | 96.682 | 2.5 | 1,572,864 |

## Cumulative attribution

Layers covering 80% of measured layer time: 55 (covered 80.1%).

| Layer | Total ms | % | Cumulative % |
| --- | --- | --- | --- |
| /layers.3/expand/MatMul/MatMulAddFusion | 101.296 | 2.6 | 2.6 |
| /layers.0/shrink/MatMul/MatMulAddFusion | 101.169 | 2.6 | 5.3 |
| /layers.5/expand/MatMul/MatMulAddFusion | 100.447 | 2.6 | 7.9 |
| /layers.5/shrink/MatMul/MatMulAddFusion | 99.191 | 2.6 | 10.4 |
| /layers.9/shrink/MatMul/MatMulAddFusion | 98.798 | 2.6 | 13.0 |
| /layers.2/shrink/MatMul/MatMulAddFusion | 97.804 | 2.5 | 15.5 |
| /layers.11/expand/MatMul/MatMulAddFusion | 97.641 | 2.5 | 18.1 |
| /layers.10/expand/MatMul/MatMulAddFusion | 97.140 | 2.5 | 20.6 |
| /layers.3/shrink/MatMul/MatMulAddFusion | 96.743 | 2.5 | 23.1 |
| /layers.8/expand/MatMul/MatMulAddFusion | 96.682 | 2.5 | 25.6 |
| /layers.2/expand/MatMul/MatMulAddFusion | 96.375 | 2.5 | 28.1 |
| /layers.6/expand/MatMul/MatMulAddFusion | 96.300 | 2.5 | 30.6 |
| /layers.0/expand/MatMul/MatMulAddFusion | 96.026 | 2.5 | 33.1 |
| /layers.1/expand/MatMul/MatMulAddFusion | 95.780 | 2.5 | 35.6 |
| /layers.10/shrink/MatMul/MatMulAddFusion | 95.761 | 2.5 | 38.1 |
| /layers.4/expand/MatMul/MatMulAddFusion | 95.737 | 2.5 | 40.6 |
| /layers.7/expand/MatMul/MatMulAddFusion | 95.685 | 2.5 | 43.0 |
| /layers.9/expand/MatMul/MatMulAddFusion | 95.286 | 2.5 | 45.5 |
| /layers.6/shrink/MatMul/MatMulAddFusion | 95.272 | 2.5 | 48.0 |
| /layers.7/shrink/MatMul/MatMulAddFusion | 95.233 | 2.5 | 50.5 |
| /layers.1/shrink/MatMul/MatMulAddFusion | 95.161 | 2.5 | 52.9 |
| /layers.8/shrink/MatMul/MatMulAddFusion | 94.707 | 2.5 | 55.4 |
| /layers.11/shrink/MatMul/MatMulAddFusion | 94.642 | 2.5 | 57.9 |
| /layers.4/shrink/MatMul/MatMulAddFusion | 94.501 | 2.5 | 60.3 |
| /layers.9/value/MatMul/MatMulAddFusion | 27.170 | 0.7 | 61.0 |
| /layers.10/value/MatMul/MatMulAddFusion | 25.977 | 0.7 | 61.7 |
| /layers.4/output/MatMul/MatMulAddFusion | 25.509 | 0.7 | 62.3 |
| /layers.4/key/MatMul/MatMulAddFusion | 25.069 | 0.7 | 63.0 |
| /layers.9/output/MatMul/MatMulAddFusion | 24.789 | 0.6 | 63.6 |
| /layers.7/key/MatMul/MatMulAddFusion | 24.757 | 0.6 | 64.3 |
| /layers.2/value/MatMul/MatMulAddFusion | 24.756 | 0.6 | 64.9 |
| /layers.10/key/MatMul/MatMulAddFusion | 24.747 | 0.6 | 65.6 |
| /layers.10/output/MatMul/MatMulAddFusion | 24.504 | 0.6 | 66.2 |
| /layers.8/value/MatMul/MatMulAddFusion | 24.489 | 0.6 | 66.8 |
| /layers.1/query/MatMul/MatMulAddFusion | 24.469 | 0.6 | 67.5 |
| /layers.10/query/MatMul/MatMulAddFusion | 24.443 | 0.6 | 68.1 |
| /layers.5/output/MatMul/MatMulAddFusion | 24.420 | 0.6 | 68.7 |
| /layers.2/key/MatMul/MatMulAddFusion | 24.418 | 0.6 | 69.4 |
| /layers.8/output/MatMul/MatMulAddFusion | 24.397 | 0.6 | 70.0 |
| /layers.3/key/MatMul/MatMulAddFusion | 24.339 | 0.6 | 70.6 |
| /layers.8/key/MatMul/MatMulAddFusion | 24.330 | 0.6 | 71.3 |
| /layers.6/value/MatMul/MatMulAddFusion | 24.328 | 0.6 | 71.9 |
| /layers.7/query/MatMul/MatMulAddFusion | 24.328 | 0.6 | 72.5 |
| /layers.0/value/MatMul/MatMulAddFusion | 24.321 | 0.6 | 73.2 |
| /layers.3/query/MatMul/MatMulAddFusion | 24.291 | 0.6 | 73.8 |
| /layers.1/key/MatMul/MatMulAddFusion | 24.289 | 0.6 | 74.4 |
| /layers.1/value/MatMul/MatMulAddFusion | 24.284 | 0.6 | 75.1 |
| /layers.4/query/MatMul/MatMulAddFusion | 24.262 | 0.6 | 75.7 |
| /layers.6/query/MatMul/MatMulAddFusion | 24.254 | 0.6 | 76.3 |
| /layers.3/output/MatMul/MatMulAddFusion | 24.253 | 0.6 | 76.9 |
| /layers.4/value/MatMul/MatMulAddFusion | 24.244 | 0.6 | 77.6 |
| /layers.5/query/MatMul/MatMulAddFusion | 24.236 | 0.6 | 78.2 |
| /layers.0/output/MatMul/MatMulAddFusion | 24.219 | 0.6 | 78.8 |
| /layers.3/value/MatMul/MatMulAddFusion | 24.216 | 0.6 | 79.5 |
| /layers.11/output/MatMul/MatMulAddFusion | 24.216 | 0.6 | 80.1 |

## Memory hotspots (output bytes)

| Layer | Operation | Output bytes | % of output bytes |
| --- | --- | --- | --- |
| /layers.3/expand/MatMul/MatMulAddFusion | Gemm | 1,572,864 | 0.7 |
| /layers.5/expand/MatMul/MatMulAddFusion | Gemm | 1,572,864 | 0.7 |
| /layers.11/expand/MatMul/MatMulAddFusion | Gemm | 1,572,864 | 0.7 |
| /layers.10/expand/MatMul/MatMulAddFusion | Gemm | 1,572,864 | 0.7 |
| /layers.8/expand/MatMul/MatMulAddFusion | Gemm | 1,572,864 | 0.7 |

## Kernel counters (perf stat)

| Event | Value | Unit | Run % | Status |
| --- | --- | --- | --- | --- |
| cycles | 49,565,706,096 | count | 100.00 | measured |
| instructions | 123,218,724,576 | count | 100.00 | measured |
| cache-references | 37,998,539,393 | count | 100.00 | measured |
| cache-misses | 754,127,704 | count | 100.00 | measured |
| page-faults | 5,001 | count | 100.00 | measured |
| context-switches | 2,861 | count | 100.00 | measured |

## CPU and memory time series

| Metric | Value |
| --- | --- |
| Samples | 155 |
| Series duration | 3,900.047 ms |
| RSS start / peak / end | 1,398.242 / 1,417.781 / 1,417.781 MB |
| RSS source | procfs |
| CPU mean / peak / p95 | 99.167% / 100.000% / 100.000% |
| Process CPU mean / peak | 397.944% / 437.100% |

## Hotspot flags

| Check | Measured | Threshold | Flagged |
| --- | --- | --- | --- |
| Cache miss rate | 0.0198 | 0.10 | no |
| IPC | 2.486 | 1.00 | no |
| Latency CV | 0.019 | 0.15 | no |
| NUMA span | ['node0'] | single node | no |
| Threads vs physical cores | 4 / 4 | <= physical cores | no |

## Recommendations

No recommendations triggered.
