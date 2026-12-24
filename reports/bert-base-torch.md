# TensorTrace report - torch/bert-base

**Run ID:** `run-20261224-181240-torch-bert-base`  
**Generated:** 2026-12-24T18:12:52.441958+00:00

## Environment

| Field | Value |
| --- | --- |
| Run ID | run-20261224-181240-torch-bert-base |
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
| Measured at | 2026-12-24T18:12:40.911579+00:00 |
| torch | 2.14.1+cpu |
| onnxruntime | 1.31.0 |
| numpy | 2.4.6 |
| psutil | 7.2.2 |

## Configuration

| Field | Value |
| --- | --- |
| Backend | torch |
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
| Mean | 136.399 ms |
| Median | 134.039 ms |
| p95 | 144.175 ms |
| Stddev | 4.149 ms |
| Min / max | 132.227 / 146.719 ms |
| Throughput | 7.331 inferences/s |

## Top 10 layers by total latency

| # | Layer | Operation | Mean ms | Total ms | % of total | Output bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | layers.3.expand | Linear | 3.606 | 108.189 | 2.8 | 1,572,864 |
| 2 | layers.6.expand | Linear | 3.566 | 106.991 | 2.8 | 1,572,864 |
| 3 | layers.8.expand | Linear | 3.515 | 105.462 | 2.7 | 1,572,864 |
| 4 | layers.4.expand | Linear | 3.481 | 104.432 | 2.7 | 1,572,864 |
| 5 | layers.4.shrink | Linear | 3.472 | 104.158 | 2.7 | 393,216 |
| 6 | layers.7.expand | Linear | 3.460 | 103.810 | 2.7 | 1,572,864 |
| 7 | layers.1.expand | Linear | 3.421 | 102.638 | 2.7 | 1,572,864 |
| 8 | layers.3.shrink | Linear | 3.403 | 102.101 | 2.6 | 393,216 |
| 9 | layers.2.expand | Linear | 3.403 | 102.083 | 2.6 | 1,572,864 |
| 10 | layers.0.expand | Linear | 3.401 | 102.029 | 2.6 | 1,572,864 |

## Cumulative attribution

Layers covering 80% of measured layer time: 48 (covered 80.6%).

| Layer | Total ms | % | Cumulative % |
| --- | --- | --- | --- |
| layers.3.expand | 108.189 | 2.8 | 2.8 |
| layers.6.expand | 106.991 | 2.8 | 5.6 |
| layers.8.expand | 105.462 | 2.7 | 8.3 |
| layers.4.expand | 104.432 | 2.7 | 11.0 |
| layers.4.shrink | 104.158 | 2.7 | 13.7 |
| layers.7.expand | 103.810 | 2.7 | 16.4 |
| layers.1.expand | 102.638 | 2.7 | 19.1 |
| layers.3.shrink | 102.101 | 2.6 | 21.7 |
| layers.2.expand | 102.083 | 2.6 | 24.4 |
| layers.0.expand | 102.029 | 2.6 | 27.0 |
| layers.2.shrink | 101.961 | 2.6 | 29.7 |
| layers.11.expand | 101.951 | 2.6 | 32.3 |
| layers.0.shrink | 101.836 | 2.6 | 35.0 |
| layers.9.shrink | 101.835 | 2.6 | 37.6 |
| layers.5.expand | 101.820 | 2.6 | 40.2 |
| layers.5.shrink | 101.802 | 2.6 | 42.9 |
| layers.9.expand | 101.736 | 2.6 | 45.5 |
| layers.7.shrink | 101.525 | 2.6 | 48.1 |
| layers.1.shrink | 101.455 | 2.6 | 50.8 |
| layers.10.shrink | 101.352 | 2.6 | 53.4 |
| layers.8.shrink | 101.338 | 2.6 | 56.0 |
| layers.11.shrink | 101.294 | 2.6 | 58.7 |
| layers.10.expand | 101.189 | 2.6 | 61.3 |
| layers.6.shrink | 100.628 | 2.6 | 63.9 |
| layers.4.query | 28.055 | 0.7 | 64.6 |
| layers.4.key | 27.906 | 0.7 | 65.3 |
| layers.1.query | 27.221 | 0.7 | 66.1 |
| layers.8.value | 27.159 | 0.7 | 66.8 |
| layers.3.query | 27.132 | 0.7 | 67.5 |
| layers.4.value | 27.116 | 0.7 | 68.2 |
| layers.1.key | 27.099 | 0.7 | 68.9 |
| layers.8.query | 27.021 | 0.7 | 69.6 |
| layers.4.output | 26.939 | 0.7 | 70.3 |
| layers.9.query | 26.917 | 0.7 | 71.0 |
| layers.8.output | 26.904 | 0.7 | 71.7 |
| layers.6.output | 26.758 | 0.7 | 72.4 |
| layers.3.output | 26.741 | 0.7 | 73.1 |
| layers.1.value | 26.663 | 0.7 | 73.7 |
| layers.2.output | 26.540 | 0.7 | 74.4 |
| layers.8.key | 26.434 | 0.7 | 75.1 |
| layers.9.value | 26.426 | 0.7 | 75.8 |
| layers.7.output | 26.349 | 0.7 | 76.5 |
| layers.6.value | 26.306 | 0.7 | 77.2 |
| layers.2.query | 26.279 | 0.7 | 77.9 |
| layers.6.query | 26.211 | 0.7 | 78.5 |
| layers.10.query | 26.202 | 0.7 | 79.2 |
| layers.10.value | 26.098 | 0.7 | 79.9 |
| layers.5.query | 26.018 | 0.7 | 80.6 |

## Memory hotspots (output bytes)

| Layer | Operation | Output bytes | % of output bytes |
| --- | --- | --- | --- |
| layers.3.expand | Linear | 1,572,864 | 2.2 |
| layers.6.expand | Linear | 1,572,864 | 2.2 |
| layers.8.expand | Linear | 1,572,864 | 2.2 |
| layers.4.expand | Linear | 1,572,864 | 2.2 |
| layers.7.expand | Linear | 1,572,864 | 2.2 |

## Kernel counters (perf stat)

| Event | Value | Unit | Run % | Status |
| --- | --- | --- | --- | --- |
| cycles | 51,076,986,562 | count | 100.00 | measured |
| instructions | 147,817,833,168 | count | 100.00 | measured |
| cache-references | 31,040,067,418 | count | 100.00 | measured |
| cache-misses | 1,107,649,868 | count | 100.00 | measured |
| page-faults | 4,978 | count | 100.00 | measured |
| context-switches | 2,977 | count | 100.00 | measured |

## CPU and memory time series

| Metric | Value |
| --- | --- |
| Samples | 163 |
| Series duration | 4,092.642 ms |
| RSS start / peak / end | 766.336 / 766.336 / 765.016 MB |
| RSS source | procfs |
| CPU mean / peak / p95 | 97.783% / 100.000% / 100.000% |
| Process CPU mean / peak | 391.190% / 437.200% |

## Hotspot flags

| Check | Measured | Threshold | Flagged |
| --- | --- | --- | --- |
| Cache miss rate | 0.0357 | 0.10 | no |
| IPC | 2.894 | 1.00 | no |
| Latency CV | 0.030 | 0.15 | no |
| NUMA span | ['node0'] | single node | no |
| Threads vs physical cores | 4 / 4 | <= physical cores | no |

## Recommendations

1. **[INFO] ENABLE_BF16** - The CPU has bfloat16 matrix instructions that this run did not use. Try --bf16, and check the model's accuracy, because the outputs change.
   - Evidence: bf16 in /proc/cpuinfo; 96.5% of layer time is convolution and matrix multiplication
