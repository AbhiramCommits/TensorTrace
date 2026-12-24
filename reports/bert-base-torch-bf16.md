# TensorTrace report - torch/bert-base

**Run ID:** `run-20261224-181251-torch-bert-base`  
**Generated:** 2026-12-24T18:12:52.652236+00:00

## Environment

| Field | Value |
| --- | --- |
| Run ID | run-20261224-181251-torch-bert-base |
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
| Measured at | 2026-12-24T18:12:51.946784+00:00 |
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
| bfloat16 kernels | on |
| Seed | 42 |
| Input shape | [1, 128] |
| Parameters | 109,480,704 |

## Latency summary

| Metric | Value |
| --- | --- |
| Iterations | 30 |
| Mean | 51.818 ms |
| Median | 50.366 ms |
| p95 | 57.559 ms |
| Stddev | 3.477 ms |
| Min / max | 49.594 / 67.143 ms |
| Throughput | 19.298 inferences/s |

## Top 10 layers by total latency

| # | Layer | Operation | Mean ms | Total ms | % of total | Output bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | layers.3.expand | Linear | 1.161 | 34.825 | 2.6 | 1,572,864 |
| 2 | layers.0.expand | Linear | 1.126 | 33.781 | 2.5 | 1,572,864 |
| 3 | layers.3.shrink | Linear | 1.117 | 33.510 | 2.5 | 393,216 |
| 4 | layers.2.expand | Linear | 1.107 | 33.198 | 2.5 | 1,572,864 |
| 5 | layers.8.shrink | Linear | 1.105 | 33.144 | 2.5 | 393,216 |
| 6 | layers.5.expand | Linear | 1.095 | 32.862 | 2.4 | 1,572,864 |
| 7 | layers.4.expand | Linear | 1.094 | 32.824 | 2.4 | 1,572,864 |
| 8 | layers.8.expand | Linear | 1.088 | 32.636 | 2.4 | 1,572,864 |
| 9 | layers.0.shrink | Linear | 1.084 | 32.507 | 2.4 | 393,216 |
| 10 | layers.9.expand | Linear | 1.083 | 32.483 | 2.4 | 1,572,864 |

## Cumulative attribution

Layers covering 80% of measured layer time: 57 (covered 80.6%).

| Layer | Total ms | % | Cumulative % |
| --- | --- | --- | --- |
| layers.3.expand | 34.825 | 2.6 | 2.6 |
| layers.0.expand | 33.781 | 2.5 | 5.1 |
| layers.3.shrink | 33.510 | 2.5 | 7.6 |
| layers.2.expand | 33.198 | 2.5 | 10.0 |
| layers.8.shrink | 33.144 | 2.5 | 12.5 |
| layers.5.expand | 32.862 | 2.4 | 14.9 |
| layers.4.expand | 32.824 | 2.4 | 17.3 |
| layers.8.expand | 32.636 | 2.4 | 19.7 |
| layers.0.shrink | 32.507 | 2.4 | 22.1 |
| layers.9.expand | 32.483 | 2.4 | 24.5 |
| layers.7.expand | 32.349 | 2.4 | 26.9 |
| layers.11.expand | 32.324 | 2.4 | 29.3 |
| layers.1.expand | 32.180 | 2.4 | 31.7 |
| layers.10.expand | 32.066 | 2.4 | 34.1 |
| layers.1.shrink | 32.054 | 2.4 | 36.4 |
| layers.2.shrink | 31.971 | 2.4 | 38.8 |
| layers.6.expand | 31.968 | 2.4 | 41.2 |
| layers.4.shrink | 31.744 | 2.3 | 43.5 |
| layers.10.shrink | 31.413 | 2.3 | 45.8 |
| layers.5.shrink | 30.956 | 2.3 | 48.1 |
| layers.11.shrink | 30.822 | 2.3 | 50.4 |
| layers.9.shrink | 30.795 | 2.3 | 52.7 |
| layers.6.shrink | 30.753 | 2.3 | 55.0 |
| layers.7.shrink | 30.404 | 2.2 | 57.2 |
| layers.9.query | 10.820 | 0.8 | 58.0 |
| layers.4.query | 10.219 | 0.8 | 58.8 |
| layers.8.act | 10.182 | 0.8 | 59.5 |
| layers.3.query | 10.120 | 0.7 | 60.3 |
| layers.3.output | 10.104 | 0.7 | 61.0 |
| layers.2.output | 9.998 | 0.7 | 61.8 |
| layers.2.query | 9.986 | 0.7 | 62.5 |
| layers.3.act | 9.852 | 0.7 | 63.2 |
| layers.4.act | 9.832 | 0.7 | 64.0 |
| layers.1.act | 9.831 | 0.7 | 64.7 |
| layers.9.key | 9.688 | 0.7 | 65.4 |
| layers.0.output | 9.686 | 0.7 | 66.1 |
| layers.2.act | 9.676 | 0.7 | 66.8 |
| layers.5.query | 9.584 | 0.7 | 67.5 |
| layers.0.act | 9.529 | 0.7 | 68.2 |
| layers.3.key | 9.521 | 0.7 | 69.0 |
| layers.0.query | 9.492 | 0.7 | 69.7 |
| layers.3.value | 9.463 | 0.7 | 70.4 |
| layers.2.key | 9.429 | 0.7 | 71.0 |
| layers.9.value | 9.399 | 0.7 | 71.7 |
| layers.6.query | 9.392 | 0.7 | 72.4 |
| layers.6.output | 9.297 | 0.7 | 73.1 |
| layers.6.act | 9.290 | 0.7 | 73.8 |
| layers.9.output | 9.278 | 0.7 | 74.5 |
| layers.10.act | 9.256 | 0.7 | 75.2 |
| layers.10.query | 9.233 | 0.7 | 75.9 |
| layers.4.key | 9.212 | 0.7 | 76.5 |
| layers.11.query | 9.200 | 0.7 | 77.2 |
| layers.11.act | 9.188 | 0.7 | 77.9 |
| layers.1.query | 9.183 | 0.7 | 78.6 |
| layers.7.query | 9.173 | 0.7 | 79.3 |
| layers.8.query | 9.155 | 0.7 | 79.9 |
| layers.11.key | 9.071 | 0.7 | 80.6 |

## Memory hotspots (output bytes)

| Layer | Operation | Output bytes | % of output bytes |
| --- | --- | --- | --- |
| layers.3.expand | Linear | 1,572,864 | 2.2 |
| layers.0.expand | Linear | 1,572,864 | 2.2 |
| layers.2.expand | Linear | 1,572,864 | 2.2 |
| layers.5.expand | Linear | 1,572,864 | 2.2 |
| layers.4.expand | Linear | 1,572,864 | 2.2 |

## Kernel counters (perf stat)

| Event | Value | Unit | Run % | Status |
| --- | --- | --- | --- | --- |
| cycles | 19,324,090,900 | count | 100.00 | measured |
| instructions | 58,392,983,757 | count | 100.00 | measured |
| cache-references | 16,564,837,161 | count | 100.00 | measured |
| cache-misses | 656,379,556 | count | 100.00 | measured |
| page-faults | 14 | count | 100.00 | measured |
| context-switches | 1,409 | count | 100.00 | measured |

## CPU and memory time series

| Metric | Value |
| --- | --- |
| Samples | 63 |
| Series duration | 1,555.595 ms |
| RSS start / peak / end | 762.035 / 762.156 / 762.156 MB |
| RSS source | procfs |
| CPU mean / peak / p95 | 96.684% / 100.000% / 100.000% |
| Process CPU mean / peak | 389.562% / 463.800% |

## Hotspot flags

| Check | Measured | Threshold | Flagged |
| --- | --- | --- | --- |
| Cache miss rate | 0.0396 | 0.10 | no |
| IPC | 3.022 | 1.00 | no |
| Latency CV | 0.067 | 0.15 | no |
| NUMA span | ['node0'] | single node | no |
| Threads vs physical cores | 4 / 4 | <= physical cores | no |

## Recommendations

No recommendations triggered.
