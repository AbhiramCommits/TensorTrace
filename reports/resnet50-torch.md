# TensorTrace report - torch/resnet50

**Run ID:** `run-20261224-181227-torch-resnet50`  
**Generated:** 2026-12-24T18:12:52.302849+00:00

## Environment

| Field | Value |
| --- | --- |
| Run ID | run-20261224-181227-torch-resnet50 |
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
| Measured at | 2026-12-24T18:12:27.713880+00:00 |
| torch | 2.14.1+cpu |
| onnxruntime | 1.31.0 |
| numpy | 2.4.6 |
| psutil | 7.2.2 |

## Configuration

| Field | Value |
| --- | --- |
| Backend | torch |
| Model | resnet50 |
| Batch size | 1 |
| Iterations | 30 |
| Warmup iterations | 5 |
| Threads requested | 0 |
| Threads effective | 4 |
| bfloat16 kernels | off |
| Seed | 42 |
| Input shape | [1, 3, 224, 224] |
| Parameters | 25,557,032 |

## Latency summary

| Metric | Value |
| --- | --- |
| Iterations | 30 |
| Mean | 59.779 ms |
| Median | 58.760 ms |
| p95 | 64.956 ms |
| Stddev | 2.442 ms |
| Min / max | 57.963 / 67.573 ms |
| Throughput | 16.728 inferences/s |

## Top 10 layers by total latency

| # | Layer | Operation | Mean ms | Total ms | % of total | Output bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | conv1 | Conv2d | 1.810 | 54.291 | 3.1 | 3,211,264 |
| 2 | layer4.0.conv2 | Conv2d | 1.688 | 50.626 | 2.9 | 100,352 |
| 3 | layer4.1.conv2 | Conv2d | 1.636 | 49.072 | 2.8 | 100,352 |
| 4 | layer2.0.conv2 | Conv2d | 1.580 | 47.406 | 2.7 | 401,408 |
| 5 | layer4.2.conv2 | Conv2d | 1.559 | 46.759 | 2.7 | 100,352 |
| 6 | layer2.3.conv2 | Conv2d | 1.525 | 45.749 | 2.6 | 401,408 |
| 7 | layer4.0.downsample.0 | Conv2d | 1.506 | 45.192 | 2.6 | 401,408 |
| 8 | layer2.1.conv2 | Conv2d | 1.460 | 43.792 | 2.5 | 401,408 |
| 9 | layer2.2.conv2 | Conv2d | 1.453 | 43.585 | 2.5 | 401,408 |
| 10 | layer3.3.conv2 | Conv2d | 1.405 | 42.165 | 2.4 | 200,704 |

## Cumulative attribution

Layers covering 80% of measured layer time: 41 (covered 80.9%).

| Layer | Total ms | % | Cumulative % |
| --- | --- | --- | --- |
| conv1 | 54.291 | 3.1 | 3.1 |
| layer4.0.conv2 | 50.626 | 2.9 | 6.0 |
| layer4.1.conv2 | 49.072 | 2.8 | 8.8 |
| layer2.0.conv2 | 47.406 | 2.7 | 11.5 |
| layer4.2.conv2 | 46.759 | 2.7 | 14.1 |
| layer2.3.conv2 | 45.749 | 2.6 | 16.7 |
| layer4.0.downsample.0 | 45.192 | 2.6 | 19.3 |
| layer2.1.conv2 | 43.792 | 2.5 | 21.8 |
| layer2.2.conv2 | 43.585 | 2.5 | 24.3 |
| layer3.3.conv2 | 42.165 | 2.4 | 26.7 |
| maxpool | 41.689 | 2.4 | 29.0 |
| layer3.0.conv2 | 41.323 | 2.4 | 31.4 |
| layer3.4.conv2 | 41.091 | 2.3 | 33.7 |
| layer3.1.conv2 | 40.930 | 2.3 | 36.1 |
| layer1.0.conv2 | 40.725 | 2.3 | 38.4 |
| layer3.0.downsample.0 | 40.673 | 2.3 | 40.7 |
| layer3.2.conv2 | 40.606 | 2.3 | 43.0 |
| layer3.5.conv2 | 40.501 | 2.3 | 45.3 |
| layer2.0.downsample.0 | 40.308 | 2.3 | 47.6 |
| layer1.1.conv2 | 39.913 | 2.3 | 49.9 |
| layer1.2.conv2 | 39.310 | 2.2 | 52.1 |
| layer3.0.conv1 | 39.108 | 2.2 | 54.3 |
| layer2.0.conv1 | 39.048 | 2.2 | 56.5 |
| layer4.0.conv1 | 36.207 | 2.1 | 58.6 |
| layer1.0.downsample.0 | 27.329 | 1.6 | 60.2 |
| layer1.1.conv3 | 26.450 | 1.5 | 61.7 |
| layer1.0.conv3 | 26.315 | 1.5 | 63.2 |
| layer1.2.conv3 | 26.295 | 1.5 | 64.7 |
| layer2.3.conv3 | 23.282 | 1.3 | 66.0 |
| layer2.2.conv3 | 22.933 | 1.3 | 67.3 |
| layer4.1.conv3 | 22.464 | 1.3 | 68.6 |
| layer4.1.conv1 | 22.209 | 1.3 | 69.8 |
| layer4.0.conv3 | 22.124 | 1.3 | 71.1 |
| layer2.0.conv3 | 21.935 | 1.2 | 72.3 |
| layer4.2.conv3 | 21.843 | 1.2 | 73.6 |
| layer2.3.conv1 | 21.659 | 1.2 | 74.8 |
| layer1.2.conv1 | 21.633 | 1.2 | 76.0 |
| layer1.1.conv1 | 21.626 | 1.2 | 77.3 |
| layer4.2.conv1 | 21.512 | 1.2 | 78.5 |
| layer2.1.conv3 | 21.297 | 1.2 | 79.7 |
| layer3.5.conv3 | 21.120 | 1.2 | 80.9 |

## Memory hotspots (output bytes)

| Layer | Operation | Output bytes | % of output bytes |
| --- | --- | --- | --- |
| conv1 | Conv2d | 3,211,264 | 3.1 |
| layer1.0.downsample.0 | Conv2d | 3,211,264 | 3.1 |
| layer1.1.conv3 | Conv2d | 3,211,264 | 3.1 |
| layer1.0.conv3 | Conv2d | 3,211,264 | 3.1 |
| layer1.2.conv3 | Conv2d | 3,211,264 | 3.1 |

## Kernel counters (perf stat)

| Event | Value | Unit | Run % | Status |
| --- | --- | --- | --- | --- |
| cycles | 22,256,734,176 | count | 100.00 | measured |
| instructions | 68,509,873,478 | count | 100.00 | measured |
| cache-references | 15,428,145,784 | count | 100.00 | measured |
| cache-misses | 796,144,326 | count | 100.00 | measured |
| page-faults | 5,971 | count | 100.00 | measured |
| context-switches | 1,541 | count | 100.00 | measured |

## CPU and memory time series

| Metric | Value |
| --- | --- |
| Samples | 72 |
| Series duration | 1,794.463 ms |
| RSS start / peak / end | 507.969 / 516.809 / 512.875 MB |
| RSS source | procfs |
| CPU mean / peak / p95 | 96.286% / 100.000% / 100.000% |
| Process CPU mean / peak | 388.417% / 436.200% |

## Hotspot flags

| Check | Measured | Threshold | Flagged |
| --- | --- | --- | --- |
| Cache miss rate | 0.0516 | 0.10 | no |
| IPC | 3.078 | 1.00 | no |
| Latency CV | 0.041 | 0.15 | no |
| NUMA span | ['node0'] | single node | no |
| Threads vs physical cores | 4 / 4 | <= physical cores | no |

## Recommendations

1. **[INFO] ENABLE_BF16** - The CPU has bfloat16 matrix instructions that this run did not use. Try --bf16, and check the model's accuracy, because the outputs change.
   - Evidence: bf16 in /proc/cpuinfo; 94.1% of layer time is convolution and matrix multiplication
