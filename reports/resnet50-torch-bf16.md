# TensorTrace report - torch/resnet50

**Run ID:** `run-20261224-181233-torch-resnet50`  
**Generated:** 2026-12-24T18:12:52.582886+00:00

## Environment

| Field | Value |
| --- | --- |
| Run ID | run-20261224-181233-torch-resnet50 |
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
| Measured at | 2026-12-24T18:12:33.843418+00:00 |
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
| bfloat16 kernels | on |
| Seed | 42 |
| Input shape | [1, 3, 224, 224] |
| Parameters | 25,557,032 |

## Latency summary

| Metric | Value |
| --- | --- |
| Iterations | 30 |
| Mean | 36.282 ms |
| Median | 35.330 ms |
| p95 | 42.640 ms |
| Stddev | 2.567 ms |
| Min / max | 34.875 / 47.020 ms |
| Throughput | 27.562 inferences/s |

## Top 10 layers by total latency

| # | Layer | Operation | Mean ms | Total ms | % of total | Output bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | layer4.0.downsample.0 | Conv2d | 1.502 | 45.069 | 4.3 | 401,408 |
| 2 | conv1 | Conv2d | 1.437 | 43.107 | 4.1 | 3,211,264 |
| 3 | layer3.0.downsample.0 | Conv2d | 1.367 | 41.001 | 3.9 | 802,816 |
| 4 | maxpool | MaxPool2d | 1.341 | 40.229 | 3.8 | 802,816 |
| 5 | layer2.0.downsample.0 | Conv2d | 1.331 | 39.917 | 3.8 | 1,605,632 |
| 6 | layer4.0.conv2 | Conv2d | 1.008 | 30.227 | 2.9 | 100,352 |
| 7 | layer4.1.conv2 | Conv2d | 0.986 | 29.587 | 2.8 | 100,352 |
| 8 | layer1.0.conv2 | Conv2d | 0.978 | 29.333 | 2.8 | 802,816 |
| 9 | layer4.2.conv2 | Conv2d | 0.964 | 28.908 | 2.7 | 100,352 |
| 10 | layer1.2.conv2 | Conv2d | 0.936 | 28.093 | 2.7 | 802,816 |

## Cumulative attribution

Layers covering 80% of measured layer time: 40 (covered 80.6%).

| Layer | Total ms | % | Cumulative % |
| --- | --- | --- | --- |
| layer4.0.downsample.0 | 45.069 | 4.3 | 4.3 |
| conv1 | 43.107 | 4.1 | 8.4 |
| layer3.0.downsample.0 | 41.001 | 3.9 | 12.3 |
| maxpool | 40.229 | 3.8 | 16.1 |
| layer2.0.downsample.0 | 39.917 | 3.8 | 19.9 |
| layer4.0.conv2 | 30.227 | 2.9 | 22.7 |
| layer4.1.conv2 | 29.587 | 2.8 | 25.6 |
| layer1.0.conv2 | 29.333 | 2.8 | 28.3 |
| layer4.2.conv2 | 28.908 | 2.7 | 31.1 |
| layer1.2.conv2 | 28.093 | 2.7 | 33.8 |
| layer1.1.conv2 | 26.626 | 2.5 | 36.3 |
| fc | 21.654 | 2.1 | 38.3 |
| layer3.5.conv2 | 19.276 | 1.8 | 40.2 |
| layer1.0.downsample.0 | 18.854 | 1.8 | 42.0 |
| layer1.0.conv3 | 18.780 | 1.8 | 43.7 |
| layer1.1.conv3 | 18.709 | 1.8 | 45.5 |
| layer1.2.conv3 | 18.563 | 1.8 | 47.3 |
| layer3.0.conv2 | 18.505 | 1.8 | 49.0 |
| layer3.2.conv2 | 18.253 | 1.7 | 50.8 |
| layer2.0.conv1 | 17.953 | 1.7 | 52.5 |
| layer3.1.conv2 | 17.793 | 1.7 | 54.2 |
| layer3.3.conv2 | 17.744 | 1.7 | 55.8 |
| layer3.4.conv2 | 17.430 | 1.7 | 57.5 |
| layer2.0.conv2 | 16.572 | 1.6 | 59.1 |
| layer4.0.conv1 | 15.825 | 1.5 | 60.6 |
| layer1.1.conv1 | 15.421 | 1.5 | 62.0 |
| layer2.2.conv3 | 15.312 | 1.5 | 63.5 |
| layer2.0.conv3 | 15.311 | 1.5 | 64.9 |
| layer1.2.conv1 | 15.181 | 1.4 | 66.4 |
| layer2.1.conv2 | 15.178 | 1.4 | 67.8 |
| layer2.2.conv2 | 15.159 | 1.4 | 69.3 |
| layer2.3.conv2 | 15.106 | 1.4 | 70.7 |
| layer2.3.conv3 | 14.795 | 1.4 | 72.1 |
| layer2.1.conv3 | 14.647 | 1.4 | 73.5 |
| layer3.0.conv1 | 14.592 | 1.4 | 74.9 |
| layer4.2.conv3 | 12.260 | 1.2 | 76.0 |
| layer4.1.conv3 | 12.128 | 1.2 | 77.2 |
| layer4.1.conv1 | 12.118 | 1.2 | 78.3 |
| layer4.2.conv1 | 11.897 | 1.1 | 79.5 |
| layer3.5.conv3 | 11.348 | 1.1 | 80.6 |

## Memory hotspots (output bytes)

| Layer | Operation | Output bytes | % of output bytes |
| --- | --- | --- | --- |
| conv1 | Conv2d | 3,211,264 | 3.1 |
| layer1.0.downsample.0 | Conv2d | 3,211,264 | 3.1 |
| layer1.0.conv3 | Conv2d | 3,211,264 | 3.1 |
| layer1.1.conv3 | Conv2d | 3,211,264 | 3.1 |
| layer1.2.conv3 | Conv2d | 3,211,264 | 3.1 |

## Kernel counters (perf stat)

| Event | Value | Unit | Run % | Status |
| --- | --- | --- | --- | --- |
| cycles | 13,573,719,196 | count | 100.00 | measured |
| instructions | 43,098,829,741 | count | 100.00 | measured |
| cache-references | 12,341,740,528 | count | 100.00 | measured |
| cache-misses | 672,841,264 | count | 100.00 | measured |
| page-faults | 95 | count | 100.00 | measured |
| context-switches | 1,306 | count | 100.00 | measured |

## CPU and memory time series

| Metric | Value |
| --- | --- |
| Samples | 44 |
| Series duration | 1,089.318 ms |
| RSS start / peak / end | 517.738 / 517.789 / 513.852 MB |
| RSS source | procfs |
| CPU mean / peak / p95 | 95.963% / 100.000% / 100.000% |
| Process CPU mean / peak | 391.988% / 435.900% |

## Hotspot flags

| Check | Measured | Threshold | Flagged |
| --- | --- | --- | --- |
| Cache miss rate | 0.0545 | 0.10 | no |
| IPC | 3.175 | 1.00 | no |
| Latency CV | 0.071 | 0.15 | no |
| NUMA span | ['node0'] | single node | no |
| Threads vs physical cores | 4 / 4 | <= physical cores | no |

## Recommendations

No recommendations triggered.
