# TensorTrace report - onnx/resnet50

**Run ID:** `run-20261224-181230-onnx-resnet50`  
**Generated:** 2026-12-24T18:12:52.372745+00:00

## Environment

| Field | Value |
| --- | --- |
| Run ID | run-20261224-181230-onnx-resnet50 |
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
| Measured at | 2026-12-24T18:12:30.670355+00:00 |
| torch | 2.14.1+cpu |
| onnxruntime | 1.31.0 |
| numpy | 2.4.6 |
| psutil | 7.2.2 |

## Configuration

| Field | Value |
| --- | --- |
| Backend | onnx |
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
| Mean | 52.511 ms |
| Median | 51.882 ms |
| p95 | 57.441 ms |
| Stddev | 1.915 ms |
| Min / max | 51.320 / 60.893 ms |
| Throughput | 19.044 inferences/s |

## Top 10 layers by total latency

| # | Layer | Operation | Mean ms | Total ms | % of total | Output bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | /layer4/layer4.2/conv2/Conv | FusedConv | 1.802 | 54.067 | 3.5 | 100,352 |
| 2 | /layer4/layer4.0/conv2/Conv | FusedConv | 1.646 | 49.384 | 3.2 | 100,352 |
| 3 | /layer3/layer3.0/conv2/Conv | FusedConv | 1.572 | 47.155 | 3.0 | 200,704 |
| 4 | /layer4/layer4.1/conv2/Conv | FusedConv | 1.564 | 46.933 | 3.0 | 100,352 |
| 5 | /conv1/Conv | FusedConv | 1.530 | 45.901 | 2.9 | 3,211,264 |
| 6 | /layer3/layer3.3/conv2/Conv | FusedConv | 1.507 | 45.220 | 2.9 | 200,704 |
| 7 | /layer3/layer3.5/conv2/Conv | FusedConv | 1.486 | 44.590 | 2.8 | 200,704 |
| 8 | /layer3/layer3.2/conv2/Conv | FusedConv | 1.476 | 44.275 | 2.8 | 200,704 |
| 9 | /layer3/layer3.4/conv2/Conv | FusedConv | 1.474 | 44.214 | 2.8 | 200,704 |
| 10 | /layer3/layer3.1/conv2/Conv | FusedConv | 1.472 | 44.174 | 2.8 | 200,704 |

## Cumulative attribution

Layers covering 80% of measured layer time: 36 (covered 80.2%).

| Layer | Total ms | % | Cumulative % |
| --- | --- | --- | --- |
| /layer4/layer4.2/conv2/Conv | 54.067 | 3.5 | 3.5 |
| /layer4/layer4.0/conv2/Conv | 49.384 | 3.2 | 6.6 |
| /layer3/layer3.0/conv2/Conv | 47.155 | 3.0 | 9.6 |
| /layer4/layer4.1/conv2/Conv | 46.933 | 3.0 | 12.6 |
| /conv1/Conv | 45.901 | 2.9 | 15.5 |
| /layer3/layer3.3/conv2/Conv | 45.220 | 2.9 | 18.4 |
| /layer3/layer3.5/conv2/Conv | 44.590 | 2.8 | 21.3 |
| /layer3/layer3.2/conv2/Conv | 44.275 | 2.8 | 24.1 |
| /layer3/layer3.4/conv2/Conv | 44.214 | 2.8 | 26.9 |
| /layer3/layer3.1/conv2/Conv | 44.174 | 2.8 | 29.7 |
| /layer2/layer2.1/conv2/Conv | 42.861 | 2.7 | 32.5 |
| /layer4/layer4.0/downsample/downsample.0/Conv | 42.350 | 2.7 | 35.2 |
| /layer2/layer2.0/conv2/Conv | 41.995 | 2.7 | 37.8 |
| /layer1/layer1.1/conv2/Conv | 41.353 | 2.6 | 40.5 |
| /layer2/layer2.3/conv2/Conv | 40.792 | 2.6 | 43.1 |
| /layer2/layer2.2/conv2/Conv | 40.500 | 2.6 | 45.7 |
| /layer1/layer1.0/conv2/Conv | 40.328 | 2.6 | 48.2 |
| /layer1/layer1.2/conv2/Conv | 40.014 | 2.6 | 50.8 |
| /layer3/layer3.0/downsample/downsample.0/Conv | 37.171 | 2.4 | 53.2 |
| /layer2/layer2.0/downsample/downsample.0/Conv | 36.715 | 2.3 | 55.5 |
| /layer3/layer3.0/conv1/Conv | 35.944 | 2.3 | 57.8 |
| /layer2/layer2.0/conv1/Conv | 35.836 | 2.3 | 60.1 |
| /layer4/layer4.0/conv1/Conv | 35.499 | 2.3 | 62.4 |
| /layer4/layer4.2/conv1/Conv | 23.629 | 1.5 | 63.9 |
| /layer1/layer1.1/conv3/Conv | 23.069 | 1.5 | 65.3 |
| /layer1/layer1.2/conv3/Conv | 22.967 | 1.5 | 66.8 |
| /layer1/layer1.0/conv3/Conv | 22.655 | 1.4 | 68.3 |
| /layer4/layer4.2/conv3/Conv | 22.036 | 1.4 | 69.7 |
| /layer4/layer4.0/conv3/Conv | 21.649 | 1.4 | 71.0 |
| /layer4/layer4.1/conv3/Conv | 20.921 | 1.3 | 72.4 |
| /layer2/layer2.0/conv3/Conv | 20.620 | 1.3 | 73.7 |
| /layer2/layer2.2/conv3/Conv | 20.477 | 1.3 | 75.0 |
| /layer1/layer1.0/downsample/downsample.0/Conv | 20.449 | 1.3 | 76.3 |
| /layer2/layer2.3/conv3/Conv | 20.398 | 1.3 | 77.6 |
| /layer4/layer4.1/conv1/Conv | 20.368 | 1.3 | 78.9 |
| /layer2/layer2.1/conv3/Conv | 20.353 | 1.3 | 80.2 |

## Memory hotspots (output bytes)

| Layer | Operation | Output bytes | % of output bytes |
| --- | --- | --- | --- |
| /conv1/Conv | FusedConv | 3,211,264 | 7.1 |
| /layer1/layer1.1/conv3/Conv | FusedConv | 3,211,264 | 7.1 |
| /layer1/layer1.2/conv3/Conv | FusedConv | 3,211,264 | 7.1 |
| /layer1/layer1.0/conv3/Conv | FusedConv | 3,211,264 | 7.1 |
| /layer1/layer1.0/downsample/downsample.0/Conv | Conv | 3,211,264 | 7.1 |

## Kernel counters (perf stat)

| Event | Value | Unit | Run % | Status |
| --- | --- | --- | --- | --- |
| cycles | 19,987,474,411 | count | 100.00 | measured |
| instructions | 55,251,887,359 | count | 100.00 | measured |
| cache-references | 17,276,540,352 | count | 100.00 | measured |
| cache-misses | 350,578,029 | count | 100.00 | measured |
| page-faults | 1,154 | count | 100.00 | measured |
| context-switches | 1,516 | count | 100.00 | measured |

## CPU and memory time series

| Metric | Value |
| --- | --- |
| Samples | 64 |
| Series duration | 1,577.079 ms |
| RSS start / peak / end | 884.516 / 889.020 / 889.020 MB |
| RSS source | procfs |
| CPU mean / peak / p95 | 98.095% / 100.000% / 100.000% |
| Process CPU mean / peak | 397.570% / 436.300% |

## Hotspot flags

| Check | Measured | Threshold | Flagged |
| --- | --- | --- | --- |
| Cache miss rate | 0.0203 | 0.10 | no |
| IPC | 2.764 | 1.00 | no |
| Latency CV | 0.036 | 0.15 | no |
| NUMA span | ['node0'] | single node | no |
| Threads vs physical cores | 4 / 4 | <= physical cores | no |

## Recommendations

No recommendations triggered.
