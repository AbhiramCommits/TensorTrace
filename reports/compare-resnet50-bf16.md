# TensorTrace regression comparison

**Baseline:** `run-20261224-181227-torch-resnet50` (torch/resnet50, threads=4)  
**Candidate:** `run-20261224-181233-torch-resnet50` (torch/resnet50, threads=4)  
**Mean-latency threshold:** 10.0%

| Metric | Baseline | Candidate | Delta | % Change | Status |
| --- | --- | --- | --- | --- | --- |
| mean_latency_ms | 59.779 | 36.282 | -23.498 | -39.31% | improvement |
| median_latency_ms | 58.760 | 35.330 | -23.430 | -39.87% | improvement |
| p95_latency_ms | 64.956 | 42.640 | -22.317 | -34.36% | improvement |
| throughput_ips | 16.728 | 27.562 | 10.834 | 64.76% | improvement |
| peak_rss_mb | 516.809 | 517.789 | 0.980 | 0.19% | unchanged |
| cache_miss_rate | 0.052 | 0.055 | 0.003 | 5.65% | unchanged |
| ipc | 3.078 | 3.175 | 0.097 | 3.15% | unchanged |

**Result: PASS** - no mean-latency regression beyond the threshold.

