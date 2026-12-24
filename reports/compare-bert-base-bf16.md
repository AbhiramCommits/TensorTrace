# TensorTrace regression comparison

**Baseline:** `run-20261224-181240-torch-bert-base` (torch/bert-base, threads=4)  
**Candidate:** `run-20261224-181251-torch-bert-base` (torch/bert-base, threads=4)  
**Mean-latency threshold:** 10.0%

| Metric | Baseline | Candidate | Delta | % Change | Status |
| --- | --- | --- | --- | --- | --- |
| mean_latency_ms | 136.399 | 51.818 | -84.581 | -62.01% | improvement |
| median_latency_ms | 134.039 | 50.366 | -83.674 | -62.42% | improvement |
| p95_latency_ms | 144.175 | 57.559 | -86.617 | -60.08% | improvement |
| throughput_ips | 7.331 | 19.298 | 11.967 | 163.23% | improvement |
| peak_rss_mb | 766.336 | 762.156 | -4.180 | -0.55% | unchanged |
| cache_miss_rate | 0.036 | 0.040 | 0.004 | 11.04% | regression |
| ipc | 2.894 | 3.022 | 0.128 | 4.41% | unchanged |

**Result: PASS** - no mean-latency regression beyond the threshold.

