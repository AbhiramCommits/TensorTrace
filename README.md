# TensorTrace

TensorTrace is a command-line profiler for running neural networks on Linux CPUs, with PyTorch or ONNX Runtime. It
times every layer and records what the kernel saw during exactly the same iterations: hardware counters, memory, CPU
use and the machine's layout. It writes a report with suggestions, and compares two runs.

Measured on GitHub's `ubuntu-24.04-arm` machine: Arm Neoverse-V3, 4 CPUs, Linux 7.0.0-1020-azure.

![CI](https://github.com/AbhiramCommits/TensorTrace/actions/workflows/ci.yml/badge.svg)

## A speedup it found

TensorTrace reported that the CPU has bfloat16 matrix instructions and that PyTorch, which spends over 90% of the layer
time in matrix work, was not using them (`ENABLE_BF16` in the [report](reports/bert-base-torch.md)). With `--bf16`,
BERT-base runs 2.7x faster and ResNet-50 1.7x.

Median latency for one input, and in brackets the number of cores kept busy
([`reports/tuning.json`](reports/tuning.json), three runs per setting):

| setting | ResNet-50, PyTorch | ResNet-50, ONNX Runtime | BERT-base, PyTorch | BERT-base, ONNX Runtime |
|---|---:|---:|---:|---:|
| 1 thread | 198 ms (1.0) | 182 ms (1.0) | 521 ms (1.0) | 493 ms (1.0) |
| 2 threads | 110 ms (2.0) | 95 ms (2.0) | 259 ms (2.0) | 249 ms (2.0) |
| 4 threads, the default | 59 ms (3.9) | 52 ms (4.0) | 133 ms (3.9) | 130 ms (4.0) |
| 8 threads | 78 ms (3.2) | 167 ms (4.0) | 154 ms (3.6) | 411 ms (4.0) |
| keep freed memory | 59 ms (3.9) | 51 ms (4.0) | 133 ms (3.9) | 130 ms (4.0) |
| huge pages | 59 ms (3.9) | 52 ms (4.0) | 133 ms (4.0) | 130 ms (4.0) |
| **bfloat16** | 36 ms (3.9) | n/a | 50 ms (3.9) | n/a |

bfloat16 rounds the inputs of matrix products, so the outputs change. A trained ResNet-50 classified
850 of 1,000 Imagenette photos correctly without it and 850 with it; 4 predictions changed
([`reports/bf16_accuracy.json`](reports/bf16_accuracy.json)). BERT's accuracy was not checked. The corresponding option
of ONNX Runtime 1.31 changed neither its speed nor its outputs.

More threads than CPUs made every model slower. Keeping freed memory and huge pages made no real difference.

## Are the numbers right?

`scripts/validate.py` compares TensorTrace with other sources, 30 iterations each
([`reports/validation.json`](reports/validation.json)).

**Layer times** in ms per run, against `torch.profiler`:

| model | layer type | layers | TensorTrace | torch.profiler | ratio |
|---|---|---:|---:|---:|---:|
| resnet50 | Conv2d | 53 | 53.62 | 53.27 | 1.01 |
| resnet50 | BatchNorm2d | 53 | 1.37 | 1.11 | 1.23 |
| resnet50 | MaxPool2d | 1 | 1.32 | 1.31 | 1.01 |
| resnet50 | Linear | 1 | 0.68 | 0.68 | 1.01 |
| resnet50 | ReLU | 49 | 0.52 | 0.41 | 1.26 |
| resnet50 | AdaptiveAvgPool2d | 1 | 0.06 | 0.04 | 1.53 |
| bert-base | Linear | 73 | 123.58 | 122.37 | 1.01 |
| bert-base | GELU | 12 | 3.67 | 3.56 | 1.03 |
| bert-base | LayerNorm | 25 | 0.77 | 0.59 | 1.31 |
| bert-base | Embedding | 2 | 0.07 | 0.05 | 1.41 |

Large layers agree. The hooks add a few microseconds per call, so layers that take only microseconds are overstated.

**Counters** against plain `perf stat` around whole processes, as a ratio:

| event | ResNet-50 | BERT-base |
|---|---:|---:|
| cycles | 1.03 | 1.01 |
| instructions | 1.04 | 1.02 |
| cache-references | 1.03 | 1.02 |
| cache-misses | 1.00 | 1.00 |
| page-faults | 1.31 | 3.05 |
| context-switches | 1.57 | 1.04 |

Page faults and context switches are few and vary from run to run; do not rely on small differences in them.

**Operator times** equal the totals in ONNX Runtime's own trace, and cover 99.5% and 98.9% of the measured time.
**Memory** equals `VmRSS` in `/proc/<pid>/status` as another process reads it (median difference 0.0 MB, 95% within
3.9 MB, over 250 samples).

**Overhead** of TensorTrace itself:

| model | latency without it | layer hooks | sampler | sampler and perf | everything |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 57.7 ms | 1.4% | 0.8% | 1.0% | 2.7% |
| BERT-base | 131.6 ms | 0.4% | 0.9% | 1.0% | 1.4% |
| small MLP | 0.075 ms | 15.7% | 0.3% | -0.2% | 17.0% |

It is unsuitable for models that take microseconds.

## Validated and not validated

- Validated: the comparisons above, and 93 tests, including parsers run on files copied from a real machine.
- Not validated: machines with several NUMA nodes and x86 counters. GitHub's x86 machines do not expose them, so there only
  software events are counted. The NUMA rules are tested with made-up files.
- On macOS it runs without counters and `/proc`, and the report says so.

## How to run

```bash
pip install -r requirements.txt -e .          # Python 3.11 or 3.12
sudo sysctl -w kernel.perf_event_paranoid=1   # lets perf count your own processes

tensortrace sysinfo
tensortrace run --backend both --model bert-base --iters 30 --out out     # or resnet50, resnet18, mlp
tensortrace report out/run-*-torch-bert-base.json                         # Markdown and HTML
tensortrace compare before.json after.json    # exit code 1 if the mean is over 10% slower

pytest -q
python scripts/validate.py                    # needs perf
python scripts/tune.py
```

## Limitations

- Models have random weights, except in the accuracy check. BERT-base is a plain encoder of the published size with
  128 tokens and no padding.
- On Arm, `cache-references` and `cache-misses` are accesses and refills of the first-level cache, not of the last level.
  The report's thresholds for miss rate and instructions per cycle are rules of thumb.
- ONNX Runtime's tracing is always on, so its latencies include it.
- `perf` counts the main process and all its threads, including PyTorch's waiting threads.
- GitHub gives out different CPUs (Neoverse N2 or V3), so a new run can differ from these numbers by a quarter.

## What I learned

- `torch.set_num_threads(1)` does not give one thread on Arm. BERT "with one thread" kept 2.8 cores busy and took 190 ms;
  with `OMP_NUM_THREADS=1` as well it took 534 ms
  ([`reports/thread_settings.txt`](reports/thread_settings.txt)). My profiler had mislabelled those runs until I recorded
  how many cores were busy.
- A profiler has to watch the process that does the work. Mine ran the model in a child process under `perf` and sampled
  the idle parent.
- The mean of samples is not the mean over time. One sample taken after a millisecond pushed a 100% CPU average to 134%.
- A high instruction rate can mean waiting. With 8 threads on 4 CPUs, ONNX Runtime executed more instructions per cycle
  and was over three times slower.

MIT license.
