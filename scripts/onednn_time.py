#!/usr/bin/env python3
"""Where oneDNN, PyTorch's CPU library, spends its time in BERT with 1 and with 4 threads."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/onednn_bert.json"))
    args = parser.parse_args()
    report = {}
    for threads in (1, 4):
        with tempfile.TemporaryDirectory() as scratch:
            log = subprocess.run(
                [sys.executable, "-m", "tensortrace.cli", "run", "--model", "bert-base", "--iters",
                 "10", "--warmup", "0", "--threads", str(threads), "--out", scratch],
                env=os.environ | {"ONEDNN_VERBOSE": "1"}, check=True, stdout=subprocess.PIPE,
                text=True)
        kernels: dict[str, float] = defaultdict(float)
        for line in log.stdout.splitlines():
            fields = line.split(",")
            if line.startswith("onednn_verbose") and "exec" in fields[:6]:
                kernels[f"{fields[5]} {fields[6]}"] += float(fields[-1])
        # The operator listing profiles one more run than the ten measured ones.
        report[f"{threads} threads"] = {k: round(v / 11, 2) for k, v in
                                        sorted(kernels.items(), key=lambda item: -item[1])}
    args.out.write_text(json.dumps({"milliseconds_per_run": report}, indent=2) + "\n")
    print(args.out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
