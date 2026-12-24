#!/usr/bin/env python3
"""Top-1 accuracy of a trained ResNet-50 on real photos, with and without bfloat16.

The photos are the validation part of Imagenette, ten ImageNet classes. Each setting
runs in its own process, because oneDNN reads its mode only once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CLASSES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
           "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}


def classify(images: Path, limit: int, backend: str, out: Path) -> None:
    """Write the predicted class and the time of every photo."""
    import onnxruntime as ort
    import torch
    from PIL import Image
    from torchvision.models import ResNet50_Weights, resnet50

    bf16 = out.stem.endswith("bf16")
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights).eval()
    prepare = weights.transforms()
    if backend == "onnx":
        exported = out.with_suffix(".onnx")
        torch.onnx.export(model, torch.zeros(1, 3, 224, 224), exported, input_names=["input"],
                          opset_version=17, dynamo=False)
        options = ort.SessionOptions()
        if bf16:
            options.add_session_config_entry("mlas.enable_gemm_fastmath_arm64_bfloat16", "1")
        session = ort.InferenceSession(str(exported), options, providers=["CPUExecutionProvider"])
    rows = []
    paths = [sorted((images / name).glob("*.JPEG"))[: limit // len(CLASSES)] for name in CLASSES]
    with torch.inference_mode():
        for label, group in zip(CLASSES.values(), paths, strict=True):
            for path in group:
                data = prepare(Image.open(path).convert("RGB"))[None]
                started = time.perf_counter()
                if backend == "onnx":
                    scores = torch.from_numpy(session.run(None, {"input": data.numpy()})[0])
                else:
                    scores = model(data)
                spent = 1000 * (time.perf_counter() - started)
                rows.append([label, int(scores.argmax()), spent, scores[0].tolist()])
    out.write_text(json.dumps(rows))


def main() -> int:
    import os
    import statistics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="imagenette2-320/val")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("reports/bf16_accuracy.json"))
    parser.add_argument("--worker", choices=["torch", "onnx"])
    args = parser.parse_args()
    if args.worker:
        classify(args.images, args.limit, args.worker, args.out)
        return 0
    results = []
    with tempfile.TemporaryDirectory() as scratch:
        for backend in ("torch", "onnx"):
            runs = {}
            for mode in ("fp32", "bf16"):
                target = Path(scratch) / f"{backend}-{mode}.json"
                env = {"DNNL_DEFAULT_FPMATH_MODE": "BF16"} if mode == "bf16" else {}
                subprocess.run([sys.executable, __file__, str(args.images), "--limit",
                                str(args.limit), "--worker", backend, "--out", str(target)],
                               env=os.environ | env, check=True)
                runs[mode] = json.loads(target.read_text())
                rows = runs[mode]
                results.append({
                    "backend": backend, "mode": mode, "photos": len(rows),
                    "correct": sum(label == guess for label, guess, *_ in rows),
                    "median_ms": round(statistics.median(row[2] for row in rows), 2),
                })
            pairs = list(zip(runs["fp32"], runs["bf16"], strict=True))
            results[-1]["predictions_changed"] = sum(a[1] != b[1] for a, b in pairs)
            results[-1]["largest_score_change"] = round(
                max(abs(x - y) for a, b in pairs for x, y in zip(a[3], b[3], strict=True)), 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
