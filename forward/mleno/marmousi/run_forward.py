"""Predict a 2 s MLENO pressure field from a 201 x 201 Marmousi input."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from mleno_adapter import CHECKPOINT_SHA256, build_runner

def pressure_error(prediction, reference, first=0):
    num = den = 0.0
    for start in range(first, len(reference), 24):
        target = reference[start : start + 24].astype(np.float64)
        error = prediction[start : start + 24] - target
        num += float(np.square(error).sum())
        den += float(np.square(target).sum())
    return 100.0 * (num / den) ** 0.5


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256", default=CHECKPOINT_SHA256,
                        help="Expected SHA-256 (defaults to the registered E600 checkpoint)")
    parser.add_argument("--reference", type=Path, help="Optional pressure NPY in Pa")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pressure", type=Path, help="Optional output NPY in Pa")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    predict, receipt = build_runner(
        args.input, Path(__file__).resolve().parent, args.device,
        {"checkpoint": args.checkpoint, "checkpoint_sha256": args.checkpoint_sha256},
    )
    prediction = predict()
    if not np.isfinite(prediction).all():
        raise RuntimeError("MLENO returned non-finite pressure")
    if args.reference:
        reference = np.load(args.reference, mmap_mode="r", allow_pickle=False)
        if reference.shape != prediction.shape:
            raise ValueError(f"Reference shape {reference.shape} and prediction shape {prediction.shape} differ")
        receipt["pressure_relative_l2_pct"] = pressure_error(prediction, reference)
        receipt["late_pressure_relative_l2_pct"] = pressure_error(prediction, reference, first=250)
    if args.pressure:
        with args.pressure.open("xb") as handle:
            np.save(handle, prediction, allow_pickle=False)
    report = json.dumps(receipt, indent=2) + "\n"
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8") as handle:
            handle.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
