"""Calibrate the E600 B5 discrepancy on LWC velocity pairs and run 38-shot FWI."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

import run_e600_fwi as e600_fwi
from calibrate_e600 import EARLY_FRAMES, atomic_checkpoint, energy, load_problem


def descriptor(velocity):
    if velocity.ndim == 2:
        velocity = velocity.unsqueeze(0)
    values = avg_pool2d((velocity / 2).log().unsqueeze(1), 5, stride=4, padding=2,
                        count_include_pad=False).flatten(1)
    return values / values.shape[-1] ** 0.5


def weights(query, anchors, inverse, length, gain):
    distance = (query[:, None] - anchors[None]).square().sum(-1)
    w = torch.exp(-distance / (2 * length**2)) @ inverse
    return gain * (w + (1.0 - w.sum(dim=1, keepdim=True)) / len(anchors))


def summarize(discrepancy, reference, pairs):
    full = energy(discrepancy) / energy(reference)
    late = energy(discrepancy[:, :, EARLY_FRAMES:]) / energy(reference[:, :, EARLY_FRAMES:])
    pair = sum(energy(discrepancy[a] - discrepancy[b]) for a, b in pairs) / sum(
        energy(reference[a] - reference[b]) for a, b in pairs)
    return {"full_pct": 100 * float(full.sqrt()), "late_pct": 100 * float(late.sqrt()),
            "paired_waveform_difference_pct": 100 * float(pair.sqrt()),
            "selection_score": float(0.8 * full + 0.2 * late + 0.1 * pair)}


def tune(native, problem, root, path):
    labels = root / "labels"
    manifest = json.loads((labels / "manifest.json").read_text())
    train_names = manifest["training_centers"] + [key for pair in manifest["training_pairs"] for key in pair]
    valid_names = [key for pair in manifest["scoring_split"] for key in pair]
    pairs = [(valid_names.index(a), valid_names.index(b)) for a, b in manifest["scoring_split"]]
    seen = train_names + valid_names
    with np.load(labels / "models.npz", allow_pickle=False) as field:
        model = {key: problem.tensor(field[key]) / 1000 for key in seen}
    residual = {}
    references = {}
    shots = problem.indices(range(38))
    for name in seen:
        ref = problem.tensor(np.load(labels / f"{name}.npy", allow_pickle=False)) / native.SCALE_PA
        residual[name] = ref - problem.collect(model[name], shots).to(problem.device)
        if name in valid_names:
            references[name] = ref
        print("ANCHOR", name, float(100 * residual[name].norm() / ref.norm()), flush=True)

    training = torch.stack([residual[name] for name in train_names])
    validation = torch.stack([residual[name] for name in valid_names])
    valid_reference = torch.stack([references[name] for name in valid_names])
    anchors = descriptor(torch.stack([model[name] for name in train_names]))
    queries = descriptor(torch.stack([model[name] for name in valid_names]))
    distance = (anchors[:, None] - anchors[None]).square().sum(-1)
    upper_triangle = torch.triu_indices(len(anchors), len(anchors), 1, device=anchors.device)
    scale = float(distance[tuple(upper_triangle)].sqrt().median())
    identity = torch.eye(len(anchors), device=anchors.device)
    before = summarize(validation, valid_reference, pairs)
    best = before
    selected = None
    for relative_length in (0.45, 0.85, 1.55, 3.0):
        length = relative_length * scale
        gram = torch.exp(-distance / (2 * length**2))
        for ridge in (0.0005, 0.006, 0.05):
            inverse = torch.linalg.solve(gram.double() + ridge * identity, identity.double()).float()
            for gain in (0.60, 0.85, 1.0):
                blend = weights(queries, anchors, inverse, length, gain)
                corrected = (blend @ training.flatten(1)).reshape_as(validation)
                score = summarize(validation - corrected, valid_reference, pairs)
                if score["full_pct"] < before["full_pct"] and score["selection_score"] < best["selection_score"]:
                    best = score
                    selected = (length, ridge, gain, inverse.clone())
    if selected is None:
        raise RuntimeError("The E600 discrepancy correction did not improve independent velocity-pair validation.")
    length, ridge, gain, inverse = selected
    artifact = {
        "train_model_names": train_names, "anchors": anchors.cpu(), "inverse": inverse.cpu(),
        "training_residual": training.cpu(), "length": length, "ridge": ridge, "gain": gain,
    }
    atomic_checkpoint(path, artifact)

    uncorrected = problem.prediction

    def predict(velocity, ids):
        blend = weights(descriptor(velocity), anchors, inverse, length, gain)[0]
        discrepancy = torch.einsum("m,mbtr->btr", blend, training[:, ids])
        return uncorrected(velocity, ids) + discrepancy

    with torch.no_grad():
        raw_truth = problem.collect(problem.truth, shots)
        problem.prediction = predict
        corrected_truth = problem.collect(problem.truth, shots)
    observations = problem.observed.cpu()
    report = {
        "state": "complete", "before": before, "after": best,
        "ridge": ridge, "length": length, "gain": gain,
        "truth_pct_before_diagnostic_only": native.waveform_error(raw_truth, observations),
        "truth_pct_after_diagnostic_only": native.waveform_error(corrected_truth, observations),
        "train_models": train_names, "validation_models": valid_names,
        "selection_used_target_truth": False,
    }
    native.save_receipt(root / "defect_calibration.json", report)
    print("DEFECT_COMPLETE", json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    e600_fwi.add_input_arguments(parser)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=200)
    settings = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.42)
    native, problem = load_problem(settings, settings.root, settings.steps)
    base_sha = native.WEIGHT_SHA
    checkpoint = settings.root / "E600_B5_calibrated.pt"
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    learned = json.loads((settings.root / "calibration.json").read_text())
    assert checkpoint_sha == learned["calibrated_checkpoint_sha256"]
    problem.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    problem.net.eval().requires_grad_(False)
    path = settings.root / "E600_B5_defect_calibration.pt"
    tune(native, problem, settings.root, path)
    problem.args.output = settings.root / "fwi_full38_defect"
    problem.args.output.mkdir(parents=True, exist_ok=False)
    native.WEIGHT_SHA = checkpoint_sha
    defect_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    save_receipt = native.save_receipt

    def record_calibrated_method(path, result):
        if path.name == "summary.json":
            result.update({"method": "E600 fine-tuned B5 with LWC-trained differentiable discrepancy, all 38 shots",
                           "base_checkpoint_sha256": base_sha, "defect_calibration_sha256": defect_sha})
        save_receipt(path, result)

    native.save_receipt = record_calibrated_method
    print("DEFECT_FWI_ALL38", problem.args.steps, defect_sha, flush=True)
    native.run(problem)


if __name__ == "__main__":
    main()
