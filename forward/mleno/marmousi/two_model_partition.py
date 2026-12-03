"""Experiment split with the exact Marmousi and initial velocities held out."""

import argparse
import hashlib
import json
import os
from copy import copy
from pathlib import Path, PurePosixPath

import numpy as np


TRUTH = "test_E_exact_marmousi"
INITIAL = "train_A_exact_initial"
HELD_OUT = (TRUTH, INITIAL)
SCHEMA = "marmousi_validation_truth_initial_v1"
LABEL_ROOT = "runs/two_model_validation_20261123_v1/labels"
FIELDS = ("pressure", "b5")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_plan(manifest_path, supplemental_path):
    data = read_json(manifest_path)
    models = {r["model_id"]: r for r in data["models"]}
    velocity_hashes = {key: models[key]["velocity_sha256"] for key in HELD_OUT}
    if (len(models) != 1000 or len(set(velocity_hashes.values())) != 2 or
            {k for k, r in models.items() if r["velocity_sha256"] in velocity_hashes.values()} != set(HELD_OUT)):
        raise ValueError("The two nominated velocities must be distinct and unique within the release")
    nshots = len(data["sources_x_z_f0_delay_amp"])
    train = {k: list(r["shot_ids"]) for k, r in sorted(models.items()) if k not in HELD_OUT}
    if nshots != 38 or any(len(ids) != 4 or len(set(ids)) != 4 or min(ids) < 0 or max(ids) >= nshots
                           for ids in train.values()):
        raise ValueError("Unexpected release shot geometry or ordinary four-shot roster")
    validation = {k: list(range(nshots)) for k in HELD_OUT}
    supplement = read_json(supplemental_path)
    if supplement["status"] != "COMPLETE" or supplement["release_binding"] != data["binding"]:
        raise ValueError("The supplemental reference set differs from the published release")
    return dict(schema=SCHEMA, source_manifest_sha256=file_hash(manifest_path),
                supplemental_receipt_sha256=file_hash(supplemental_path), release_binding=data["binding"],
                heldout_velocity_sha256=velocity_hashes, train=train, validation=validation,
                label_root=LABEL_ROOT, supplemental=supplement["records"])


class TwoModelPartition:
    def __init__(self, plan_path):
        self.path = Path(plan_path)
        self.sha = file_hash(self.path)
        plan = read_json(self.path)
        manifest = self.path.with_name("data_manifest.json")
        if plan["schema"] != SCHEMA or file_hash(manifest) != plan["source_manifest_sha256"]:
            raise ValueError("The split is not bound to the supplied velocity manifest")
        data = read_json(manifest)
        recorded_root = os.environ.get("MLENO_RECORDED_ROOT")
        local_root = os.environ.get("MLENO_LOCAL_ROOT")
        if bool(recorded_root) != bool(local_root):
            raise ValueError("Set both MLENO_RECORDED_ROOT and MLENO_LOCAL_ROOT to relocate manifest paths")
        source_prefix = PurePosixPath(recorded_root) if recorded_root else None
        destination_prefix = Path(local_root) if local_root else None

        def bind_path(value):
            recorded = PurePosixPath(value)
            if source_prefix is not None and recorded.is_relative_to(source_prefix):
                return destination_prefix.joinpath(*recorded.relative_to(source_prefix).parts)
            return Path(value)

        self.root = bind_path(data["release"])
        self.dense_root = bind_path(data["dense_release"])
        self.label_root = self.path.parent.parent / plan["label_root"]
        self.binding = data["binding"]
        self.b5_tolerance = data["solver"]["cpu_reference_equivalence_tolerance"]
        self.writer = None
        self.source_table = np.asarray(data["sources_x_z_f0_delay_amp"], dtype=np.float64)
        self.models = {row["model_id"]: row for row in data["models"]}
        self.train = {k: tuple(v) for k, v in plan["train"].items()}
        self.validation = {k: tuple(v) for k, v in plan["validation"].items()}
        if (self.binding != plan["release_binding"] or set(self.validation) != set(HELD_OUT)
                or set(self.train) != self.models.keys() - set(HELD_OUT)
                or any(shots != tuple(range(38)) for shots in self.validation.values())
                or any(shots != tuple(self.models[k]["shot_ids"]) for k, shots in self.train.items())
                or any(self.models[k]["velocity_sha256"] != plan["heldout_velocity_sha256"][k] for k in HELD_OUT)):
            raise ValueError("Invalid roles, model identities or source rosters")
        self.train_keys = [(k, shot) for k, ids in self.train.items() for shot in ids]
        self.validation_keys = [(k, shot) for k in HELD_OUT for shot in self.validation[k]]
        self.required = set(self.train_keys + self.validation_keys)
        self.existing = {}
        for row in data["existing_full_pressure"]:
            key = row["model_id"], int(row["shot_id"])
            if key in self.required and all(name in row["files"] for name in FIELDS):
                self.existing.setdefault(key, bind_path(row["directory"]))
        for entry in plan["supplemental"]:
            row = entry["record"]
            key = row["model_id"], int(row["shot_id"])
            if key in self.required:
                if row["velocity_sha256"] != self.models[key[0]]["velocity_sha256"]:
                    raise ValueError(f"Supplemental velocity changed for {key}")
                self.existing.setdefault(key, bind_path(entry["directory"]))
        self.missing = [key for key in self.validation_keys + self.train_keys if key not in self.existing]

    def directory(self, key):
        if key not in self.required:
            raise KeyError(key)
        if key in self.existing:
            return self.existing[key]
        model, shot = key
        role = "validation" if model in self.validation else "train"
        return self.label_root / role / model / f"shot_{shot:02d}"

    def summary(self):
        return {k: {"models": len(groups), "shots": len(keys), "reuse": sum(key in self.existing for key in keys)}
                for k, groups, keys in (("train", self.train, self.train_keys),
                                        ("validation", self.validation, self.validation_keys))}

    def attach(self, exp, start_step):
        if any(exp.release.binding[k] != v for k, v in self.binding.items()):
            raise ValueError("Checkpoint geometry and the new partition come from different releases")
        for key in self.existing:
            folder = self.directory(key)
            if any(not (folder / f"{name}.npy").is_file() for name in FIELDS):
                raise FileNotFoundError(f"Missing full-field supervision for {key} in {folder}")
        release = copy(exp.release)
        release.train_ids = sorted(self.train)
        release.validation_ids = list(HELD_OUT)
        release.train_set, release.validation_set = set(self.train), set(HELD_OUT)
        release.rosters = {**self.train, **self.validation}
        release.splits = dict(release.splits, train=release.train_ids, validation=release.validation_ids, test=[])
        release.keys = {"train": release.train_ids, "validation": release.validation_ids}
        release.partition_start_step = int(start_step)
        release.partition_ready_first = {k for k, ids in self.train.items() if all((k, s) in self.existing for s in ids)}
        exp.release = release
        exp.model_partition = self
        # The full-frame trainer reads pressure and B5 only and enumerates these keys for training scales.
        exp.receipts = {key: {"relative_directory": str(self.directory(key))} for key in self.train_keys}

    def references_ready(self, keys):
        return all(key in self.existing or (self.directory(key) / "DONE.json").is_file() for key in keys)

    def ensure_references(self, keys):
        missing = [key for key in keys if key not in self.existing]
        if missing:
            from prepare_two_model_pressure import GPUReferenceWriter
            if self.writer is None:
                self.writer = GPUReferenceWriter(self)
            self.writer.ensure(missing)

    def targets(self, row, data):
        from training_data import open_array
        if row[0] not in self.validation:
            raise ValueError(f"Requested a training model in two-model validation: {row}")
        folder = self.directory(row)
        return (data.transfer([open_array(folder / "pressure.npy", data.pressure_shape)], data.scale),
                data.transfer([open_array(folder / "b5.npy", data.trace_shape)], data.scale))


def stream_batch(release, update, seed, *, batch_media=16):
    """Take a batch of distinct media from consecutive complete epoch permutations."""
    ids = release.train_ids
    cursor = (update - release.partition_start_step) * batch_media
    if cursor < 0:
        raise ValueError("The batch cursor precedes the partition transition")

    def shuffled(index):
        order = np.random.default_rng(seed + index).permutation(ids).tolist()
        ready = getattr(release, "partition_ready_first", None)
        if index == 0 and ready is not None:
            order.sort(key=lambda model: model not in ready)
        return order

    def epoch_order(index):
        order = shuffled(index)
        carry = (index * len(ids)) % batch_media
        if carry:
            forbidden = set(shuffled(index - 1)[-carry:])
            prefix = batch_media - carry
            # Preserve the tail so the next epoch can reconstruct it without replaying this one.
            replacements = (j for j in range(prefix, len(ids) - batch_media)
                            if order[j] not in forbidden)
            for i in range(prefix):
                if order[i] in forbidden:
                    j = next(replacements)
                    order[i], order[j] = order[j], order[i]
        return order

    epoch, offset = divmod(cursor, len(ids))
    selected = epoch_order(epoch)[offset:offset + batch_media]
    if len(selected) < batch_media:
        selected.extend(epoch_order(epoch + 1)[:batch_media - len(selected)])
    keys = [(key, shot) for key in selected for shot in release.rosters[key]]
    backgrounds = {(key, release.rosters[key][epoch % 4]) for key in selected}
    return keys, backgrounds, epoch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "supplemental", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(make_plan(args.manifest, args.supplemental), ensure_ascii=True,
                         sort_keys=True, separators=(",", ":")).encode() + b"\n"
    if args.output.exists() and args.output.read_bytes() != payload:
        raise FileExistsError(args.output)
    if not args.output.exists():
        args.output.write_bytes(payload)
    partition = TwoModelPartition(args.output)
    print(json.dumps({"sha256": partition.sha, "counts": partition.summary(),
                      "to_generate": len(partition.missing)}))
