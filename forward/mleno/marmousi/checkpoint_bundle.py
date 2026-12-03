"""Publish native SCNO checkpoints from node storage in bounded verified parts."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import torch


PART_BYTES = 16 * 1024 * 1024
FILES = ("weights.zip", "training.pt")


def _write_part(path, data):
    expected = sha256(data).hexdigest()
    for attempt in range(3):
        try:
            with path.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise OSError(f"Read-back mismatch on {path.name}")
            return expected
        except OSError:
            if attempt == 2:
                raise
            sleep(0.5 * (attempt + 1))


def publish(staged, destination, details, *, part_bytes=PART_BYTES):
    """Verify staged payloads on the shared filesystem before atomic publication."""
    staged, dest = Path(staged), Path(destination)
    if part_bytes < 1:
        raise ValueError("Part size must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(prefix=f".{dest.name}.part-", dir=dest.parent) as temp:
        partial = Path(temp)
        manifest = {"schema": "scno_full_epoch_resume_v1", "details": details, "files": {}}
        for name in FILES:
            pieces = []
            digest = sha256()
            total = 0
            with (staged / name).open("rb") as source:
                while data := source.read(part_bytes):
                    filename = f"{name}.{len(pieces):06d}"
                    checksum = _write_part(partial / filename, data)
                    pieces.append({"bytes": len(data), "sha256": checksum})
                    digest.update(data)
                    total += len(data)
            if not pieces:
                raise ValueError(f"Empty staged checkpoint member {name}")
            manifest["files"][name] = {"bytes": total, "sha256": digest.hexdigest(), "parts": pieces}
        payload = json.dumps(manifest, allow_nan=False, indent=2).encode() + b"\n"
        _write_part(partial / "MANIFEST.json", payload)
        if dest.exists():
            raise FileExistsError(dest)
        partial.rename(dest)
    return manifest


def materialize(directory, scratch, *, members=FILES):
    """Reassemble and verify an immutable checkpoint in private node storage."""
    directory, scratch = Path(directory), Path(scratch)
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    if manifest.get("schema") != "scno_full_epoch_resume_v1" or set(manifest["files"]) != set(FILES):
        raise ValueError("Unexpected SCNO checkpoint schema")
    if not set(members).issubset(FILES):
        raise ValueError("Requested checkpoint members are not registered")
    for name in members:
        record = manifest["files"][name]
        digest = sha256()
        total = 0
        with (scratch / name).open("xb") as target:
            for index, part in enumerate(record["parts"]):
                filename = f"{name}.{index:06d}"
                data = (directory / filename).read_bytes()
                if len(data) != part["bytes"] or sha256(data).hexdigest() != part["sha256"]:
                    raise OSError(f"Corrupt checkpoint part {filename}")
                target.write(data)
                total += len(data)
                digest.update(data)
        if total != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise OSError(f"Incorrect reassembled checkpoint member {name}")
    return manifest


def save_resume(directory, graph, baseline, training, *, warm, warm_sha, details):
    """Save full effective model weights and all optimizer and sampler state."""
    from full_exact_delta import write_delta

    with TemporaryDirectory(prefix="scno-stage-") as temp:
        stage = Path(temp)
        weight_info = write_delta(stage / "weights.zip", baseline, graph.state_dict(),
                                  warm_source=warm, warm_sha256=warm_sha,
                                  updates=details["updates"])
        torch.save(training, stage / "training.pt")
        return publish(stage, directory, {**details, "warm_sha256": warm_sha,
                                           "changed_tensors": len(weight_info["records"])})


def load_resume(directory, graph, baseline, *, warm_sha):
    from full_exact_delta import restore_delta

    with TemporaryDirectory(prefix="scno-restore-") as temp:
        stage = Path(temp)
        manifest = materialize(directory, stage)
        if manifest["details"]["warm_sha256"] != warm_sha:
            raise ValueError("Checkpoint belongs to a different warm-start model")
        weights, _ = restore_delta(stage / "weights.zip", baseline, warm_sha256=warm_sha)
        training = torch.load(stage / "training.pt", map_location="cpu", weights_only=True)
        graph.load_state_dict(weights, strict=True)
    return training, manifest


def load_weights(directory, graph, baseline, *, warm_sha):
    """Verify and restore native inference weights without reading optimizer storage."""
    from full_exact_delta import restore_delta

    with TemporaryDirectory(prefix="scno-weights-") as temp:
        stage = Path(temp)
        manifest = materialize(directory, stage, members=("weights.zip",))
        if manifest["details"]["warm_sha256"] != warm_sha:
            raise ValueError("Checkpoint belongs to a different warm-start model")
        weights, _ = restore_delta(stage / "weights.zip", baseline, warm_sha256=warm_sha)
        graph.load_state_dict(weights, strict=True)
    return manifest


def load_completed_epoch(directory, graph, baseline, *, warm_sha, partition_sha, plan, registered,
                         initializer_sha=None):
    """Restore only tensors from a checkpoint bound to a completed registered epoch."""
    directory, plan = Path(directory), Path(plan)
    document = json.loads((directory / "MANIFEST.json").read_text())
    details = document["details"]
    plan_bytes = plan.read_bytes()
    rows = [tuple(row) for row in json.loads(plan_bytes)]
    if (details.get("warm_sha256") != warm_sha or details.get("partition_sha256") != partition_sha
            or details.get("initializer_sha256") != initializer_sha
            or details.get("epoch", 0) < 1 or details.get("instance_updates") != 0
            or details.get("training_samples") != 3992 or len(rows) != 3992 or set(rows) != registered
            or details.get("training_plan_sha256") != sha256(plan_bytes).hexdigest()):
        raise ValueError("The checkpoint is not a completed epoch of the registered TRAIN partition")
    return load_weights(directory, graph, baseline, warm_sha=warm_sha)
