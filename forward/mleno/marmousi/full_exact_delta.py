"""Save every updated SCNO tensor as an exact compressed delta against its warmed start."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch


def _bytes(tensor):
    return tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8)


def write_delta(path, baseline, current, *, warm_source, warm_sha256, updates):
    path=Path(path)
    temporary=path.with_suffix(".partial")
    if baseline.keys()!=current.keys():
        raise ValueError("Full parameter names changed")
    records=[]
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED,compresslevel=1,allowZip64=True) as out:
        for index,(name,tensor) in enumerate(current.items()):
            old=baseline[name]
            if old.shape!=tensor.shape or old.dtype!=tensor.dtype:
                raise ValueError(f"Shape or dtype changed for {name}")
            left,right=_bytes(old),_bytes(tensor)
            if torch.equal(left,right):
                continue
            encoded=torch.bitwise_xor(left,right).numpy().tobytes()
            filename=f"tensors/{index}.xor"
            out.writestr(filename,encoded)
            records.append({"name":name,"member":filename,"bytes":right.numel(),
                            "sha256":sha256(right.numpy().tobytes()).hexdigest()})
        metadata={"schema":"scno_full_exact_delta_v1","warm_source":str(warm_source),
                  "warm_sha256":warm_sha256,"updates":updates,"records":records}
        out.writestr("manifest.json",json.dumps(metadata).encode())
    with ZipFile(temporary,"r") as test:
        if test.testzip() is not None:
            raise IOError("Failed full weight delta CRC verification")
    temporary.replace(path)
    return metadata


def restore_delta(path, baseline, *, warm_sha256):
    result=dict(baseline)
    with ZipFile(path,"r") as archive:
        metadata=json.loads(archive.read("manifest.json"))
        if metadata.get("schema")!="scno_full_exact_delta_v1" or metadata["warm_sha256"]!=warm_sha256:
            raise ValueError("Incorrect starting weights for this exact delta")
        for item in metadata["records"]:
            old=baseline[item["name"]]
            left=_bytes(old)
            delta=torch.frombuffer(bytearray(archive.read(item["member"])),dtype=torch.uint8)
            if len(delta)!=len(left) or len(delta)!=item["bytes"]:
                raise ValueError(f"Incorrect update length for {item['name']}")
            reconstructed=torch.bitwise_xor(left,delta)
            if sha256(reconstructed.numpy().tobytes()).hexdigest()!=item["sha256"]:
                raise ValueError(f"Incorrect recovered weights for {item['name']}")
            result[item["name"]]=reconstructed.view(old.dtype).reshape(old.shape)
    return result,metadata
