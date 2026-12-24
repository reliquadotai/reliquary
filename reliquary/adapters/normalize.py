"""Canonical packaging of a validated adapter: same weights and config always give the same bytes."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

from safetensors.torch import load_file, save

from reliquary.adapters.validate import AdapterRefused, peft_key, read_config, weights_path
from reliquary.models.spec import Family


def _member(name: str, data: bytes) -> tuple[tarfile.TarInfo, io.BytesIO]:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info, io.BytesIO(data)


def normalize_adapter(adapter_dir: Path, *, family: Family) -> tuple[bytes, str]:
    """Tar bytes (sorted members, mtime 0, bf16 weights, PEFT tensor names) and their sha256.
    Qwen4 ships in published form, no fusion."""
    if not family.lora_published_vllm_form:
        raise AdapterRefused("family not served")
    adapter_dir = Path(adapter_dir)
    cfg = read_config(adapter_dir)
    tensors = {peft_key(k): t for k, t in load_file(str(weights_path(adapter_dir))).items()}
    buf = io.BytesIO()
    weights = save({k: tensors[k].bfloat16().contiguous() for k in sorted(tensors)})
    config = json.dumps(cfg, sort_keys=True, indent=1).encode()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in (("adapter_config.json", config), ("adapter_model.safetensors", weights)):
            tar.addfile(*_member(name, data))
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()
