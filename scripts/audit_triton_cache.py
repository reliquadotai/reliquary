"""Produce a model's Triton cache on a GPU card and publish it to the audit env repo, where docker/audit-boot.sh
fetches it: the first forward of Qwen3.5's kernels then takes ~8 s instead of ~38 s (measured 2026-12-07, H100).
Run with the audit env's Python on a card of the target architecture (sm90: H100 and H200):

    HF_TOKEN=... /opt/av/bin/python scripts/audit_triton_cache.py --model Qwen/Qwen3.5-9B@<revision> --upload

The upload is a new commit of the env repo: pin that commit (AUDIT_ENV_REVISION), which holds the env too.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

REPO = "ReliquaryForge/reliquary-audit-env"


def cache_path(model_repo: str, revision: str, compute_cap: str) -> str:
    """Where a model's cache for one GPU architecture lives in the env repo ("9.0" -> sm90)."""
    return f"triton/{model_repo}@{revision}/sm{compute_cap.replace('.', '')}.tar.zst"


def build(model_repo: str, revision: str, out: Path) -> str:
    """One 512-token forward with a fresh TRITON_CACHE_DIR, packed to ``out``; returns the compute capability."""
    cache = Path(tempfile.mkdtemp(prefix="triton-"))
    os.environ["TRITON_CACHE_DIR"] = str(cache)          # before torch or triton is imported
    import torch

    from reliquary.validator.corpus_audit_executor import load_public_model

    model = load_public_model(model_repo, revision)
    ids = torch.arange(1000, 1512, device="cuda").unsqueeze(0)
    with torch.no_grad():
        model(input_ids=ids)
    torch.cuda.synchronize()
    major, minor = torch.cuda.get_device_capability()
    subprocess.run(f"tar -C {cache} -cf - . | zstd -q -T0 -19 -o {out}", shell=True, check=True)
    return f"{major}.{minor}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="repo@revision")
    parser.add_argument("--out", type=Path, default=Path("triton-cache.tar.zst"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    model_repo, revision = args.model.rsplit("@", 1)
    cap = build(model_repo, revision, args.out)
    target = cache_path(model_repo, revision, cap)
    print(f"built {args.out} for {target}")
    if args.upload:
        from huggingface_hub import HfApi

        commit = HfApi().upload_file(path_or_fileobj=str(args.out), path_in_repo=target, repo_id=args.repo,
                                     commit_message=f"Triton cache {target}")
        print(f"uploaded: pin AUDIT_ENV_REVISION={commit.oid}")


if __name__ == "__main__":
    main()
