"""scripts/audit_env_compare.py: what a new audit env changes, read from the two archives."""
from __future__ import annotations

import importlib.util
import io
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_env_compare", ROOT / "scripts" / "audit_env_compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def _archive(tmp_path: Path, name: str, files: dict[str, str]) -> str:
    path = tmp_path / f"{name}.tar"
    with tarfile.open(path, "w") as tar:
        for file, text in files.items():
            member = tarfile.TarInfo(f"opt/av/lib/python3.12/site-packages/{file}")
            member.size = len(text)
            tar.addfile(member, io.BytesIO(text.encode()))
    subprocess.run(["zstd", "-q", str(path)], check=True)
    return f"{path}.zst"


def test_it_lists_the_packages_and_folders_that_change(tmp_path):
    same = {"torch/a.so": "kernel", "torch-2.7.0.dist-info/METADATA": "torch"}
    old = _archive(tmp_path, "old", {**same, "reliquary/x.py": "1", "torch-2.7.0.dist-info/RECORD": "before"})
    new = _archive(tmp_path, "new", {**same, "reliquary/x.py": "2", "torch-2.7.0.dist-info/RECORD": "after",
                                     "torchvision/ops.py": "nms", "torchvision-0.22.0.dist-info/METADATA": "tv"})
    text = compare.report(compare.files_of(old), compare.files_of(new))
    assert text.startswith("2 of 5 files are identical.")
    assert "| torchvision | none | 0.22.0 |" in text and "| torch |" not in text
    assert "site-packages/reliquary | 1 |" in text and "site-packages/torchvision | 1 |" in text
    assert "RECORD" not in text and "site-packages/torch |" not in text
