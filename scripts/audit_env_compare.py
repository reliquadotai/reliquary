"""What changes between two audit envs (docker/Dockerfile.audit-env*), by package and by folder, in Markdown. The
archives are read as they stream, never unpacked.

    python scripts/audit_env_compare.py published.tar.zst audit-env.tar.zst
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tarfile
from collections import Counter
from collections.abc import Mapping

PACKAGE = re.compile(r"site-packages/(.+?)-([^-/]+)\.dist-info/METADATA$")
FOLDER = re.compile(r".*?site-packages/[^/]+|(?:[^/]+/){0,3}[^/]+")
# Written at install or import time: times and paths, nothing that runs differently.
SKIPPED = re.compile(r"\.pyc$|\.dist-info/(?:RECORD|INSTALLER|REQUESTED|direct_url\.json|uv_cache\.json)$")


def files_of(archive: str) -> dict[str, str]:
    """Each file's digest, or where a link points."""
    out: dict[str, str] = {}
    with subprocess.Popen(["zstd", "-dc", archive], stdout=subprocess.PIPE) as zstd:
        with tarfile.open(fileobj=zstd.stdout, mode="r|") as tar:
            for member in tar:
                if member.isfile() and not SKIPPED.search(member.name):
                    out[member.name] = hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest()
                elif member.issym() or member.islnk():
                    out[member.name] = f"-> {member.linkname}"
        zstd.stdout.read()
    if zstd.returncode:
        raise SystemExit(f"{archive}: zstd exited with {zstd.returncode}")
    return out


def packages(files: Mapping[str, str]) -> dict[str, str]:
    return dict(m.groups() for name in files if (m := PACKAGE.search(name)))


def report(old: Mapping[str, str], new: Mapping[str, str]) -> str:
    was, now = packages(old), packages(new)
    changed = [name for name in sorted(old.keys() | new.keys()) if old.get(name) != new.get(name)]
    folders = Counter(FOLDER.match(name).group() for name in changed)
    return "\n".join([
        f"{sum(old.get(name) == digest for name, digest in new.items())} of {len(new)} files are identical.", "",
        "| Package | Before | After |", "| --- | --- | --- |",
        *(f"| {name} | {was.get(name, 'none')} | {now.get(name, 'none')} |"
          for name in sorted(was.keys() | now.keys()) if was.get(name) != now.get(name)), "",
        "| Folder | Files that differ |", "| --- | --- |", *(f"| {name} | {n} |" for name, n in folders.items())])


if __name__ == "__main__":
    print(report(files_of(sys.argv[1]), files_of(sys.argv[2])))
