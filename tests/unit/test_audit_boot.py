"""docker/audit-boot.sh, run with stub `hf` and `nvidia-smi`: the env, the weights and the Triton cache download in
parallel; the env is checked against its digest and unpacked before anything of it runs; then the executor runs as
the platform always started it."""
from __future__ import annotations

import hashlib
import io
import os
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
import zstandard

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "docker" / "audit-boot.sh"
MODEL, REV = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
EXECUTOR_ARGS = ["corpus", "audit-executor", "--eval", "--control", "https://control.test", "--executor-id", "ox-1"]

HF_STUB = r'''#!/bin/bash
# hf download <repo> [files...] [--revision R] [--local-dir D]
echo "start $*" >> "$LOG"
sleep 0.4
args=("$@"); dir=""; files=()
for ((i=1; i<${#args[@]}; i++)); do
  case "${args[i]}" in --local-dir) dir="${args[i+1]}"; i=$((i+1));; --revision) i=$((i+1));; *) files+=("${args[i]}");; esac
done
for f in "${files[@]}"; do
  if [ -f "$FIXTURES/$f" ]; then mkdir -p "$dir/$(dirname "$f")"; cp "$FIXTURES/$f" "$dir/$f"
  elif [[ "$f" == triton/* ]]; then echo "end-fail $f" >> "$LOG"; exit 1; fi
done
echo "end ${args[1]}" >> "$LOG"
'''


def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _tar_zst(members: dict[str, tuple[bytes, int]]) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, (data, mode) in members.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
    return zstandard.ZstdCompressor().compress(raw.getvalue())


@pytest.fixture
def card(tmp_path):
    """A card: stub tools first on PATH, a published env and Triton cache, and the environment the platform sets."""
    bin_dir, fixtures, root = tmp_path / "bin", tmp_path / "fixtures", tmp_path / "root"
    for d in (bin_dir, fixtures, root):
        d.mkdir()
    _exe(bin_dir / "hf", HF_STUB)
    _exe(bin_dir / "nvidia-smi", "#!/bin/bash\necho 9.0\n")
    executor = '#!/bin/bash\necho "$@" > "$EXEC_ARGS"\necho "triton=$TRITON_CACHE_DIR hub=$HF_HUB_CACHE" >> "$EXEC_ARGS"\n'
    env = _tar_zst({"opt/av/bin/reliquary": (executor.encode(), 0o755), "opt/py/marker": (b"py", 0o644)})
    (fixtures / "audit-env.tar.zst").write_bytes(env)
    (fixtures / "audit-env.sha256").write_text(f"{hashlib.sha256(env).hexdigest()}  audit-env.tar.zst\n")
    triton = fixtures / "triton" / f"{MODEL}@{REV}" / "sm90.tar.zst"
    triton.parent.mkdir(parents=True)
    triton.write_bytes(_tar_zst({"kernel.cubin": (b"cubin", 0o644)}))
    environ = {
        "PATH": f"{bin_dir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin", "HOME": str(tmp_path / "home"),
        "LOG": str(tmp_path / "hf.log"), "FIXTURES": str(fixtures), "EXEC_ARGS": str(tmp_path / "exec.args"),
        "AUDIT_ENV_REPO": "ReliquaryForge/reliquary-audit-env", "AUDIT_ENV_REVISION": "abc123",
        "RELIQUARY_MODEL": f"{MODEL}@{REV}", "RELIQUARY_CONTROL_URL": "https://control.test",
        "RELIQUARY_EXECUTOR_ID": "ox-1", "AUDIT_BOOT_ROOT": str(root), "AUDIT_BOOT_WORK": str(tmp_path / "work"),
        "HF_HUB_CACHE": str(tmp_path / "hub"),
    }
    return tmp_path, environ


def _boot(environ) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT)], env=environ, capture_output=True, text=True, timeout=60)


def test_downloads_run_in_parallel_then_exec_the_executor(card):
    tmp, environ = card
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    log = (tmp / "hf.log").read_text().splitlines()
    starts = [i for i, line in enumerate(log) if line.startswith("start ")]
    ends = [i for i, line in enumerate(log) if line.startswith("end")]
    assert len(starts) == 3 and max(starts) < min(ends)
    assert any(f"start download {MODEL} --revision {REV}" in line for line in log)
    assert any("audit-env.tar.zst" in line and "--revision abc123" in line for line in log)
    args = (tmp / "exec.args").read_text().splitlines()
    assert args[0].split() == EXECUTOR_ARGS
    assert args[1] == f"triton={tmp}/home/.triton/cache hub={tmp}/hub"
    assert (tmp / "home" / ".triton" / "cache" / "kernel.cubin").read_bytes() == b"cubin"


def test_a_digest_mismatch_stops_before_the_executor(card):
    tmp, environ = card
    (tmp / "fixtures" / "audit-env.sha256").write_text("0" * 64 + "  audit-env.tar.zst\n")
    done = _boot(environ)
    assert done.returncode == 3
    assert not (tmp / "exec.args").exists() and not (tmp / "root" / "opt").exists()


def test_a_missing_triton_cache_is_not_fatal(card):
    tmp, environ = card
    (tmp / "fixtures" / "triton" / f"{MODEL}@{REV}" / "sm90.tar.zst").unlink()
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    assert (tmp / "exec.args").read_text().splitlines()[0].split() == EXECUTOR_ARGS


def test_a_failed_weights_prefetch_leaves_the_weights_to_the_executor(card):
    # The executor fetches what is missing, under its own slow-download and disk guards.
    tmp, environ = card
    _exe(tmp / "bin" / "hf", '#!/bin/bash\ncase "$2" in Qwen/*) exit 1;; esac\n' + HF_STUB.split("\n", 1)[1])
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    assert (tmp / "exec.args").read_text().splitlines()[0].split() == EXECUTOR_ARGS


def test_the_executor_starts_before_the_weights_are_down(card):
    tmp, environ = card
    _exe(tmp / "bin" / "hf", '#!/bin/bash\ncase "$2" in Qwen/*) sleep 3;; esac\n' + HF_STUB.split("\n", 1)[1])
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    exec_time = (tmp / "exec.args").stat().st_mtime
    assert f"end {MODEL}" not in (tmp / "hf.log").read_text()
    for _ in range(100):  # the prefetch goes on under the executor
        if f"end {MODEL}" in (tmp / "hf.log").read_text():
            break
        time.sleep(0.1)
    assert f"end {MODEL}" in (tmp / "hf.log").read_text() and exec_time < (tmp / "hf.log").stat().st_mtime


@pytest.mark.parametrize("stub, code, said", [
    ('#!/bin/bash\ncase "$2" in ReliquaryForge/*) case "$3" in audit-env*) exit 1;; esac;; esac\n', 4,
     "audit-boot: the env download failed or hung"),
    ('#!/bin/bash\ncase "$2" in ReliquaryForge/*) case "$3" in audit-env*) sleep 30;; esac;; esac\n', 4,
     "audit-boot: the env download failed or hung"),
])
def test_an_env_download_that_fails_or_hangs_stops_the_boot_and_says_so(card, stub, code, said):
    tmp, environ = card
    _exe(tmp / "bin" / "hf", stub + HF_STUB.split("\n", 1)[1])
    environ["AUDIT_BOOT_DOWNLOAD_TIMEOUT"] = "3"
    done = _boot(environ)
    assert done.returncode == code and said in done.stderr
    assert not (tmp / "exec.args").exists()


def test_extraction_needs_no_zstd_binary(card, tmp_path):
    tmp, environ = card
    no_zstd = tmp_path / "nozstd"
    no_zstd.mkdir()
    for d in ("/usr/bin", "/bin"):
        for tool in os.listdir(d):
            if tool != "zstd" and not (no_zstd / tool).exists():
                (no_zstd / tool).symlink_to(os.path.join(d, tool))
    environ["PATH"] = f"{tmp / 'bin'}:{os.path.dirname(sys.executable)}:{no_zstd}"
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    assert (tmp / "root" / "opt" / "py" / "marker").read_bytes() == b"py"


def test_exec_override_and_phase_lines(card):
    tmp, environ = card
    environ["AUDIT_BOOT_EXEC"] = f"echo override > {tmp}/override"
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    assert (tmp / "override").read_text().strip() == "override" and not (tmp / "exec.args").exists()
    for phase in ("env", "triton", "extract", "total"):
        assert f"audit-boot phase={phase} secs=" in done.stdout


def test_a_corrupt_triton_cache_is_not_fatal(card):
    tmp, environ = card
    (tmp / "fixtures" / "triton" / f"{MODEL}@{REV}" / "sm90.tar.zst").write_bytes(b"not zstd")
    done = _boot(environ)
    assert done.returncode == 0, done.stderr
    assert (tmp / "exec.args").read_text().splitlines()[0].split() == EXECUTOR_ARGS
