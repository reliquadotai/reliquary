#!/bin/bash
# Boot an audit card on an image that does not hold the audit env (Lium's cached PyTorch image): download the env
# (docker/Dockerfile.audit-env, published by scripts/audit_env_publish.py), the model's weights and its Triton cache
# in parallel, check the env against its digest, unpack it at / and run the executor as the platform always did.
# The platform fetches this script from the env's pinned Hugging Face revision and checks its sha256 first.
#   in:  AUDIT_ENV_REPO, AUDIT_ENV_REVISION, RELIQUARY_MODEL (repo@revision), RELIQUARY_CONTROL_URL,
#        RELIQUARY_EXECUTOR_ID (and RELIQUARY_EXECUTOR_TOKEN, read by the executor)
#   opt: AUDIT_BOOT_EXEC (a command run instead of the executor), AUDIT_BOOT_ROOT (default /), AUDIT_BOOT_WORK,
#        AUDIT_BOOT_DOWNLOAD_TIMEOUT (seconds per download, default 600)
#   out: "audit-boot phase=<env|triton|extract|total> secs=<n>" lines; exit 3 on a digest mismatch, 4 when the env
#        download fails or hangs. The weights prefetch keeps running under the executor, which fetches what is
#        missing itself and so keeps its own slow-download and disk-room checks.
set -euo pipefail
start=$(date +%s)
root=${AUDIT_BOOT_ROOT:-/}
work=${AUDIT_BOOT_WORK:-/tmp/audit-boot}
model_repo=${RELIQUARY_MODEL%@*}
model_rev=${RELIQUARY_MODEL##*@}
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
# The executor reads the weights from the HF cache (corpus_audit_executor._cache_dir): the pod's volume when mounted.
if [ -z "${HF_HUB_CACHE:-}" ] && [ -d /workspace ] && [ -w /workspace ]; then export HF_HUB_CACHE=/workspace/hf/hub; fi
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${HOME:-/root}/.triton/cache}
mkdir -p "$work" "$TRITON_CACHE_DIR"
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ' || true)
triton_file="triton/${model_repo}@${model_rev}/sm${cap}.tar.zst"

dl_timeout=${AUDIT_BOOT_DOWNLOAD_TIMEOUT:-600}
timed() {  # name, command...: run it under the download timeout, then write its seconds to $work/<name>.secs
  local name=$1 t0; shift; t0=$(date +%s)
  timeout "$dl_timeout" "$@"
  echo $(( $(date +%s) - t0 )) > "$work/$name.secs"
}
timed env hf download "$AUDIT_ENV_REPO" audit-env.tar.zst audit-env.sha256 --revision "$AUDIT_ENV_REVISION" \
  --local-dir "$work" >/dev/null & env_pid=$!
# Never fatal: the executor downloads what is missing (sharing the blobs this one is fetching) under its own guards.
( timed weights hf download "$model_repo" --revision "$model_rev" || true ) >/dev/null 2>&1 &
# A model with no published cache compiles on its first forward: never fatal.
( timed triton hf download "$AUDIT_ENV_REPO" "$triton_file" --revision "$AUDIT_ENV_REVISION" --local-dir "$work" \
  >/dev/null 2>&1 || echo 0 > "$work/triton.secs" ) & triton_pid=$!
if ! wait "$env_pid"; then
  echo "audit-boot: the env download failed or hung (${dl_timeout}s); nothing ran" >&2
  exit 4
fi
if ! (cd "$work" && sha256sum --status -c audit-env.sha256); then
  echo "audit-boot: audit-env.tar.zst does not match audit-env.sha256" >&2
  exit 3
fi
unzst() {  # file, dir: unpack a tar.zst with zstd when the image has it, else with Python's zstandard
  if command -v zstd >/dev/null 2>&1; then
    zstd -dc -T0 "$1" | tar -x -C "$2"
  else
    python3 -c 'import zstandard' 2>/dev/null || python3 -m pip install -q zstandard >/dev/null 2>&1 \
      || python3 -m pip install -q --break-system-packages zstandard >/dev/null
    python3 - "$1" "$2" <<'PY'
import sys, tarfile, zstandard
with open(sys.argv[1], "rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        tar.extractall(sys.argv[2], filter="fully_trusted")    # the env is checked against its digest first
PY
  fi
}
t0=$(date +%s)
mkdir -p "$root"
unzst "$work/audit-env.tar.zst" "$root"
echo $(( $(date +%s) - t0 )) > "$work/extract.secs"
rm -f "$work/audit-env.tar.zst"
wait "$triton_pid" || true
if [ -f "$work/$triton_file" ] && ! unzst "$work/$triton_file" "$TRITON_CACHE_DIR" 2>/dev/null; then
  echo "audit-boot: the Triton cache did not unpack; the first forward compiles" >&2
fi
for phase in env triton extract; do echo "audit-boot phase=$phase secs=$(cat "$work/$phase.secs")"; done
echo "audit-boot phase=total secs=$(( $(date +%s) - start ))"
if [ -n "${AUDIT_BOOT_EXEC:-}" ]; then exec bash -c "$AUDIT_BOOT_EXEC"; fi
exec "$root/opt/av/bin/reliquary" corpus audit-executor --eval --control "$RELIQUARY_CONTROL_URL" \
  --executor-id "$RELIQUARY_EXECUTOR_ID"
