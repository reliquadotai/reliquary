"""The images of a Harbor import, on the builder host: each task's published image mirrored into our registry,
or its ``environment/`` built, then pinned by digest (``harbor.declaration``).

A mirror is a registry-to-registry manifest copy (``crane copy``, as ``runbooks/image-mirror`` did for the SWE
locks): no pull into the builder's Docker, the ``linux/amd64`` manifest only, Docker Hub images read through
``mirror.gcr.io`` (Docker Hub's anonymous pull limit) and from Docker Hub when the mirror misses. Every digest is
read back from our registry (``crane digest``): Docker's containerd image store names the source's multi-platform
index in ``RepoDigests`` after a single-platform push, a digest our registry does not hold.

Each distinct source is done once: one published ref, or one environment content hash, however many tasks share
it. A build runs the dataset's own Dockerfile with no secret and our registry as its only destination, as a
customer package's build does (``image.DockerBuilder``); nothing of the dataset runs anywhere else.

    python -m reliquary.customer_env.harbor_images <dataset dir> --dataset owner/name -o declarations.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Sequence
from pathlib import Path

from reliquary.customer_env.harbor import HarborTask, ImageSource, declaration, image_name, read_dataset, tasks_body

Run = Callable[[Sequence[str]], subprocess.CompletedProcess]
BUILD_TIMEOUT_S = 3600
CRANE = "crane"
PLATFORM = "linux/amd64"
DOCKER_HUB_MIRROR = "mirror.gcr.io"


class ImageFailed(RuntimeError):
    """A task's image could not be mirrored or built: its tasks are refused."""


def _run(argv: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), capture_output=True, text=True, check=False, timeout=BUILD_TIMEOUT_S)


def _checked(run: Run, argv: list[str]) -> str:
    done = run(argv)
    if done.returncode != 0:
        raise ImageFailed(f"{argv[0]} {argv[1]} failed: {(done.stderr or done.stdout)[-500:]}")
    return done.stdout


def _pushed_digest(run: Run, target: str) -> str:
    """The digest our registry holds for ``target``: ``repo@sha256:...``."""
    digest = _checked(run, [CRANE, "digest", target]).strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ImageFailed(f"{target} names no digest in our registry")
    return f"{target.rsplit(':', 1)[0]}@{digest}"


def working_dir(run: Run, pinned: str) -> str | None:
    """The image's ``WORKDIR`` (its config's ``WorkingDir``), where Harbor runs the agent, the solution and the
    tests when the task names none; None when the image sets none."""
    try:
        config = json.loads(_checked(run, [CRANE, "config", pinned]) or "{}")
    except ValueError:
        raise ImageFailed(f"{pinned}: its config does not read") from None
    workdir = (config.get("config") or {}).get("WorkingDir") or None
    return workdir if isinstance(workdir, str) and workdir.startswith("/") else None


def _sources(ref: str) -> list[str]:
    """Where to copy ``ref`` from: a Docker Hub image through its mirror first, any other registry as named."""
    host, _, rest = ref.partition("/")
    if rest and ("." in host or ":" in host or host == "localhost") and host != "docker.io":
        return [ref]
    path = rest if host == "docker.io" else ref
    path = path if "/" in path else f"library/{path}"
    return [f"{DOCKER_HUB_MIRROR}/{path}", f"docker.io/{path}"]


def mirror(ref: str, target: str, *, run: Run = _run) -> str:
    failure = None
    for source in _sources(ref):
        done = run([CRANE, "copy", "--platform", PLATFORM, source, target])
        if done.returncode == 0:
            return _pushed_digest(run, target)
        failure = (done.stderr or done.stdout)[-500:]
    raise ImageFailed(f"crane copy failed: {failure}")


def build(context: str, target: str, *, run: Run = _run) -> str:
    """Build ``context`` into ``target``, unless our registry already holds ``target``: its tag is the context's
    content hash (``import_images``), so the image there was built from these very files (an interrupted import, a
    dataset synced again)."""
    held = run([CRANE, "digest", target])
    if held.returncode == 0 and re.fullmatch(r"sha256:[0-9a-f]{64}", (held.stdout or "").strip()):
        return f"{target.rsplit(':', 1)[0]}@{held.stdout.strip()}"
    _checked(run, ["docker", "build", "--quiet", "--pull", "--network", "default", "-t", target, context])
    _checked(run, ["docker", "push", "--quiet", target])
    return _pushed_digest(run, target)


def import_images(tasks: list[HarborTask], dataset: str, *, run: Run = _run,
                  jobs: int = 1) -> tuple[dict[str, str], list[dict], dict[str, str], dict[str, str | None]]:
    """{task key: our image digest}, the tasks refused for an image, {task key: our verifier image digest} for the
    tasks whose verifier has one, and {our image digest: its WORKDIR}. Each distinct source is mirrored or built
    once, ``jobs`` at a time."""
    sources: dict[str, tuple[HarborTask, ImageSource]] = {}
    for task in tasks:
        for image in (task.image, task.verifier_image):
            if image is not None:
                sources.setdefault(_source(image), (task, image))

    workdirs: dict[str, str | None] = {}

    def pin(task: HarborTask, image: ImageSource) -> str | ImageFailed:
        tag = re.sub(r"[^A-Za-z0-9_.-]", "-", (image.context_sha256 or image.ref or "")[:40]) or "x"
        target = f"{image_name(dataset, task, image)}:{tag[:128]}"
        try:
            pinned = mirror(image.ref, target, run=run) if image.ref else build(image.build, target, run=run)
            workdirs[pinned] = working_dir(run, pinned)
            return pinned
        except ImageFailed as exc:
            return exc
        except subprocess.TimeoutExpired as exc:
            return ImageFailed(f"timed out: {exc}")

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        done = dict(zip(sources, pool.map(lambda pair: pin(*pair), sources.values())))

    images, refused, verifiers = {}, [], {}
    for task in tasks:
        results = [done[_source(task.image)]] + ([done[_source(task.verifier_image)]] if task.verifier_image else [])
        failed = next((r for r in results if isinstance(r, ImageFailed)), None)
        if failed is not None:
            refused.append({"key": task.key, "reason": f"image: {failed}"[:300]})
            continue
        images[task.key] = results[0]
        if task.verifier_image:
            verifiers[task.key] = results[1]
    return images, refused, verifiers, workdirs


def _source(image: ImageSource) -> str:
    return image.ref or f"build:{image.context_sha256}"


def declarations(root: Path, dataset: str, *, run: Run = _run,
                 jobs: int = 1) -> tuple[list[dict], list[dict], dict[str, str]]:
    """The dataset's servable tasks as frozen declarations (indexed by position), the refused ones with their
    reason, and the reference solutions by task key (``solution/solve.sh``)."""
    tasks, refused = read_dataset(root)
    images, failed, verifiers, workdirs = import_images(tasks, dataset, run=run, jobs=jobs)
    refused += failed
    served = [t for t in tasks if t.key in images]
    lines = [declaration(task, index, images[task.key], verifiers.get(task.key),
                         image_workdir=workdirs.get(images[task.key]),
                         verifier_image_workdir=workdirs.get(verifiers.get(task.key)))
             for index, task in enumerate(served)]
    return lines, refused, {t.key: t.solution for t in served if t.solution}


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - a builder host's command
    parser = argparse.ArgumentParser(prog="python -m reliquary.customer_env.harbor_images", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset's downloaded directory")
    parser.add_argument("--dataset", required=True, help="owner/name, naming our image repositories")
    parser.add_argument("-o", "--output", type=Path, required=True, help="declarations.jsonl")
    parser.add_argument("--jobs", type=int, default=8, help="images mirrored or built at once")
    ns = parser.parse_args(argv)
    lines, refused, solutions = declarations(ns.root, ns.dataset, jobs=ns.jobs)
    ns.output.write_bytes(tasks_body(lines))
    ns.output.with_suffix(".solutions.json").write_text(json.dumps(solutions))
    print(json.dumps({"tasks": len(lines), "refused": refused[:50], "refused_count": len(refused),
                      "solutions": len(solutions)}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["ImageFailed", "build", "declarations", "import_images", "mirror"]
