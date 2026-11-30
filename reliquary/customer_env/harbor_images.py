"""The images of a Harbor import, on the builder host: each task's published image mirrored into our registry,
or its ``environment/`` built, then pinned by digest (``harbor.declaration``).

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
from collections.abc import Callable, Sequence
from pathlib import Path

from reliquary.customer_env.harbor import HarborTask, ImageSource, declaration, image_name, read_dataset, tasks_body

Run = Callable[[Sequence[str]], subprocess.CompletedProcess]
BUILD_TIMEOUT_S = 3600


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
    """The digest our registry holds for ``target`` once pushed: ``repo@sha256:...``."""
    out = _checked(run, ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", target])
    repo = target.rsplit(":", 1)[0]
    for name in json.loads(out or "[]") or []:
        if name.startswith(repo + "@sha256:") and re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", name):
            return name
    raise ImageFailed(f"{target} was pushed but names no digest in our registry")


def mirror(ref: str, target: str, *, run: Run = _run) -> str:
    _checked(run, ["docker", "pull", "--quiet", ref])
    _checked(run, ["docker", "tag", ref, target])
    _checked(run, ["docker", "push", "--quiet", target])
    return _pushed_digest(run, target)


def build(context: str, target: str, *, run: Run = _run) -> str:
    _checked(run, ["docker", "build", "--quiet", "--pull", "--network", "default", "-t", target, context])
    _checked(run, ["docker", "push", "--quiet", target])
    return _pushed_digest(run, target)


def import_images(tasks: list[HarborTask], dataset: str, *,
                  run: Run = _run) -> tuple[dict[str, str], list[dict], dict[str, str]]:
    """{task key: our image digest}, the tasks refused for an image, and {task key: our verifier image digest} for
    the tasks whose verifier has one; each source done once."""
    done: dict[str, str | ImageFailed] = {}

    def pinned(task: HarborTask, image: ImageSource) -> str | ImageFailed:
        source = image.ref or f"build:{image.context_sha256}"
        if source not in done:
            tag = re.sub(r"[^A-Za-z0-9_.-]", "-", (image.context_sha256 or image.ref or "")[:40]) or "x"
            target = f"{image_name(dataset, task, image)}:{tag[:128]}"
            try:
                done[source] = (mirror(image.ref, target, run=run) if image.ref
                                else build(image.build, target, run=run))
            except (ImageFailed, subprocess.TimeoutExpired) as exc:
                done[source] = exc if isinstance(exc, ImageFailed) else ImageFailed(f"timed out: {exc}")
        return done[source]

    images, refused, verifiers = {}, [], {}
    for task in tasks:
        results = [pinned(task, task.image)] + ([pinned(task, task.verifier_image)] if task.verifier_image else [])
        failed = next((r for r in results if isinstance(r, ImageFailed)), None)
        if failed is not None:
            refused.append({"key": task.key, "reason": f"image: {failed}"[:300]})
            continue
        images[task.key] = results[0]
        if task.verifier_image:
            verifiers[task.key] = results[1]
    return images, refused, verifiers


def declarations(root: Path, dataset: str, *, run: Run = _run) -> tuple[list[dict], list[dict], dict[str, str]]:
    """The dataset's servable tasks as frozen declarations (indexed by position), the refused ones with their
    reason, and the reference solutions by task key (``solution/solve.sh``)."""
    tasks, refused = read_dataset(root)
    images, failed, verifiers = import_images(tasks, dataset, run=run)
    refused += failed
    served = [t for t in tasks if t.key in images]
    lines = [declaration(task, index, images[task.key], verifiers.get(task.key)) for index, task in enumerate(served)]
    return lines, refused, {t.key: t.solution for t in served if t.solution}


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - a builder host's command
    parser = argparse.ArgumentParser(prog="python -m reliquary.customer_env.harbor_images", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset's downloaded directory")
    parser.add_argument("--dataset", required=True, help="owner/name, naming our image repositories")
    parser.add_argument("-o", "--output", type=Path, required=True, help="declarations.jsonl")
    ns = parser.parse_args(argv)
    lines, refused, solutions = declarations(ns.root, ns.dataset)
    ns.output.write_bytes(tasks_body(lines))
    ns.output.with_suffix(".solutions.json").write_text(json.dumps(solutions))
    print(json.dumps({"tasks": len(lines), "refused": refused[:50], "refused_count": len(refused),
                      "solutions": len(solutions)}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["ImageFailed", "build", "declarations", "import_images", "mirror"]
