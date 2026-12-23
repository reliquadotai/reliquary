"""Every `reliquary ...` command and `python -m reliquary...` module a file of docker/ (or a root Dockerfile) runs
exists. No workflow builds the service image, so a command removed from the CLI broke its build unseen."""

import ast
import importlib.util
import re
from pathlib import Path

import click
import pytest
import typer

from reliquary.cli.main import app

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted([*(p for p in (ROOT / "docker").rglob("*") if p.is_file()), *ROOT.glob("Dockerfile*")])

# The program itself: `reliquary` or `.../bin/reliquary`, never a path, an image or a user that holds the name.
_COMMAND = re.compile(r"(?:^|[\s;&|(=]|bin/)reliquary((?:[ \t]+[a-z][a-z0-9-]*(?![^\s;&|)]))+)", re.M)
_MODULE = re.compile(r"python[\d.]*(?:[ \t]+-[A-Za-z]+)*?[ \t]+-m[ \t]+(reliquary[\w.]*)")


def _launched(text):
    """(CLI command words, modules) the text runs: comments dropped, continued lines joined, exec arrays as words."""
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    text = re.sub(r"\\\n", " ", text)
    text = re.sub(r"""["',\[\]]""", " ", text)
    return [m.group(1).split() for m in _COMMAND.finditer(text)], _MODULE.findall(text)


def _command_refusal(words):
    command = typer.main.get_command(app)
    for word in words:
        if not isinstance(command, click.Group) and not hasattr(command, "commands"):
            return None  # a command's own arguments
        if word not in command.commands:
            return f"no such command: reliquary {' '.join(words)} ({word})"
        command = command.commands[word]
    return f"reliquary {' '.join(words)} is a group, not a command" if hasattr(command, "commands") else None


def _module_refusal(name):
    try:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.submodule_search_locations is not None:
            spec = importlib.util.find_spec(f"{name}.__main__")
            return None if spec is not None else f"package {name} has no __main__"
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        return f"no such module: {name}"
    # Without a __main__ block, `python -m` runs nothing and exits 0.
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    runs = any(isinstance(node, ast.If) and "__name__" in ast.unparse(node.test) for node in tree.body)
    return None if runs else f"module {name} runs nothing"


def _refusals(text):
    commands, modules = _launched(text)
    return [r for r in (*map(_command_refusal, commands), *map(_module_refusal, modules)) if r]


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_what_a_docker_file_runs_exists(path):
    assert _refusals(path.read_text(encoding="utf-8")) == []


def test_the_known_launches_are_read():
    """The reading above finds them in each form: a RUN, an exec array, a script, a unit, a compose file."""
    commands, modules = set(), set()
    for path in FILES:
        found = _launched(path.read_text(encoding="utf-8"))
        commands |= {" ".join(words) for words in found[0]}
        modules |= set(found[1])
    assert {"validate", "mine-tinker", "corpus audit-executor", "rl supervise", "ledger scan",
            "ledger pay-auto"} <= commands
    assert {"reliquary.validator.order_control_check", "reliquary.environment.grader.server",
            "reliquary.environment.grader.remote", "reliquary.signer.server",
            "reliquary.signer.payout_server"} <= modules


@pytest.mark.parametrize("line", [
    "RUN python -m pip check \\\n && reliquary corpus order-control-check",
    'CMD ["reliquary", "corpus", "order-control"]',
    "ExecStart=/usr/local/bin/reliquary proof-worker --port 1",
    'ENTRYPOINT ["python", "-m", "reliquary.validator.gone"]',
    "RUN python -m reliquary.gone.server",
    "RUN python -m reliquary.constants",
    "RUN reliquary corpus --help",
])
def test_a_launch_of_nothing_is_refused(line):
    assert len(_refusals(line)) == 1


def test_a_path_a_user_or_a_comment_is_not_a_launch():
    assert _launched("COPY reliquary ./reliquary\n# reliquary corpus gone\nRUN useradd -m reliquary; fi\n"
                     "RUN chown x /opt/reliquary /home/miner\nimage: ghcr.io/reliquadotai/reliquary-validator:latest"
                     ) == ([], [])
