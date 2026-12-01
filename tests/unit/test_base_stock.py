"""The base task's prompt stock: sources, filters, sampling and shards (tiny fake sources)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reliquary.base_task import sources as stock_sources
from reliquary.base_task.sources import StockSource
from reliquary.base_task.stock import build_stock
from reliquary.eval import prompt_source
from reliquary.eval.prompt_source import load_eval_rows, parse_eval_source
from reliquary.eval.protocol import validate_set

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee "
         "zulu amber basalt cobalt dune ember fjord granite harbor iris jasper kelp lagoon").split()


def _text(seed: int, length: int = 24) -> str:
    """A prompt whose word 3-grams share nothing with another seed's."""
    words = [WORDS[(seed * 7 + i * (seed % 5 + 1)) % len(WORDS)] for i in range(length)]
    return f"Task {seed}: " + " ".join(f"{w}{seed}" for w in words) + "."


def _source(name: str, domain: str, *, weight: float = 1.0, verifiable: bool = False,
            licence: str = "apache-2.0", pii_filter: bool = False) -> StockSource:
    def row_to_prompt(row):
        if verifiable and row.get("answer") is not None:
            return row["text"], {"answer": row["answer"]}
        return row["text"], None

    return StockSource(name=name, hf_repo=f"fake/{name}", split="train", domain=domain,
                       licence=licence, verifiable=verifiable, weight=weight,
                       row_to_prompt=row_to_prompt, pii_filter=pii_filter)


def _eval_sets(root: Path, prompts: list[str]) -> Path:
    directory = root / "evals" / "fake-eval"
    directory.mkdir(parents=True)
    rows = [{"problem_id": f"fake-eval-{i:06d}", "env": "x", "set_id": "fake-eval",
             "messages": [{"role": "user", "content": p}]} for i, p in enumerate(prompts)]
    (directory / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root / "evals"


def _build(tmp_path, sources, rows, *, total, weights, eval_prompts=("unrelated eval prompt",),
           seed=7, shard_size=200_000):
    return build_stock(tmp_path / "stock", total=total, seed=seed,
                       eval_sets=_eval_sets(tmp_path, list(eval_prompts)),
                       shard_size=shard_size, sources=sources,
                       open_rows=lambda source: iter(rows[source.name]),
                       domain_weights=weights)


def _all_rows(out: Path, name: str) -> list[dict]:
    manifest = json.loads((out / "manifest.json").read_text())
    rows = []
    for shard in manifest["shards"]:
        body = (out / shard["set_id"] / name).read_text()
        rows.extend(json.loads(line) for line in body.splitlines())
    return rows


def _prompts(out: Path) -> list[str]:
    return [row["messages"][0]["content"] for row in _all_rows(out, "prompts.jsonl")]


def test_excluded_licence_refused(tmp_path):
    for name in ("MegaScience", "SCP-116K", "APIGen-MT-5k", "xLAM-60k", "LMSYS-Chat-1M"):
        with pytest.raises(ValueError, match="excluded"):
            _build(tmp_path / name, [_source(name, "math")], {name: []}, total=1,
                   weights={"math": 1.0})
    with pytest.raises(ValueError, match="licence"):
        _build(tmp_path / "nc", [_source("some-nc-set", "math", licence="cc-by-nc-4.0")],
               {"some-nc-set": []}, total=1, weights={"math": 1.0})
    # The real table names no excluded source and no non-commercial licence.
    stock_sources.check_sources(stock_sources.SOURCES)


def test_exact_and_near_duplicates_dropped(tmp_path):
    base = _text(1, length=40)
    near = base.replace("Task 1:", "Task 1 -", 1)  # one token changed out of ~40
    rows = {"a": [{"text": base}, {"text": "  " + base.upper() + "\n"}, {"text": _text(2)}],
            "b": [{"text": near}, {"text": _text(3)}]}
    _build(tmp_path, [_source("a", "math", weight=0.5), _source("b", "math", weight=0.5)], rows,
           total=10, weights={"math": 1.0})
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    prompts = _prompts(tmp_path / "stock")
    assert sorted(prompts) == sorted([base, _text(2), _text(3)])
    assert manifest["dropped"]["exact_duplicate"] == 1
    assert manifest["dropped"]["near_duplicate"] == 1


def test_eval_13gram_dropped(tmp_path):
    shared = " ".join(f"tok{i}" for i in range(13))
    contaminated = f"Please solve this: {shared} and explain."
    short_twelve = "Solve " + " ".join(f"tok{i}" for i in range(12)) + " now."
    rows = {"a": [{"text": contaminated}, {"text": short_twelve}, {"text": _text(4)}]}
    _build(tmp_path, [_source("a", "math")], rows, total=10, weights={"math": 1.0},
           eval_prompts=[f"Eval: {shared}."])
    prompts = _prompts(tmp_path / "stock")
    assert contaminated not in prompts
    assert short_twelve in prompts and _text(4) in prompts
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    assert manifest["dropped"]["eval_overlap"] == 1


def test_pii_rows_dropped(tmp_path):
    pii = ["Write to me at jane.doe@example.com please",
           "Call me on +1 415 555 0132 tomorrow",
           "My key is sk-abcdEFGH1234ijklMNOP5678qrst, why does it fail?",
           "export AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE then run it",
           "token ghp_0123456789abcdefghijABCDEFGHIJ012345 leaked"]
    clean = ["How do I bake bread at home?", "Explain the water cycle in short."]
    rows = {"wildchat": [{"text": t} for t in pii + clean],
            # The filter is WildChat's: the same text elsewhere is kept.
            "other": [{"text": pii[0]}]}
    _build(tmp_path, [_source("wildchat", "chat", weight=0.5, pii_filter=True),
                      _source("other", "chat", weight=0.5)], rows,
           total=10, weights={"chat": 1.0})
    prompts = _prompts(tmp_path / "stock")
    assert sorted(prompts) == sorted(clean + [pii[0]])
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    assert manifest["dropped"]["pii"] == len(pii)


def _seven_domain_setup(per_source: int = 400):
    weights = dict(stock_sources.DOMAIN_WEIGHTS)
    sources, rows, seed = [], {}, 1000
    for domain in weights:
        for k in range(2):
            name = f"{domain}-{k}"
            sources.append(_source(name, domain, weight=0.5,
                                   verifiable=domain in ("math", "code", "science")))
            rows[name] = []
            for _ in range(per_source):
                seed += 1
                rows[name].append({"text": _text(seed), "answer": f"REF-{seed}-SECRET"})
    return sources, rows, weights


def test_weights_respected_within_2pct(tmp_path):
    sources, rows, weights = _seven_domain_setup()
    cards = _build(tmp_path, sources, rows, total=1000, weights=weights)
    counts: dict[str, int] = {}
    for card in cards:
        for domain, count in card["domains"].items():
            counts[domain] = counts.get(domain, 0) + count
    total = sum(counts.values())
    assert total == 1000
    for domain, weight in weights.items():
        assert abs(counts[domain] / total - weight) <= 0.02, domain
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    assert sum(manifest["counts"]["sources"].values()) == 1000
    assert manifest["counts"]["domains"] == counts


def test_short_domain_share_spread_over_the_others(tmp_path):
    sources, rows, weights = _seven_domain_setup(per_source=400)
    rows["tools-0"], rows["tools-1"] = rows["tools-0"][:10], rows["tools-1"][:10]  # 20 tools rows
    cards = _build(tmp_path, sources, rows, total=1000, weights=weights)
    counts: dict[str, int] = {}
    for card in cards:
        for domain, count in card["domains"].items():
            counts[domain] = counts.get(domain, 0) + count
    assert sum(counts.values()) == 1000  # the total is still met
    assert counts["tools"] == 20  # all the short domain has
    # The missing 20 go to the others in proportion to their weights.
    rest = 1 - weights["tools"]
    for domain, weight in weights.items():
        if domain != "tools":
            assert abs(counts[domain] - 1000 * weight / rest * (1 - 20 / 1000)) <= 1, domain
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    assert manifest["requested_total"] == 1000 and manifest["total"] == 1000
    recorded = manifest["domain_weights"]
    assert recorded["tools"] == {"requested": 0.04, "actual": 0.02}
    assert recorded["chat"]["requested"] == 0.30
    assert abs(recorded["chat"]["actual"] - counts["chat"] / 1000) < 1e-6


def test_shards_are_valid_eval_sets(tmp_path, monkeypatch):
    sources, rows, weights = _seven_domain_setup(per_source=60)
    cards = _build(tmp_path, sources, rows, total=300, weights=weights, shard_size=50)
    out = tmp_path / "stock"
    monkeypatch.setattr(prompt_source, "FETCHERS", [prompt_source._from_directory])
    monkeypatch.setenv(prompt_source.SETS_DIR_ENV, str(out))
    assert all(card["count"] <= 50 for card in cards)
    seen_n = set()
    for card in cards:
        source = parse_eval_source(card["prompt_source"])
        assert (source.set_id, source.count) == (card["set_id"], card["count"])
        loaded = load_eval_rows(source)
        assert len(loaded) == card["count"]
        set_card = json.loads((out / card["set_id"] / "set.json").read_text())
        assert set_card["n"] == card["n"]
        assert validate_set(set_card) is not None
        grading = [json.loads(line) for line in
                   (out / card["set_id"] / "grading.jsonl").read_text().splitlines()]
        assert [g["problem_id"] for g in grading] == [r["problem_id"] for r in loaded]
        verifiable = {g["reference"] is not None for g in grading}
        assert verifiable == {card["n"] == 4}  # one verifiability class per shard
        domains = {g["domain"] for g in grading}
        assert domains <= ({"math", "code", "science"} if card["n"] == 4 else
                           {"chat", "multilingual", "instruction_following", "tools"})
        seen_n.add(card["n"])
    assert seen_n == {1, 4}


def test_references_never_in_prompts_jsonl(tmp_path):
    sources, rows, weights = _seven_domain_setup(per_source=60)
    _build(tmp_path, sources, rows, total=300, weights=weights)
    out = tmp_path / "stock"
    manifest = json.loads((out / "manifest.json").read_text())
    for shard in manifest["shards"]:
        body = (out / shard["set_id"] / "prompts.jsonl").read_text()
        assert "SECRET" not in body and "reference" not in body
    assert any(g["reference"] for g in _all_rows(out, "grading.jsonl"))


def test_manifest_has_no_prompt_twice_across_shards(tmp_path):
    sources, rows, weights = _seven_domain_setup(per_source=60)
    # The same prompts offered again by a second source of another domain.
    rows["chat-1"] = rows["math-0"][:30] + rows["chat-1"][30:]
    cards = _build(tmp_path, sources, rows, total=300, weights=weights, shard_size=40)
    out = tmp_path / "stock"
    prompts = _prompts(out)
    assert len(prompts) == len(set(prompts)) == sum(card["count"] for card in cards)
    shas = [g["prompt_sha256"] for g in _all_rows(out, "grading.jsonl")]
    assert len(shas) == len(set(shas))
    manifest = json.loads((out / "manifest.json").read_text())
    assert [s["prompt_source"] for s in manifest["shards"]] == [c["prompt_source"] for c in cards]


def test_build_is_deterministic_and_refuses_a_full_directory(tmp_path):
    sources, rows, weights = _seven_domain_setup(per_source=60)
    first = _build(tmp_path / "a", sources, rows, total=300, weights=weights)
    second = _build(tmp_path / "b", sources, rows, total=300, weights=weights)
    assert [c["prompt_source"] for c in first] == [c["prompt_source"] for c in second]
    with pytest.raises(FileExistsError):
        _build(tmp_path / "a", sources, rows, total=300, weights=weights)


def test_cli_lists_the_manifest(tmp_path):
    from typer.testing import CliRunner

    from reliquary.cli.main import app

    sources, rows, weights = _seven_domain_setup(per_source=20)
    cards = _build(tmp_path, sources, rows, total=100, weights=weights)
    result = CliRunner().invoke(app, ["base-stock", "list", str(tmp_path / "stock")])
    assert result.exit_code == 0, result.output
    for card in cards:
        assert card["prompt_source"] in result.output


def test_source_table_and_row_schemas():
    from reliquary.base_task.stock import _check_weights

    _check_weights(stock_sources.SOURCES, stock_sources.DOMAIN_WEIGHTS)
    assert stock_sources.numina({"problem": "p", "answer": "3", "source": "amc_aime"}) is None
    assert stock_sources.numina({"problem": "p", "answer": "proof", "source": "aops"}) == ("p", None)
    assert stock_sources.numina({"problem": "p", "answer": "3", "source": "aops"}) == (
        "p", {"answer": "3"})
    chat = {"conversation": [{"role": "user", "content": "hi"},
                             {"role": "assistant", "content": "hello"}], "toxic": False}
    assert stock_sources.wildchat(chat) == ("hi", None)
    assert stock_sources.wildchat({**chat, "toxic": True}) is None
    contest = {"description": "d", "public_tests": {"input": ["1"], "output": ["2"]},
               "private_tests": {"input": ["3"], "output": ["4"]}}
    assert stock_sources.code_contests(contest) == (
        "d", {"tests": {"inputs": ["1", "3"], "outputs": ["2", "4"]}})
    mcq = {"messages": [{"role": "user", "content": "Q?\nA) x\nB) y"},
                        {"role": "assistant", "content": "Reasoning.\n\nThe Best Answer is B."}]}
    assert stock_sources.nemotron_science_mcq(mcq)[1]["answer"] == "B"
    rqa = {"messages": [{"role": "user", "content": "Put it inside \x08oxed{}."},
                        {"role": "assistant", "content": "So \\[\\boxed{\\frac{1}{2}}\\]"}]}
    prompt, reference = stock_sources.nemotron_science_rqa(rqa)
    assert prompt == "Put it inside \\boxed{}." and reference["answer"] == "\\frac{1}{2}"
    tools = {"messages": [{"role": "user", "content": "Check VIN 1F"}],
             "metadata": json.dumps({"tools": [{"type": "function", "function": {"name": "vin"}}]})}
    prompt, _ = stock_sources.nemotron_tool_calling(tools)
    assert '"name": "vin"' in prompt and prompt.endswith("Check VIN 1F")
    assert stock_sources.open_code_reasoning({"input": "q", "split": "test"}) is None
    assert stock_sources.nemotron_if_chat(
        {"messages": [{"role": "user", "content": "hi"}], "capability_target": "chat"}) is None


def test_source_without_a_row_schema_refused_before_streaming(tmp_path):
    stub = StockSource(name="later", hf_repo="fake/later", split="train", domain="math",
                       licence="apache-2.0", verifiable=True, weight=1.0,
                       row_to_prompt=stock_sources.unknown_schema("fake/later"))
    opened = []
    with pytest.raises(ValueError, match="no row schema"):
        build_stock(tmp_path / "stock", total=1, seed=1,
                    eval_sets=_eval_sets(tmp_path, ["e"]), sources=[_source("a", "chat"), stub],
                    open_rows=lambda source: opened.append(source.name) or iter(()),
                    domain_weights={"chat": 0.5, "math": 0.5})
    assert opened == []
    assert not any(getattr(s.row_to_prompt, "unknown_schema", False) for s in stock_sources.SOURCES)


def test_verifiable_math_and_science_prompts_ask_for_a_box(tmp_path):
    from reliquary.environment.openmathinstruct import _ANSWER_FORMAT_INSTRUCTION
    from reliquary.eval.sets import prompt_sha256

    def make(name, domain, weight, reference):
        return StockSource(name=name, hf_repo=f"fake/{name}", split="train", domain=domain,
                           licence="apache-2.0", verifiable=reference is not None, weight=weight,
                           row_to_prompt=lambda row: (row["text"], reference))

    sources = (make("m", "math", 1.0, {"answer": "4"}),
               make("s", "science", 0.5, {"answer": "x", "kind": "boxed"}),
               make("q", "science", 0.5, {"answer": "B", "kind": "mcq"}),
               make("c", "chat", 1.0, None))
    rows = {name: [{"text": _text(seed)}] for seed, name in enumerate("msqc", start=1)}
    out = tmp_path / "stock"
    _build(tmp_path, sources, rows, total=4, weights={"math": 0.4, "science": 0.4, "chat": 0.2})
    prompts, hashes = {}, {}
    for card in json.loads((out / "manifest.json").read_text())["shards"]:
        directory = out / card["set_id"]
        for line, graded in zip((directory / "prompts.jsonl").read_text().splitlines(),
                                (directory / "grading.jsonl").read_text().splitlines()):
            row = json.loads(line)
            prompts[row["env"]] = row["messages"][0]["content"]
            hashes[row["env"]] = json.loads(graded)["prompt_sha256"]
    assert prompts["m"] == _text(1) + _ANSWER_FORMAT_INSTRUCTION
    assert prompts["s"] == _text(2) + _ANSWER_FORMAT_INSTRUCTION
    assert prompts["q"] == _text(3)
    assert prompts["c"] == _text(4)
    assert all(hashes[k] == prompt_sha256(prompts[k]) for k in prompts)


def test_eval_files_without_13_grams_are_counted_and_logged(tmp_path, caplog):
    import logging

    evals = _eval_sets(tmp_path, [" ".join(f"tok{i}" for i in range(13))])
    hollow = evals / "hollow"
    hollow.mkdir()
    (hollow / "prompts.jsonl").write_text(json.dumps({"problem_id": "h-0", "prompt": "no messages here"}) + "\n")
    with caplog.at_level(logging.WARNING, logger="reliquary.base_task.stock"):
        build_stock(tmp_path / "stock", total=1, seed=7, eval_sets=evals, sources=[_source("a", "math")],
                    open_rows=lambda source: iter([{"text": _text(1)}]), domain_weights={"math": 1.0})
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    assert manifest["eval_sets_without_ngrams"] == ["hollow/prompts.jsonl"]
    assert any("hollow/prompts.jsonl" in r.getMessage() for r in caplog.records)


def test_rows_under_a_non_commercial_licence_are_dropped(tmp_path):
    rows = {"nemotron": [{"text": _text(1), "license": "cc-by-nc-4.0"},
                         {"text": _text(2), "license": "research only"},
                         {"text": _text(3), "license": "cc-by-4.0"},
                         {"text": _text(4)}]}
    _build(tmp_path, [_source("nemotron", "chat")], rows, total=10, weights={"chat": 1.0})
    assert sorted(_prompts(tmp_path / "stock")) == sorted([_text(3), _text(4)])
    manifest = json.loads((tmp_path / "stock" / "manifest.json").read_text())
    assert manifest["dropped"]["row_licence"] == 2
