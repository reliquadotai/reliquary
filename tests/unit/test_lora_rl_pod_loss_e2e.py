"""The pod-loss end-to-end script's pure checks, on fixtures in the real formats."""

import json

from scripts.lora_rl_pod_loss_e2e import (
    build_parser,
    check_hashes,
    check_kl,
    check_step_continuity,
    dead_span_near,
    gateway_lines,
    index_entry,
    index_hashes,
    kl_values,
    last_record_before,
    metric_rows,
    offer_candidates,
    offer_executor,
    parse_jsonl,
    parse_load_state,
    parse_restored,
    rows_after_kill,
    ssh_argv,
    trainer_pods,
)

SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64
PATH_10 = "tinker://3f9c2e1a-run/weights/000010"
# miles/tinker/restore.py: f"restored {tinker_path} commit={commit_id} sha256={hashes}", names sorted, joined by ","
RESTORED = (f"2026-12-15 10:31:02,114 INFO miles.tinker.restore: restored {PATH_10} commit=0123456789abcdef "
            f"sha256=adapter_state--.metadata:{SHA_A},adapter_state--__0_0.distcp:{SHA_B}")
# miles/tinker/core/service.py: f"load_state {payload['path']} load_optimizer={payload['optimizer']}"
LOAD_STATE = f"2026-12-15 10:31:05,002 INFO miles.tinker.core.service: load_state {PATH_10} load_optimizer=True"
# tinker_cookbook checkpoint_utils: {"name", **loop_state, **paths}; rl/train _loop_state: batch + cumulative_tokens
CHECKPOINTS = "\n".join(json.dumps(r) for r in [
    {"name": "000010", "batch": 10, "cumulative_tokens": {"sampled": 600000}, "discarded_tokens": {},
     "state_path": PATH_10, "sampler_path": "tinker://3f9c2e1a-run/sampler_weights/000010"},
    {"name": "000020", "batch": 20, "cumulative_tokens": {"sampled": 1200000}, "discarded_tokens": {},
     "state_path": "tinker://3f9c2e1a-run/weights/000020",
     "sampler_path": "tinker://3f9c2e1a-run/sampler_weights/000020"},
])
# reliquary/tinker_market/checkpoints.py OrderCheckpoints index document
INDEX = {"task_id": "order-tinker-0c7e", "closed_at": None, "stopped_at": None, "final_done": [],
         "final_reported": False, "models": {"3f9c2e1a-run": {
             "weights/000010": {"model_id": "3f9c2e1a-run", "kind": "weights", "name": "000010",
                                "commit_id": "0123456789abcdef", "created_at": 1.0, "ttl_seconds": None,
                                "committed_at": 2.0,
                                "files": [{"name": "adapter_state--.metadata", "size": 10, "sha256": SHA_A},
                                          {"name": "adapter_state--__0_0.distcp", "size": 20, "sha256": SHA_B}]}}}}


def rows(batches, kl=0.002):
    return [{"progress/batch": b, "optim/kl_sample_train_v1": kl, "tokens/cumulative/sampled": 60000 * b}
            for b in batches]


def test_parser_lists_the_subcommands():
    help_text = build_parser().format_help()
    for name in ("place", "wait-step", "kill-pod", "wait-resume", "verify"):
        assert name in help_text
    args = build_parser().parse_args(["wait-step", "12", "--order", "x"])
    assert (args.step, args.order) == (12, "x")


def test_restored_line_parses_with_its_hashes():
    got = parse_restored(RESTORED)
    assert got == {"path": PATH_10, "commit": "0123456789abcdef",
                   "sha256": {"adapter_state--.metadata": SHA_A, "adapter_state--__0_0.distcp": SHA_B}}
    assert parse_restored("restored tinker://m/weights/1 commit=xyz sha256=a:b") is None


def test_load_state_line_parses():
    assert parse_load_state(LOAD_STATE) == {"path": PATH_10, "load_optimizer": True}
    assert parse_load_state(LOAD_STATE.replace("True", "False"))["load_optimizer"] is False
    assert parse_load_state("load_state something else") is None


def test_gateway_lines_pick_the_checkpoint_path():
    other = RESTORED.replace("000010", "000020")
    found = gateway_lines("\n".join(["noise", other, RESTORED, LOAD_STATE]), PATH_10)
    assert found["restored"]["path"] == PATH_10 and found["load_state"]["load_optimizer"] is True
    assert gateway_lines(other, PATH_10) == {"restored": None, "load_state": None}


def test_restored_hashes_against_the_index():
    entry = index_entry(INDEX, PATH_10)
    restored = parse_restored(RESTORED)["sha256"]
    assert check_hashes(restored, index_hashes(entry)) is None
    assert "sha256 differs" in check_hashes({**restored, "adapter_state--.metadata": SHA_C}, index_hashes(entry))
    assert "missing" in check_hashes({"adapter_state--.metadata": SHA_A}, index_hashes(entry))
    assert check_hashes(restored, {}) == "the index lists no file"
    assert index_entry(INDEX, "tinker://3f9c2e1a-run/weights/000020") is None


def test_last_record_before_the_kill():
    records = parse_jsonl(CHECKPOINTS + "\n{not json\n" + json.dumps({"name": "x", "batch": 5}))
    assert last_record_before(records, 13)["name"] == "000010"
    assert last_record_before(records, 25)["name"] == "000020"
    assert last_record_before(records, 9) is None


def test_step_continuity():
    logged = rows(range(14)) + [{"test/eval": 1.0}] + rows([10, 11, 12, 13, 14])
    before = len(metric_rows(rows(range(14))))
    assert check_step_continuity(logged, before, 10) is None
    assert "first step after the kill is 10" in check_step_continuity(logged, before, 20)
    assert check_step_continuity(rows(range(14)), before, 10) == "no metrics row after the kill"


def test_step_continuity_after_a_rewound_metrics_file():
    # the resume moved the 13 pre-kill rows aside and kept batches 0-9, then re-did 10-12 and went on
    rewound = rows(range(14))
    cut = rows_after_kill(rewound, 13, 10, rewound=True)
    assert cut == 10 and check_step_continuity(rewound, cut, 10) is None
    assert rows_after_kill(rewound, 13, 10, rewound=False) == 13


def test_kl_within_three_times_the_median():
    before = kl_values(rows(range(9, 14), kl=0.002))
    assert check_kl(0.002, before) is None
    assert check_kl(0.0059, before) is None
    assert "outside 3x" in check_kl(0.0061, before)
    assert "outside 3x" in check_kl(0.0006, before)
    assert "has no" in check_kl(None, before)
    assert "only 4" in check_kl(0.002, before[:4])


def test_dead_span_within_120_s_of_the_kill():
    assert dead_span_near([[100.0, 200.0], [1000.0 + 25.0, 1400.0]], 1000.0) == [1025.0, 1400.0]
    assert dead_span_near([[1000.0 - 110.0, 1050.0]], 1000.0) == [890.0, 1050.0]
    assert dead_span_near([[1000.0 + 121.0, 1400.0]], 1000.0) is None
    assert dead_span_near([], 1000.0) is None


def test_ssh_targets():
    assert ssh_argv("ctrl-01")[0] == "ssh" and ssh_argv("ctrl-01")[-1] == "ctrl-01"
    assert ssh_argv("ssh root@1.2.3.4 -p 40301")[-3:] == ["root@1.2.3.4", "-p", "40301"]
    assert "UserKnownHostsFile=/dev/null" in ssh_argv("ssh root@1.2.3.4 -p 40301")
    assert "UserKnownHostsFile=/dev/null" not in ssh_argv("reliquary-admin@62.238.81.36")


def test_offers_and_pods():
    node = "0f4c8a52-1d7e-4b8e-9a3c-6e2f1b0d9c11"
    page = {"object": "list", "data": [
        {"object": "gpu_offer", "provider": "lium", "provider_offer_id": node, "tier": "secure", "gpu": "H200"},
        {"object": "gpu_offer", "provider": "lium", "provider_offer_id": "spot-node", "tier": "spot"},
        {"object": "gpu_offer", "provider": "vast", "provider_offer_id": "v1", "tier": "secure"}]}
    assert offer_candidates(page) == [f"lium:{node}:1"]
    assert offer_executor(f"lium:{node}:1") == node
    pods = [{"id": "p1", "pod_name": "rlq-fleet-prod-rt-0123456789abcdef0123", "status": "RUNNING",
             "executor_id": node, "ssh_connect_cmd": "ssh root@1.2.3.4 -p 2222"},
            {"id": "p2", "pod_name": "rlq-fleet-prod-rt-ffffffffffffffffffff", "status": "TERMINATED",
             "executor_id": node},
            {"id": "p3", "pod_name": "rlq-fleet-prod-ab12", "status": "RUNNING", "executor_id": node}]
    found = trainer_pods(pods, executor_id=node)
    assert [p["id"] for p in found] == ["p1"] and found[0]["ssh"] == "ssh root@1.2.3.4 -p 2222"
    assert trainer_pods(pods, exclude=["p1"]) == []


def test_async_step_counter_excludes_non_training_rows():
    rows = metric_rows([{"step": 88}, {"training_client/step": 0}, {"progress/batch": 1},
                        {"training_client/step": 2.5}, {"training_client/step": -1}])
    assert [r["progress/batch"] for r in rows] == [0, 1]
