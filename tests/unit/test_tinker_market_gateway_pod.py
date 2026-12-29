import hashlib

import pytest

from reliquary.tinker_market import gateway_pod

ENV = {"RELIQUARY_RL_TRAINER_URL": "https://v.example/rl/order-tinker-t1/", "RELIQUARY_RL_TRAINER_TOKEN": "tok",
       "RELIQUARY_TINKER_PUBLIC_URL": "https://pod.example/",
       "RELIQUARY_TINKER_API_KEY_SHA256S": hashlib.sha256(b"k").hexdigest()}
CONFIG = {"task_id": "order-tinker-t1", "model_id": "Qwen/Qwen3-8B", "api_key_sha256s": []}
KEYS = "RELIQUARY_TINKER_API_KEY_SHA256S"


def test_the_pod_takes_the_hosted_trainer_pods_variables():
    pod = gateway_pod.pod_settings(ENV)
    assert pod["trainer_url"] == "https://v.example/rl/order-tinker-t1" and pod["public_url"] == "https://pod.example"
    for name in (n for n in ENV if n != KEYS):      # the key list may be absent (pod_keys checks the union)
        with pytest.raises(ValueError, match=name):
            gateway_pod.pod_settings({k: v for k, v in ENV.items() if k != name})


def test_the_config_comes_from_its_market_with_the_executor_token():
    seen = {}

    class Reply:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"task_id": "order-tinker-t1", "model_id": "Qwen/Qwen3-8B", "model_revision": "a" * 40}

    def get(url, headers, timeout):
        seen.update(url=url, headers=headers)
        return Reply()

    config = gateway_pod.read_config(gateway_pod.pod_settings(ENV), get=get)
    assert config["model_id"] == "Qwen/Qwen3-8B"
    assert seen == {"url": "https://v.example/rl/order-tinker-t1/trainer/tinker/config",
                    "headers": {"Authorization": "Bearer tok"}}


def test_the_pod_defaults_the_registry_lora_tp():
    assert gateway_pod.gateway_defaults("Qwen/Qwen3.8-27B")["RELIQUARY_MILES_TP"] == "2"
    assert gateway_pod.gateway_defaults("Qwen/Qwen3.5-9B")["RELIQUARY_MILES_TP"] == "1"
    assert gateway_pod.gateway_defaults("someone/unlisted")["RELIQUARY_MILES_TP"] == "1"
    assert gateway_pod.gateway_defaults("Qwen/Qwen3.8-27B")["RELIQUARY_MILES_MODEL_TYPE"] == "qwen3.8-27B"


def test_the_gateway_runs_in_lora_mode_against_its_market():
    pod = gateway_pod.pod_settings(ENV)
    settings = {"python": "py", "launcher": "run.py", "model_type": "qwen3-8B", "tp": 1, "gpus": 1, "port": 10613,
                "output_dir": "/out", "extra_args": ""}
    cmd = gateway_pod.gateway_command("/m", settings, pod, {"model_id": "Qwen/Qwen3-8B", "max_lora_rank": 16,
                                                             "task_id": "order-tinker-t1"})
    assert cmd[:5] == ["py", "run.py", "serve", "--mode", "lora"]
    assert cmd[cmd.index("--lora-rank") + 1] == "16" and cmd[cmd.index("--n-adapters") + 1] == "4"
    extra = cmd[cmd.index("--extra-args") + 1]
    assert "--tinker-market-url https://v.example/rl/order-tinker-t1/trainer" in extra
    assert "--tinker-public-url https://pod.example" in extra
    assert "--tinker-task-id order-tinker-t1" in extra                 # its checkpoint keys' task, not parsed from the URL
    env = gateway_pod.gateway_env(pod, ENV, CONFIG)
    assert env["RELIQUARY_TINKER_MARKET_TOKEN"] == "tok" and len(env["RELIQUARY_TINKER_NONCE_SECRET"]) == 64
    assert gateway_pod.gateway_env(pod, ENV, CONFIG)["RELIQUARY_TINKER_NONCE_SECRET"] != \
        env["RELIQUARY_TINKER_NONCE_SECRET"]


def test_the_tunnel_token_stays_out_of_the_gateway_and_off_the_command_line():
    pod = gateway_pod.pod_settings(ENV | {"RELIQUARY_TINKER_TUNNEL_TOKEN": "secret-tunnel"})
    assert pod["tunnel_token"] == "secret-tunnel"
    env = gateway_pod.gateway_env(pod, ENV | {"RELIQUARY_TINKER_TUNNEL_TOKEN": "secret-tunnel"}, CONFIG)
    assert "RELIQUARY_TINKER_TUNNEL_TOKEN" not in env and env["RELIQUARY_TINKER_MARKET_TOKEN"] == "tok"
    assert "secret-tunnel" not in " ".join(gateway_pod.tunnel_command())
    assert gateway_pod.pod_settings(ENV)["tunnel_token"] is None


def test_the_pod_beats_while_its_gateway_lives():
    calls, beats = [], iter([True, True, True, False])

    class Reply:
        status_code = 200

        def raise_for_status(self):
            if len(calls) == 2:
                raise RuntimeError("market down")

        def json(self):
            return {"model_id": "Qwen/Qwen3-8B"}

    def get(url, headers, timeout):
        calls.append(url)
        return Reply()

    gateway_pod.keep_alive(gateway_pod.pod_settings(ENV) | {"internal_token": "itok"}, lambda: next(beats), get=get, sleep=lambda s: None)
    assert len(calls) == 3, "a failed beat does not stop the next"


def test_a_rented_pod_reaches_its_task_through_the_front_root_and_its_task_id():
    env = ENV | {"RELIQUARY_RL_TRAINER_URL": "https://v.example/", "RELIQUARY_TASK_ID": "order-tinker-t1"}
    assert gateway_pod.pod_settings(env)["trainer_url"] == "https://v.example/rl/order-tinker-t1"
    assert gateway_pod.pod_settings(ENV | {"RELIQUARY_TASK_ID": "order-tinker-t1"})["trainer_url"] == \
        "https://v.example/rl/order-tinker-t1", "a URL that already names the task is kept"


class Reply:
    def __init__(self, body=None, status_code=200):
        self.body = body or {}
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.body


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


def test_a_starting_pod_waits_for_its_market_to_know_its_order():
    """The pod is rented as soon as the order is placed; the base market reads it minutes later (404 until then,
    seen in production): the pod asks again instead of exiting, through a market blip too."""
    import httpx

    replies = iter([Reply(status_code=404), httpx.ConnectError("down"), Reply(status_code=503),
                    Reply({"task_id": "order-tinker-t1", "model_id": "Qwen/Qwen3-8B"})])

    def get(url, headers, timeout):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    clock = Clock()
    config = gateway_pod.read_config(gateway_pod.pod_settings(ENV), get=get, sleep=clock.sleep, clock=clock)
    assert config["model_id"] == "Qwen/Qwen3-8B"
    assert clock.slept == [gateway_pod.CONFIG_RETRY_S] * 3


def test_a_refused_token_or_a_long_absence_still_fails_the_start():
    clock = Clock()
    with pytest.raises(RuntimeError, match="401"):
        gateway_pod.read_config(gateway_pod.pod_settings(ENV), get=lambda *a, **k: Reply(status_code=401),
                                sleep=clock.sleep, clock=clock)
    assert clock.slept == [], "a refused token is not retried"
    clock = Clock()
    with pytest.raises(RuntimeError, match="404"):
        gateway_pod.read_config(gateway_pod.pod_settings(ENV), get=lambda *a, **k: Reply(status_code=404),
                                wait_s=60, sleep=clock.sleep, clock=clock)
    assert clock.now >= 60 and len(clock.slept) == 4


def test_a_heartbeat_never_waits():
    clock = Clock()
    with pytest.raises(RuntimeError, match="404"):
        gateway_pod.read_config(gateway_pod.pod_settings(ENV), get=lambda *a, **k: Reply(status_code=404),
                                wait_s=0, sleep=clock.sleep, clock=clock)
    assert clock.slept == []


def _run_keep_alive(configs, post, passes):
    beats, reads = iter([True] * passes + [False]), iter(configs)

    def get(url, headers, timeout):
        return Reply(next(reads))

    gateway_pod.keep_alive(gateway_pod.pod_settings(ENV) | {"internal_token": "itok"}, lambda: next(beats), get=get, post=post,
                           gateway_url="http://127.0.0.1:8000", sleep=lambda s: None)


def test_a_stopped_config_triggers_one_final_save_and_reports_it():
    posts = []

    def post(url, **kw):
        posts.append((url, kw.get("json"), kw["timeout"], kw.get("headers")))
        return Reply({"model_ids": ["m1", "m2"]}) if url.endswith("/internal/final_save") else Reply({})

    live, stopped = {"model_id": "Qwen/Qwen3-8B"}, {"model_id": "Qwen/Qwen3-8B", "stopped": True}
    _run_keep_alive([live, stopped, stopped, stopped], post, 4)
    assert [p[0] for p in posts] == ["http://127.0.0.1:8000/internal/final_save",
                                     "https://v.example/rl/order-tinker-t1/trainer/tinker/checkpoints/final-done"]
    assert posts[0][2] == 300
    assert posts[0][3] == {"Authorization": "Bearer itok"}
    assert posts[1][1] == {"model_ids": ["m1", "m2"]}


def test_a_failed_final_save_is_retried_on_the_next_beat():
    posts = []

    def post(url, **kw):
        posts.append(url)
        if len(posts) == 1:
            raise RuntimeError("gateway down")
        return Reply({"model_ids": ["m1"]})

    stopped = {"model_id": "Qwen/Qwen3-8B", "stopped": True}
    _run_keep_alive([stopped] * 4, post, 4)
    assert len(posts) == 3 and posts[0] == posts[1]


def test_a_failed_final_done_is_retried_without_saving_again():
    posts = []

    def post(url, **kw):
        posts.append(url)
        if url.endswith("/final-done") and posts.count(url) == 1:
            raise RuntimeError("market down")
        return Reply({"model_ids": ["m1"]})

    stopped = {"model_id": "Qwen/Qwen3-8B", "stopped": True}
    _run_keep_alive([stopped] * 4, post, 4)
    assert [u.rsplit("/", 1)[-1] for u in posts] == ["final_save", "final-done", "final-done"]


def test_the_gateway_env_carries_the_internal_token():
    pod = gateway_pod.pod_settings(ENV) | {"internal_token": "itok"}
    assert gateway_pod.gateway_env(pod, ENV, CONFIG)["RELIQUARY_TINKER_INTERNAL_TOKEN"] == "itok"


def test_managed_pod_gateway_gets_only_loop_key():
    env = ENV | {KEYS: ""}
    pod = gateway_pod.pod_settings(env)                  # present but empty: a managed order's pod
    assert gateway_pod.pod_keys(env, {"api_key_sha256s": ["ab" * 32]}) == "ab" * 32
    assert gateway_pod.gateway_env(pod, env, {"api_key_sha256s": ["ab" * 32]})[KEYS] == "ab" * 32


def test_pod_refuses_empty_key_list():
    with pytest.raises(RuntimeError, match="no API key for the gateway"):
        gateway_pod.pod_keys({KEYS: ""}, {"api_key_sha256s": []})
    with pytest.raises(RuntimeError, match="no API key for the gateway"):
        gateway_pod.pod_keys({KEYS: " , "}, {})
    with pytest.raises(RuntimeError):
        gateway_pod.pod_keys({KEYS: ""}, {"api_key_sha256s": "ab" * 32})     # a string is not a list
    with pytest.raises(RuntimeError, match="no API key for the gateway"):
        gateway_pod.gateway_env(gateway_pod.pod_settings(ENV | {KEYS: ""}), ENV | {KEYS: ""}, {"api_key_sha256s": []})


def test_byol_pod_keeps_customer_key():
    assert gateway_pod.pod_keys({KEYS: "cd" * 32}, {"api_key_sha256s": []}) == "cd" * 32
    assert gateway_pod.pod_keys({KEYS: "cd" * 32}, {"api_key_sha256s": ["ab" * 32, "cd" * 32]}) == \
        "cd" * 32 + "," + "ab" * 32


def test_an_absent_key_variable_is_an_empty_one():
    # Lium may drop an empty variable: absent reads as empty, and the union still fails closed
    absent = {k: v for k, v in ENV.items() if k != KEYS}
    pod = gateway_pod.pod_settings(absent)
    assert gateway_pod.pod_keys(absent, {"api_key_sha256s": ["ab" * 32]}) == "ab" * 32
    assert gateway_pod.gateway_env(pod, absent, {"api_key_sha256s": ["ab" * 32]})[KEYS] == "ab" * 32
    with pytest.raises(RuntimeError, match="no API key for the gateway"):
        gateway_pod.pod_keys(absent, {"api_key_sha256s": []})
    with pytest.raises(RuntimeError, match="no API key for the gateway"):
        gateway_pod.gateway_env(pod, absent, {})


def test_a_closed_familys_running_gateway_keeps_its_model_type():
    # Closing a family stops new Tinker orders, not a running market: its gateway still boots with its Miles type.
    from reliquary.models.registry import family_by_id
    from reliquary.tinker_market.task import TINKER_BASE_MODELS

    assert family_by_id("qwen3-8b").tasks["rl_lora"] == "closed"
    assert "Qwen/Qwen3-8B" not in TINKER_BASE_MODELS
    assert gateway_pod.gateway_defaults("Qwen/Qwen3-8B")["RELIQUARY_MILES_MODEL_TYPE"] == "qwen3-8B"


def test_qwen4_gateway_defaults_replay_args():
    d = gateway_pod.gateway_defaults("Qwen/Qwen4-35B-A3B")
    assert d == {"RELIQUARY_MILES_TP": "1", "RELIQUARY_MILES_EP": "2", "RELIQUARY_MILES_MODEL_TYPE": "qwen4-35B-A3B",
                 "RELIQUARY_MILES_EXTRA_ARGS": "--megatron-to-hf-mode raw --target-modules attn,mlp "
                                               "--max-tokens-per-gpu 65536 --recompute-granularity full "
                                               "--recompute-method uniform --recompute-num-layers 1 "
                                               "--log-probs-backend fused --use-rollout-routing-replay --tinker-routing 40,8,256 "
                                               "--tinker-routing-stats-epsilon 0.1"}


def test_native_lora_args_come_from_the_registry():
    from reliquary.models.registry import FAMILIES

    native = [f for f in FAMILIES if f.lora is not None and f.lora.native_targets]
    assert [f.id for f in native] == ["qwen4-35b-a3b"]
    assert native[0].lora.native_targets == "attn,mlp"


def test_qwen4_gateway_command_runs_native_lora_on_attn_mlp_and_an_env_cannot_drop_it():
    from reliquary.trainer import miles_gateway

    env = {"RELIQUARY_MILES_LAUNCHER": "run.py", "RELIQUARY_MILES_OUTPUT_DIR": "/out", "RELIQUARY_MILES_GPUS": "2"}
    pod = gateway_pod.pod_settings(ENV)
    for given in (None, "--foo", "--target-modules attn,mlp,unembed"):
        pod_env = env if given is None else {**env, "RELIQUARY_MILES_EXTRA_ARGS": given}
        for model, native in (("Qwen/Qwen4-35B-A3B", True), ("Qwen/Qwen3.5-9B", False)):
            settings = miles_gateway.miles_settings(gateway_pod.pod_miles_env(model, pod_env), base_model=model)
            cmd = gateway_pod.gateway_command("/m", settings, pod, {"model_id": model, "max_lora_rank": 32,
                                                                     "task_id": "order-tinker-t1"})
            extra = cmd[cmd.index("--extra-args") + 1]
            assert ("--megatron-to-hf-mode raw --target-modules attn,mlp" in extra) is native
            if native:
                # argparse keeps the last value: the registry's comes after the env's
                assert extra.rindex("--target-modules attn,mlp") > extra.find("unembed")
                assert extra.count("--megatron-to-hf-mode raw") == 1
            else:
                assert "--megatron-to-hf-mode" not in extra


def test_v1_gateway_defaults_unchanged():
    assert gateway_pod.gateway_defaults("Qwen/Qwen3.5-9B")["RELIQUARY_MILES_EXTRA_ARGS"] == ""


def test_qwen4_replay_args_reach_the_launcher_command():
    from reliquary.trainer import miles_gateway

    env = {"RELIQUARY_MILES_LAUNCHER": "run.py", "RELIQUARY_MILES_OUTPUT_DIR": "/out", "RELIQUARY_MILES_GPUS": "2"}
    pod = gateway_pod.pod_settings(ENV)
    for model, present in (("Qwen/Qwen4-35B-A3B", True), ("Qwen/Qwen3.5-9B", False)):
        settings = miles_gateway.miles_settings({**gateway_pod.gateway_defaults(model), **env}, base_model=model)
        cmd = gateway_pod.gateway_command("/m", settings, pod, {"model_id": model, "max_lora_rank": 32,
                                                                 "task_id": "order-tinker-t1"})
        extra = cmd[cmd.index("--extra-args") + 1]
        assert ("--use-rollout-routing-replay" in extra and "--tinker-routing 40,8,256" in extra) is present


def test_qwen4_loop_model_string_is_the_tokenizer_redirect_key(tmp_path):
    from reliquary.admin.training import lora_loop_row
    from reliquary.lora_rl.loop import LoopSpec
    from reliquary.models.registry import family_by_id
    from reliquary.tinker_market.task import build_tinker_task_entry

    fam = family_by_id("qwen4-35b-a3b")
    repo = fam.bases[0].repo
    lora = {"environments": [{"name": "a", "share_bps": 10000, "max_new_tokens": 512, "thinking": True}],
            "training": {"group_size": 8, "groups_per_batch": 16, "learning_rate": 1e-5, "lora_rank": 16,
                         "max_completion_tokens": 4096, "temperature": 0.9},
            "renderer": fam.lora.renderer_thinking, "gateway_url": "https://tinker-t1.example"}
    entry = build_tinker_task_entry(task_id="order-tinker-t1", job_id="order-tinker-t1", model_id=repo,
                                    model_revision=fam.bases[0].revision, cap=0.05,
                                    overrides={"training_order": {"mode": "lora", "lora": lora, "deadline_at": 9e9}})
    spec = LoopSpec.from_admin(lora_loop_row(entry), log_root=tmp_path)
    assert spec.model == "Qwen/Qwen4-35B-A3B"
    pytest.importorskip("tinker_cookbook")
    from reliquary.lora_rl import renderer_qwen4
    from reliquary.lora_rl.loop import cookbook_config

    assert renderer_qwen4.MODEL == spec.model
    assert spec.renderer in (renderer_qwen4.THINKING, renderer_qwen4.NO_THINKING)
    config = cookbook_config(spec)
    assert config.model_name == spec.model
    assert config.dataset_builder.model_name_for_tokenizer == spec.model


def test_a_pod_env_with_extra_args_keeps_the_replay_args():
    from reliquary.trainer import miles_gateway

    env = {"RELIQUARY_MILES_LAUNCHER": "run.py", "RELIQUARY_MILES_OUTPUT_DIR": "/out", "RELIQUARY_MILES_GPUS": "2",
           "RELIQUARY_MILES_EXTRA_ARGS": "--foo"}
    pod = gateway_pod.pod_settings(ENV)
    model = "Qwen/Qwen4-35B-A3B"
    settings = miles_gateway.miles_settings(gateway_pod.pod_miles_env(model, env), base_model=model)
    cmd = gateway_pod.gateway_command("/m", settings, pod, {"model_id": model, "max_lora_rank": 32,
                                                             "task_id": "order-tinker-t1"})
    extra = cmd[cmd.index("--extra-args") + 1]
    assert "--foo" in extra and "--use-rollout-routing-replay --tinker-routing 40,8,256" in extra
    assert extra.count("--use-rollout-routing-replay") == 1
    other = gateway_pod.pod_miles_env("Qwen/Qwen3.5-9B", env)
    assert other["RELIQUARY_MILES_EXTRA_ARGS"] == "--foo"
    # already there: not repeated
    both = gateway_pod.pod_miles_env(model, {**env, "RELIQUARY_MILES_EXTRA_ARGS":
                                             gateway_pod.gateway_defaults(model)["RELIQUARY_MILES_EXTRA_ARGS"]})
    assert both["RELIQUARY_MILES_EXTRA_ARGS"].count("--use-rollout-routing-replay") == 1


def test_a_family_with_a_lora_gateway_context_boots_its_gateway_at_that_context():
    # Qwen4's loop gateway takes multi-turn episodes past the launcher's 8192 tokens per GPU (EP2 holds 65536 with
    # fused log-probs).
    args = gateway_pod.gateway_defaults("Qwen/Qwen4-35B-A3B")["RELIQUARY_MILES_EXTRA_ARGS"]
    assert "--max-tokens-per-gpu 65536" in args and "--recompute-granularity full" in args
    assert "--log-probs-backend fused" in args
    other = gateway_pod.gateway_defaults("Qwen/Qwen3.5-9B")["RELIQUARY_MILES_EXTRA_ARGS"]
    assert "--max-tokens-per-gpu" not in other and "--log-probs-backend" not in other


def test_qwen4_gateway_runs_expert_parallel_on_two_gpus():
    # TP 1 x EP 2: TP2 would turn on sequence parallel, which the routing stats refuse.
    from reliquary.tinker_market import gateway_pod as gp

    env = gp.pod_miles_env("Qwen/Qwen4-35B-A3B", {})
    assert (env["RELIQUARY_MILES_TP"], env["RELIQUARY_MILES_EP"], gp.expert_parallel(env)) == ("1", "2", 2)
    settings = {"python": "py", "launcher": "run.py", "model_type": "qwen4-35B-A3B", "tp": 1, "ep": 2, "gpus": 2,
                "port": 10613, "output_dir": "/out", "extra_args": ""}
    cmd = gp.gateway_command("/m", settings, {"trainer_url": "http://t", "public_url": "http://p", "adapters": 4},
                             {"model_id": "Qwen/Qwen4-35B-A3B", "task_id": "order-tinker-x", "max_lora_rank": 32})
    assert cmd[cmd.index("--tp") + 1] == "1" and cmd[cmd.index("--ep") + 1] == "2"
    assert cmd[cmd.index("--actor-num-gpus") + 1] == "2"


def test_a_gateway_for_an_image_order_boots_the_familys_vision_provider():
    pod = gateway_pod.pod_settings(ENV)
    settings = {"python": "py", "launcher": "run.py", "model_type": "qwen4-35B-A3B", "tp": 1, "gpus": 2, "port": 1,
                "output_dir": "/out", "extra_args": "--megatron-to-hf-mode raw"}
    config = {"model_id": "Qwen/Qwen4-35B-A3B", "max_lora_rank": 32, "task_id": "order-tinker-t1"}
    text = gateway_pod.gateway_command("/m", settings, pod, config)
    assert "--tinker-vision" not in text[text.index("--extra-args") + 1]
    cmd = gateway_pod.gateway_command("/m", settings, pod, config | {"vision": True})
    extra = cmd[cmd.index("--extra-args") + 1]
    assert extra.endswith("--tinker-vision --custom-model-provider-path "
                          "miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_mm_model_provider")
    with pytest.raises(RuntimeError, match="no vision provider"):
        gateway_pod.gateway_command("/m", settings, pod, config | {"model_id": "Qwen/Qwen3-8B", "vision": True})
