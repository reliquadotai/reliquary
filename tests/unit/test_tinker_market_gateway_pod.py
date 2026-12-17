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
    def __init__(self, body=None):
        self.body = body or {}

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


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
