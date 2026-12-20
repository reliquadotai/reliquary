"""The agentic mining loop over fakes: one trajectory per finished episode."""


from reliquary.corpus.job import parse_job
from tests.unit.test_corpus_job_episode import _manifest

JOB = parse_job(_manifest(prompt_count=50))


class FakeClient:
    def __init__(self, answers=None):
        self.bodies, self._answers = [], list(answers or [])

    def submit(self, body):
        self.bodies.append(body)
        return self._answers.pop(0) if self._answers else {"reason": "accepted", "accepted": True}


def test_the_episode_env_config_pins_the_harness():
    from reliquary.miner.agentic_episode import env_config

    config = env_config(JOB.episode, harness_env={"BASH_ENV": "/x"})
    assert config["agent"]["harness"] == {"id": "bash", "edit": True, "search": False,
                                          "env": {"BASH_ENV": "/x"}}
    assert config["agent"]["max_turns"] == 40 and config["taskset"]["num_images"] == 20


# -- the pre-signing check (ruling P14): the validator's own parse, before signing --



# -- fix round 2: one episode's failure never stops the miner --


def _walk(n):
    from reliquary.corpus.walk import job_walk_index

    return [job_walk_index(JOB, "5Hot", cursor) for cursor in range(n)]


def test_the_network_notice_check_against_the_installed_verifiers(monkeypatch):
    import pytest

    base = pytest.importorskip("verifiers.v1.dialects.base")
    from reliquary.miner.agentic_episode import network_notice_refusal

    assert network_notice_refusal() is None
    monkeypatch.setattr(base, "CAPABILITY_NOTICE", "Network blocked, differently.")
    assert "differs" in network_notice_refusal()


# -- the open map: an episode is only started on a prompt that still has a slot --

def _open_body(open_rows, job=JOB, **overrides):
    import base64

    from reliquary.corpus.slots import OPEN_ENCODING

    bits = bytearray(-(-job.prompt_count // 8))
    for row in open_rows:
        offset = row - job.prompt_start
        bits[offset >> 3] |= 0x80 >> (offset & 7)
    return {"job_id": job.job_id, "prompt_start": job.prompt_start,
            "prompt_count": job.prompt_count, "open_count": len(set(open_rows)), "as_of": 1.0,
            "encoding": OPEN_ENCODING, "open": base64.b64encode(bytes(bits)).decode(), **overrides}


def test_the_http_client_reads_the_open_route_and_tolerates_its_absence():
    import httpx
    import pytest

    from reliquary.miner.corpus_miner import (
        CorpusJobRetired, CorpusPermanentFailure, HttpCorpusClient)

    seen = []
    answers = {}

    def handle(request):
        seen.append(request.url.path)
        return answers["next"]

    def client(job_id):
        return HttpCorpusClient(
            httpx.Client(transport=httpx.MockTransport(handle), base_url="http://v"), job_id=job_id)

    answers["next"] = httpx.Response(200, json=_open_body([3]))
    assert client("swe-v1").open_prompts()["open_count"] == 1
    assert client(None).open_prompts()["open_count"] == 1
    assert seen == ["/corpus/jobs/swe-v1/open", "/corpus/open"]
    for status, detail in ((404, "Not Found"), (405, "Method Not Allowed"),
                           (409, "corpus_job_open_too_large")):
        answers["next"] = httpx.Response(status, json={"detail": detail})
        assert client("swe-v1").open_prompts() is None
    answers["next"] = httpx.Response(500, json={"detail": "corpus_ledger_corrupt"})
    with pytest.raises(CorpusPermanentFailure):
        client("swe-v1").open_prompts()
    answers["next"] = httpx.Response(410, json={"detail": "job_retired"})
    with pytest.raises(CorpusJobRetired):
        client("swe-v1").open_prompts()


def _drawn_job():
    raw = _manifest(prompt_count=50, seed=11)
    raw["sampling"] = dict(raw["sampling"], draw="gumbel_max")
    return parse_job(raw)
