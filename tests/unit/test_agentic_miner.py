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


# -- the open map: an episode is only started on a prompt that still has a slot --


def _drawn_job():
    raw = _manifest(prompt_count=50, seed=11)
    raw["sampling"] = dict(raw["sampling"], draw="gumbel_max")
    return parse_job(raw)
