"""The async trainer's audit and replay knobs, read from the environment (``async_trainer_settings``)."""

import pytest
from reliquary.trainer.miles_gateway import miles_settings

ENV = {"RELIQUARY_RL_TRAINER_URL": "http://c", "RELIQUARY_RL_TRAINER_TOKEN": "t",
       "RELIQUARY_RL_VALIDATOR_HOTKEY": "5Hot"}
MILES = {"RELIQUARY_MILES_LAUNCHER": "/l.py", "RELIQUARY_MILES_MODEL_TYPE": "qwen3.5-4B",
         "RELIQUARY_MILES_OUTPUT_DIR": "/o", "RELIQUARY_MILES_GPUS": "8"}             # never the host's cards


def test_the_miles_chunk_is_a_setting():
    assert miles_settings(MILES)["chunk"] == 256
    assert miles_settings({**MILES, "RELIQUARY_MILES_CHUNK": "1024"})["chunk"] == 1024
    with pytest.raises(ValueError):
        miles_settings({**MILES, "RELIQUARY_MILES_CHUNK": "0"})
