"""A version's control tools (tools that switch its task: never offered, refused by the gateway) on its record."""

import json

from reliquary.customer_env import env_id as make_env_id
from reliquary.customer_env.registry import Registry


def test_a_record_carries_control_tools_and_old_rows_read_without_them(tmp_path):
    registry = Registry(str(tmp_path / "r.db"))
    version = make_env_id("acct", "dw", "a" * 64)
    registry.submit(version, "k")
    assert registry.get(str(version)).control_tools is None
    assert "control_tools" not in registry.get(str(version)).view()  # a record naming none reads as before
    record = registry.update(str(version), control_tools=["switch_level"])
    assert record.view()["control_tools"] == ["switch_level"]
    assert registry.get(str(version)).control_tools == ["switch_level"]
    # A row written before the field reads with none (the default list applies).
    body = json.loads(registry._db.execute("SELECT body FROM customer_envs").fetchone()[0])
    body.pop("control_tools")
    registry._db.execute("UPDATE customer_envs SET body = ?", (json.dumps(body),))
    assert registry.get(str(version)).control_tools is None
    assert registry.get(str(version)).sha256 == "a" * 64


def test_a_row_naming_no_control_tools_is_stored_without_the_key(tmp_path):
    # An admin rolled back before the field reads every row with Record(**body).
    registry = Registry(str(tmp_path / "r.db"))
    version = make_env_id("acct", "dw", "b" * 64)
    registry.submit(version, "k")
    registry.update(str(version), status="qualified")
    stored = lambda: json.loads(registry._db.execute("SELECT body FROM customer_envs").fetchone()[0])  # noqa: E731
    assert "control_tools" not in stored()
    registry.update(str(version), control_tools=["switch_level"])
    assert stored()["control_tools"] == ["switch_level"]
    registry.update(str(version), control_tools=None)
    assert "control_tools" not in stored()
