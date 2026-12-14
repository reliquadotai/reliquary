"""GET /admin/v1/models serves the model registry document."""

from __future__ import annotations

from reliquary.models import registry as model_registry
from tests.unit.test_admin_eval_jobs import admin  # noqa: F401
from tests.unit.test_jobs_cli import registry  # noqa: F401


def test_models_route_serves_the_registry(admin):  # noqa: F811
    r = admin("GET", "/admin/v1/models")
    assert r.status_code == 200
    doc = r.json()
    assert doc["schema"] == "reliquary/models/v1"
    ids = {f["id"] for f in doc["families"]}
    assert ids == {f["id"] for f in model_registry.to_document()["families"]}
    assert len(ids) >= 2
    for fam in doc["families"]:
        assert set(fam["tasks"]) == set(model_registry.TASKS)
