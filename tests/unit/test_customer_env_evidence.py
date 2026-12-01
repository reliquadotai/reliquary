from reliquary.customer_env import env_id
from reliquary.customer_env.registry import Registry


def test_verification_is_unknown_until_the_qualifier_supplies_evidence(tmp_path):
    clock = iter([100.0, 200.0, 300.0, 400.0])
    registry = Registry(str(tmp_path / 'registry.db'), clock=lambda: next(clock))
    version = env_id('owner', 'example', 'a' * 64)
    record, _ = registry.submit(version, 'private-package')
    assert record.view()['verified'] is None
    assert record.view()['verified_at'] is None
    record = registry.update(str(version), status='qualified', verified=True)
    assert record.view()['verified'] is True
    assert record.view()['verified_at'] == record.qualified_at == 200
    assert Registry(str(tmp_path / 'registry.db')).get(str(version)).verified is True
    record = registry.update(str(version), verified=False)
    assert record.verified is False and record.verified_at == 300
    assert 'private-package' not in str(record.view())


def test_exclusion_view_groups_reasons_without_publishing_task_details(tmp_path):
    registry = Registry(str(tmp_path / 'registry.db'))
    version = env_id('owner', 'example', 'a' * 64)
    registry.submit(version, 'private-package')
    view = registry.update(str(version), prompt_set={'count': 10, 'excluded': {'private-task': 'qualification: the reference graded 0.0', 'another-task': 'idle passed'}}).view()
    assert view['excluded'] == {'count': 2, 'reasons': [{'reason': 'idle_passed', 'count': 1}, {'reason': 'reference_failed', 'count': 1}]}
    assert 'private-task' not in str(view)
