import asyncio
import json

import pytest

from reliquary.customer_env import env_id, parse_env_id
from reliquary.customer_env.admin import agentic_order_set
from reliquary.customer_env.catalog_import import CatalogRefused, register, source_of
from reliquary.customer_env.registry import Registry, subnet_key
from tests.unit.test_customer_env_admin import Bucket
from tests.unit.test_customer_env_catalog_import import Store, dataset, row, version


def test_import_freezes_exact_exclusions_and_order_set_omits_failed_sample(tmp_path, monkeypatch):
    _, body = dataset(tmp_path)
    registry, store = Registry(str(tmp_path / 'envs.db')), Store()
    record = register(registry, store, version(body, [row(f'task-{i}') for i in range(9)] +
                      [row('task-9', score=0.0)]), image_exists=lambda _: True)
    frozen = json.loads(store.objects[subnet_key(parse_env_id(record.env_id), 'record.json')])
    assert frozen['prompt_set']['excluded'] == record.prompt_set['excluded']
    discovery = record.view()
    assert discovery['verified'] is True and discovery['verified_at'] == record.qualified_at
    assert discovery['excluded']['count'] == 1
    assert discovery['prompt_set']['excluded'] == discovery['excluded']
    monkeypatch.setattr('reliquary.customer_env.episode_source.gateway_env_package',
                        lambda: 'reliquary-sandbox==0.1.0+g0123456789abcdef')
    subnet = Bucket(store.objects)
    result = asyncio.run(agentic_order_set(record, subnet, start=None, end=None))
    assert result['count'] == 9
    card = json.loads(next(v for k, v in subnet.objects.items() if k.endswith(result['set_id'] + '/set.json')))
    assert card['selection']['exclude'] == record.prompt_set['excluded']
    frozen['prompt_set'].pop('excluded')
    subnet.objects[subnet_key(parse_env_id(record.env_id), 'record.json')] = json.dumps(frozen).encode()
    with pytest.raises(ValueError, match='requalify as a new immutable version'):
        asyncio.run(agentic_order_set(record, subnet, start=None, end=None))


def test_catalogue_scan_is_bounded_account_scoped_and_includes_unlisting(tmp_path):
    registry = Registry(str(tmp_path / 'envs.db'))
    for account, count in [('a-owner', 2505), ('other', 15)]:
        for i in range(count):
            registry.submit(env_id(account, f'env-{i:05}', 'a' * 64), 'private')
    cursor, seen = None, []
    while True:
        page = registry.catalog_page('a-owner', cursor, 50)
        assert len(page['versions']) <= 50
        seen.extend(v['env_id'] for v in page['versions'])
        cursor = page['next_cursor']
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == 2505
    assert seen == sorted(seen)
    cursor = registry.catalog_page('a-owner', None, 50)['next_cursor']
    with pytest.raises(ValueError, match='cursor'):
        registry.catalog_page('other', cursor, 50)
    with pytest.raises(ValueError):
        registry.catalog_page('a-owner', 'bad', 50)
    first = seen[0]
    registry.update(first, status='qualified', license='MIT')
    registry.publish(first, account='a-owner', public=True, listed=True)
    registry.publish(first, account='a-owner', public=None, listed=False)
    assert registry.catalog_page('a-owner', None, 50)['versions'][0]['listed'] is False
    assert not registry.catalog()


def test_import_source_credits_prime_and_hugging_face():
    assert source_of('FineEnvs/example', license='MIT')['hub'] == 'huggingface'
    source = source_of('author/example', hub='prime_hub',
                       url='https://app.primeintellect.ai/dashboard/environments/author/example',
                       revision='abc123', license='MIT')
    assert (source['owner'], source['hub'], source['revision']) == ('author', 'prime_hub', 'abc123')
    with pytest.raises(CatalogRefused):
        source_of('author/example', hub='prime_hub', license='MIT')
    with pytest.raises(CatalogRefused):
        source_of('author/example', hub='prime_hub', url='https://huggingface.co/example', license='MIT')
