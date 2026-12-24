"""An audit item's wire stays readable by an executor from before images (its items forbid unknown fields)."""
import json


from reliquary.validator.corpus_audit_protocol import AuditItem

IMG = "data:image/png;base64,iVBORw0KGgo="



def _item(**extra):
    return AuditItem(tokens=[1, 2, 3], prompt_len=1, proofs=[], **extra)


def test_an_item_without_images_never_carries_the_field():
    wire = json.loads(_item().model_dump_json(by_alias=True))
    assert "images" not in wire
    assert "images" not in _item().model_dump()


def test_an_item_without_images_is_read_by_an_executor_from_before_images():
    fields = dict(AuditItem.model_fields)
    fields.pop("images")
    wire = json.loads(_item().model_dump_json(by_alias=True))
    assert set(wire) <= set(fields)
    assert AuditItem.model_validate(wire) == _item()


def test_an_item_with_images_keeps_them():
    wire = json.loads(_item(images=[IMG]).model_dump_json(by_alias=True))
    assert wire["images"] == [IMG]
    assert AuditItem.model_validate(wire).images == [IMG]
