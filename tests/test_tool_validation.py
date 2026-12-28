
import pytest

from agents.tool_validation import (
    ToolArgumentValidator,
    EntityRegistry,
)


@pytest.fixture
def validator():
    return ToolArgumentValidator([
        {
            "type": "function",
            "function": {
                "name": "get_order_details",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                    },
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "modify_items",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["item_ids"],
                },
            },
        },
    ])


def test_valid_arguments(validator):
    assert validator.validate(
        "get_order_details", {"order_id": "ORDER-A"}
    ).valid


def test_unknown_tool(validator):
    assert not validator.validate("invented_tool", {}).valid


def test_missing_argument(validator):
    assert not validator.validate(
        "get_order_details", {}
    ).valid


def test_wrong_argument_type(validator):
    assert not validator.validate(
        "get_order_details", {"order_id": 123}
    ).valid


def test_unexpected_argument(validator):
    assert not validator.validate(
        "get_order_details",
        {"order_id": "ORDER-A", "extra": True},
    ).valid


def test_invalid_argument_container(validator):
    assert not validator.validate(
        "get_order_details", []
    ).valid


def test_valid_array(validator):
    assert validator.validate(
        "modify_items", {"item_ids": ["ITEM-A"]}
    ).valid


def test_invalid_array_item(validator):
    assert not validator.validate(
        "modify_items", {"item_ids": [123]}
    ).valid


def test_observed_entity():
    registry = EntityRegistry()
    registry.observe("order", "ORDER-A")
    assert registry.validate("order", "ORDER-A").valid


def test_unobserved_entity():
    registry = EntityRegistry()
    assert not registry.validate("order", "ORDER-A").valid


def test_entity_type_isolation():
    registry = EntityRegistry()
    registry.observe("product", "ID-A")
    assert not registry.validate("item", "ID-A").valid


def test_session_isolation():
    first = EntityRegistry()
    second = EntityRegistry()
    first.observe("order", "ORDER-A")
    assert not second.contains("order", "ORDER-A")


def test_duplicate_observation():
    registry = EntityRegistry()
    registry.observe("order", "ORDER-A")
    registry.observe("order", "ORDER-A")
    assert len(registry.entities["order"]) == 1


@pytest.mark.parametrize("identifier", ["", " ", None, 123])
def test_invalid_identifier(identifier):
    registry = EntityRegistry()

    with pytest.raises(ValueError):
        registry.observe("order", identifier)
