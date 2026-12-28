
import pytest

from agents.policy_verification import BusinessPolicyVerifier


@pytest.fixture
def verifier():
    return BusinessPolicyVerifier()


@pytest.fixture
def order():
    return {
        "order_id": "ORDER-A",
        "user_id": "USER-A",
        "status": "pending",
        "items": [
            {"item_id": "ITEM-A", "product_id": "PRODUCT-A"},
            {"item_id": "ITEM-B", "product_id": "PRODUCT-B"},
        ],
    }


@pytest.fixture
def product():
    return {
        "product_id": "PRODUCT-A",
        "variants": {
            "NEW-A": {"available": True},
            "NEW-B": {"available": False},
        },
    }


@pytest.mark.parametrize("action", [
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
])
def test_valid_pending_action(verifier, order, action):
    assert verifier.verify_order_action(action, order).valid


@pytest.mark.parametrize("status", [
    "delivered", "cancelled", "shipped", "",
])
def test_invalid_pending_status(verifier, order, status):
    order["status"] = status

    assert not verifier.verify_order_action(
        "modify_pending_order_address", order
    ).valid


@pytest.mark.parametrize("action", [
    "return_delivered_order_items",
    "exchange_delivered_order_items",
])
def test_valid_delivered_action(verifier, order, action):
    order["status"] = "delivered"

    assert verifier.verify_order_action(action, order).valid


def test_return_pending_order(verifier, order):
    assert not verifier.verify_order_action(
        "return_delivered_order_items", order
    ).valid


def test_correct_ownership(verifier, order):
    assert verifier.verify_order_action(
        "cancel_pending_order", order, "USER-A"
    ).valid


def test_incorrect_ownership(verifier, order):
    assert not verifier.verify_order_action(
        "cancel_pending_order", order, "USER-B"
    ).valid


def test_unknown_ownership(verifier, order):
    del order["user_id"]

    assert not verifier.verify_order_action(
        "cancel_pending_order", order, "USER-A"
    ).valid


def test_valid_order_items(verifier, order):
    assert verifier.verify_order_items(
        order, ["ITEM-A", "ITEM-B"]
    ).valid


def test_unknown_order_item(verifier, order):
    assert not verifier.verify_order_items(
        order, ["ITEM-X"]
    ).valid


def test_empty_item_selection(verifier, order):
    assert not verifier.verify_order_items(order, []).valid


def test_valid_replacement(verifier, order, product):
    assert verifier.verify_replacement(
        order["items"][0], product, "NEW-A"
    ).valid


def test_unavailable_replacement(verifier, order, product):
    assert not verifier.verify_replacement(
        order["items"][0], product, "NEW-B"
    ).valid


def test_unknown_replacement(verifier, order, product):
    assert not verifier.verify_replacement(
        order["items"][0], product, "NEW-X"
    ).valid


def test_different_product(verifier, order, product):
    assert not verifier.verify_replacement(
        order["items"][1], product, "NEW-A"
    ).valid


def test_equal_replacement_counts(verifier):
    assert verifier.verify_replacement_count(
        ["A", "B"], ["C", "D"]
    ).valid


def test_unequal_replacement_counts(verifier):
    assert not verifier.verify_replacement_count(
        ["A", "B"], ["C"]
    ).valid


def test_empty_replacement(verifier):
    assert not verifier.verify_replacement_count([], []).valid
