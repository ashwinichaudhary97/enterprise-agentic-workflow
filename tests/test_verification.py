
import pytest

from agents.verification import (
    money,
    available_variants,
    count_available_variants,
    cheapest_available_variants,
    price_difference,
)


@pytest.fixture
def product():
    return {
        "variants": {
            "A": {
                "item_id": "A",
                "available": True,
                "price": 100.10,
                "options": {"color": "black", "size": "large"},
            },
            "B": {
                "item_id": "B",
                "available": True,
                "price": 80.20,
                "options": {"color": "silver", "size": "large"},
            },
            "C": {
                "item_id": "C",
                "available": False,
                "price": 50.00,
                "options": {"color": "silver", "size": "large"},
            },
            "D": {
                "item_id": "D",
                "available": True,
                "price": 80.20,
                "options": {"color": "black", "size": "small"},
            },
        }
    }


def test_available_count(product):
    assert count_available_variants(product) == 3


def test_constraint_filtering(product):
    matches = available_variants(product, {"color": "black"})
    assert {item["item_id"] for item in matches} == {"A", "D"}


def test_multiple_constraints(product):
    matches = available_variants(
        product, {"color": "black", "size": "large"}
    )
    assert len(matches) == 1
    assert matches[0]["item_id"] == "A"


def test_cheapest_excludes_unavailable(product):
    matches = cheapest_available_variants(product)
    assert {item["item_id"] for item in matches} == {"B", "D"}


def test_constrained_cheapest(product):
    matches = cheapest_available_variants(
        product, {"size": "large"}
    )
    assert matches[0]["item_id"] == "B"


def test_no_matching_variant(product):
    assert cheapest_available_variants(
        product, {"color": "green"}
    ) == []


def test_refund():
    result = price_difference([100.10], [80.20])
    assert result["refund"] == "19.90"
    assert result["additional_charge"] == "0.00"


def test_additional_charge():
    result = price_difference([80.20], [100.10])
    assert result["additional_charge"] == "19.90"
    assert result["refund"] == "0.00"


def test_multiple_items():
    result = price_difference(
        [100.10, 200.20],
        [80.20, 150.10],
    )
    assert result["refund"] == "70.00"


def test_equal_prices():
    result = price_difference([50], [50])
    assert result["refund"] == "0.00"
    assert result["additional_charge"] == "0.00"


def test_decimal_precision():
    assert str(money(0.1 + 0.2)) == "0.30"


@pytest.mark.parametrize(
    "value",
    [-10, "NaN", "Infinity", "invalid", True, None],
)
def test_invalid_money(value):
    with pytest.raises(ValueError):
        money(value)


def test_missing_variants():
    with pytest.raises(ValueError):
        available_variants({})


def test_variant_id_mismatch(product):
    product["variants"]["A"]["item_id"] = "WRONG"

    with pytest.raises(ValueError):
        available_variants(product)
