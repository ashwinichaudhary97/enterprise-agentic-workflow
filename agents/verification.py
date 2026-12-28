
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any


def money(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid monetary amount")

    try:
        amount = Decimal(str(value))

        if not amount.is_finite() or amount < 0:
            raise ValueError("Invalid monetary amount")

        return amount.quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )

    except (InvalidOperation, TypeError) as exc:
        raise ValueError("Invalid monetary amount") from exc


def available_variants(
    product: dict,
    constraints: dict | None = None,
) -> list[dict]:

    constraints = constraints or {}
    variants = product.get("variants")

    if not isinstance(variants, dict):
        raise ValueError("Missing or invalid product variants")

    matches = []

    for variant_id, variant in variants.items():

        if variant.get("available") is not True:
            continue

        options = variant.get("options", {})

        if not all(
            options.get(key) == value
            for key, value in constraints.items()
        ):
            continue

        item_id = str(variant["item_id"])

        if item_id != str(variant_id):
            raise ValueError("Variant identifier mismatch")

        matches.append({
            "item_id": item_id,
            "options": dict(options),
            "price": str(money(variant["price"])),
        })

    return matches


def count_available_variants(
    product: dict,
    constraints: dict | None = None,
) -> int:

    return len(available_variants(product, constraints))


def cheapest_available_variants(
    product: dict,
    constraints: dict | None = None,
) -> list[dict]:

    variants = available_variants(product, constraints)

    if not variants:
        return []

    minimum = min(
        money(variant["price"])
        for variant in variants
    )

    return sorted(
        [
            variant
            for variant in variants
            if money(variant["price"]) == minimum
        ],
        key=lambda variant: variant["item_id"],
    )


def price_difference(
    original_prices: list,
    replacement_prices: list,
) -> dict:

    original_total = sum(
        (money(price) for price in original_prices),
        Decimal("0.00"),
    )

    replacement_total = sum(
        (money(price) for price in replacement_prices),
        Decimal("0.00"),
    )

    difference = replacement_total - original_total

    return {
        "original_total": str(original_total),
        "replacement_total": str(replacement_total),
        "difference": str(difference),
        "refund": str(max(-difference, Decimal("0.00"))),
        "additional_charge": str(max(difference, Decimal("0.00"))),
    }
