
from agents.tool_validation import ValidationResult


PENDING_ORDER_ACTIONS = frozenset({
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
})

DELIVERED_ORDER_ACTIONS = frozenset({
    "return_delivered_order_items",
    "exchange_delivered_order_items",
})


class BusinessPolicyVerifier:

    def verify_order_action(
        self,
        action: str,
        order: dict,
        authenticated_user_id: str | None = None,
    ) -> ValidationResult:

        errors = []

        status = str(order.get("status", "")).strip().lower()

        if action in PENDING_ORDER_ACTIONS:
            if status != "pending":
                errors.append(
                    f"{action} requires a pending order; "
                    f"observed status: {status or 'unknown'}"
                )

        if action in DELIVERED_ORDER_ACTIONS:
            if status != "delivered":
                errors.append(
                    f"{action} requires a delivered order; "
                    f"observed status: {status or 'unknown'}"
                )

        if authenticated_user_id is not None:
            owner = order.get("user_id")

            if owner != authenticated_user_id:
                errors.append(
                    "Order ownership could not be verified"
                )

        return ValidationResult(not errors, errors)

    def verify_order_items(
        self,
        order: dict,
        requested_item_ids: list[str],
    ) -> ValidationResult:

        observed_ids = {
            str(item["item_id"])
            for item in order.get("items", [])
            if "item_id" in item
        }

        errors = []

        if not requested_item_ids:
            errors.append("No order items selected")

        unknown_ids = set(requested_item_ids) - observed_ids

        if unknown_ids:
            errors.append(
                f"Items not present in observed order: "
                f"{sorted(unknown_ids)}"
            )

        return ValidationResult(not errors, errors)

    def verify_replacement(
        self,
        original_item: dict,
        replacement_product: dict,
        replacement_item_id: str,
    ) -> ValidationResult:

        errors = []

        original_product_id = original_item.get("product_id")
        replacement_product_id = replacement_product.get("product_id")

        if (
            not original_product_id
            or original_product_id != replacement_product_id
        ):
            errors.append(
                "Replacement must belong to the original product"
            )

        variant = replacement_product.get(
            "variants", {}
        ).get(replacement_item_id)

        if variant is None:
            errors.append(
                "Replacement item is absent from observed product"
            )
        elif variant.get("available") is not True:
            errors.append("Replacement item is unavailable")

        return ValidationResult(not errors, errors)

    def verify_replacement_count(
        self,
        original_item_ids: list[str],
        replacement_item_ids: list[str],
    ) -> ValidationResult:

        if not original_item_ids:
            return ValidationResult(
                False,
                ["No original items selected"],
            )

        if len(original_item_ids) != len(replacement_item_ids):
            return ValidationResult(
                False,
                ["Original and replacement item counts differ"],
            )

        return ValidationResult(True)
