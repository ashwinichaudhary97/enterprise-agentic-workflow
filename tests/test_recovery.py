
import pytest

from agents.recovery import (
    RecoveryAction,
    RecoveryController,
)


@pytest.mark.parametrize(
    "error,expected",
    [
        (
            "Invalid argument",
            RecoveryAction.CORRECT_ARGUMENTS,
        ),
        (
            "order_id is a required property",
            RecoveryAction.CORRECT_ARGUMENTS,
        ),
        (
            "Unknown tool",
            RecoveryAction.CORRECT_ARGUMENTS,
        ),
        (
            "Order not found",
            RecoveryAction.REFRESH_ENTITY,
        ),
        (
            "Unverified product identifier",
            RecoveryAction.REFRESH_ENTITY,
        ),
        (
            "Non-pending order cannot be modified",
            RecoveryAction.REPLAN,
        ),
        (
            "Non-delivered order cannot be returned",
            RecoveryAction.REPLAN,
        ),
        (
            "New item not found or available",
            RecoveryAction.FIND_ALTERNATIVE,
        ),
        (
            "Replacement item is unavailable",
            RecoveryAction.FIND_ALTERNATIVE,
        ),
        (
            "Insufficient gift card balance",
            RecoveryAction.CLARIFY_PAYMENT,
        ),
        (
            "Payment method should be the original payment method",
            RecoveryAction.CLARIFY_PAYMENT,
        ),
        (
            "Unexpected problem",
            RecoveryAction.CLARIFY,
        ),
    ],
)
def test_failure_classification(error, expected):
    controller = RecoveryController()

    assert controller.classify(error) == expected


def test_uncertain_mutation_requires_verification():
    controller = RecoveryController()

    result = controller.decide(
        "operation-A",
        "Connection interrupted",
        uncertain_mutation=True,
    )

    assert result.action == RecoveryAction.VERIFY_OUTCOME
    assert not result.automatic_retry


def test_per_operation_limit():
    controller = RecoveryController()

    for _ in range(2):
        result = controller.decide("operation-A", "Invalid argument")
        assert result.action == RecoveryAction.CORRECT_ARGUMENTS

    result = controller.decide("operation-A", "Invalid argument")

    assert result.action == RecoveryAction.ESCALATE
    assert controller.total_attempts == 2


def test_global_limit():
    controller = RecoveryController()

    for index in range(4):
        result = controller.decide(
            f"operation-{index}",
            "Order not found",
        )
        assert result.action == RecoveryAction.REFRESH_ENTITY

    result = controller.decide(
        "operation-new",
        "Order not found",
    )

    assert result.action == RecoveryAction.ESCALATE
    assert controller.total_attempts == 4


def test_remaining_budget():
    controller = RecoveryController()

    result = controller.decide("operation-A", "Invalid argument")

    assert result.attempt == 1
    assert result.remaining == 3


def test_no_blind_retry():
    controller = RecoveryController()

    result = controller.decide("operation-A", "Unknown tool")

    assert not result.automatic_retry


def test_checkpoint_restoration():
    controller = RecoveryController()

    controller.decide("operation-A", "Invalid argument")

    restored = RecoveryController.restore(controller.snapshot())

    assert restored.total_attempts == 1
    assert restored.attempts == {"operation-A": 1}

    result = restored.decide("operation-A", "Invalid argument")
    assert result.attempt == 2

    result = restored.decide("operation-A", "Invalid argument")
    assert result.action == RecoveryAction.ESCALATE


def test_session_isolation():
    first = RecoveryController()
    second = RecoveryController()

    first.decide("operation-A", "Invalid argument")

    assert second.total_attempts == 0


def test_missing_operation_id():
    controller = RecoveryController()

    with pytest.raises(ValueError):
        controller.decide("", "Invalid argument")


@pytest.mark.parametrize(
    "per_operation,total",
    [(0, 4), (2, 0), (-1, 4)],
)
def test_invalid_limits(per_operation, total):
    with pytest.raises(ValueError):
        RecoveryController(
            max_per_operation=per_operation,
            max_total=total,
        )
