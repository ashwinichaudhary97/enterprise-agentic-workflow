
from dataclasses import dataclass, field
from enum import Enum


class RecoveryAction(str, Enum):
    CORRECT_ARGUMENTS = "correct_arguments"
    REFRESH_ENTITY = "refresh_entity"
    REPLAN = "replan"
    FIND_ALTERNATIVE = "find_alternative"
    CLARIFY_PAYMENT = "clarify_payment"
    VERIFY_OUTCOME = "verify_outcome"
    CLARIFY = "clarify"
    ESCALATE = "escalate"


@dataclass
class RecoveryDecision:
    action: RecoveryAction
    reason: str
    attempt: int
    remaining: int
    automatic_retry: bool = False


@dataclass
class RecoveryController:
    max_per_operation: int = 2
    max_total: int = 4

    attempts: dict[str, int] = field(default_factory=dict)
    total_attempts: int = 0

    def __post_init__(self):
        if self.max_per_operation < 1 or self.max_total < 1:
            raise ValueError("Recovery limits must be positive")

    @staticmethod
    def classify(
        error: str,
        uncertain_mutation: bool = False,
    ) -> RecoveryAction:

        if uncertain_mutation:
            return RecoveryAction.VERIFY_OUTCOME

        message = error.lower()

        if any(term in message for term in [
            "insufficient",
            "payment method",
            "gift card balance",
        ]):
            return RecoveryAction.CLARIFY_PAYMENT

        if any(term in message for term in [
            "not available",
            "unavailable",
            "not found or available",
        ]):
            return RecoveryAction.FIND_ALTERNATIVE

        if any(term in message for term in [
            "non-pending",
            "non-delivered",
            "invalid status",
            "already cancelled",
            "already returned",
        ]):
            return RecoveryAction.REPLAN

        if any(term in message for term in [
            "not found",
            "unknown entity",
            "unverified",
            "does not exist",
        ]):
            return RecoveryAction.REFRESH_ENTITY

        if any(term in message for term in [
            "required property",
            "required argument",
            "invalid argument",
            "invalid reason",
            "additional properties",
            "unknown tool",
            "not of type",
            "counts differ",
            "should match",
        ]):
            return RecoveryAction.CORRECT_ARGUMENTS

        return RecoveryAction.CLARIFY

    def decide(
        self,
        operation_id: str,
        error: str,
        uncertain_mutation: bool = False,
    ) -> RecoveryDecision:

        if not operation_id:
            raise ValueError("Operation identifier is required")

        previous = self.attempts.get(operation_id, 0)

        if (
            previous >= self.max_per_operation
            or self.total_attempts >= self.max_total
        ):
            return RecoveryDecision(
                action=RecoveryAction.ESCALATE,
                reason="Recovery budget exhausted",
                attempt=previous,
                remaining=max(
                    0, self.max_total - self.total_attempts
                ),
            )

        action = self.classify(error, uncertain_mutation)

        self.attempts[operation_id] = previous + 1
        self.total_attempts += 1

        return RecoveryDecision(
            action=action,
            reason=error,
            attempt=previous + 1,
            remaining=self.max_total - self.total_attempts,
            automatic_retry=False,
        )

    def snapshot(self) -> dict:
        return {
            "max_per_operation": self.max_per_operation,
            "max_total": self.max_total,
            "attempts": dict(self.attempts),
            "total_attempts": self.total_attempts,
        }

    @classmethod
    def restore(cls, snapshot: dict):
        return cls(
            max_per_operation=snapshot["max_per_operation"],
            max_total=snapshot["max_total"],
            attempts=dict(snapshot["attempts"]),
            total_attempts=snapshot["total_attempts"],
        )
