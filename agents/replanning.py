
from dataclasses import dataclass, field
from enum import Enum


class PlanningEvent(str, Enum):
    COMPLEX_REQUEST = "complex_request"
    SIMPLE_REQUEST = "simple_request"
    REQUIREMENT_CHANGED = "requirement_changed"
    BUSINESS_CONFLICT = "business_conflict"
    ALTERNATIVE_REQUIRED = "alternative_required"
    PLAN_INFEASIBLE = "plan_infeasible"
    TOOL_SUCCEEDED = "tool_succeeded"
    USER_CONFIRMED = "user_confirmed"
    ROUTINE_OBSERVATION = "routine_observation"


REPLAN_EVENTS = frozenset({
    PlanningEvent.REQUIREMENT_CHANGED,
    PlanningEvent.BUSINESS_CONFLICT,
    PlanningEvent.ALTERNATIVE_REQUIRED,
    PlanningEvent.PLAN_INFEASIBLE,
})


@dataclass
class PlanningDecision:
    should_plan: bool
    reason: str
    remaining: int


@dataclass
class PlanningController:
    max_planning_calls: int = 3
    planning_calls: int = 0
    processed_events: set[str] = field(default_factory=set)

    def __post_init__(self):
        if self.max_planning_calls < 1:
            raise ValueError("Planning budget must be positive")

    @property
    def remaining(self) -> int:
        return max(
            0,
            self.max_planning_calls - self.planning_calls,
        )

    def decide(
        self,
        event: PlanningEvent,
        event_id: str,
        has_plan: bool = False,
    ) -> PlanningDecision:

        if not event_id:
            raise ValueError("Planning event identifier is required")

        event = PlanningEvent(event)

        if event_id in self.processed_events:
            return PlanningDecision(
                False,
                "Event already processed",
                self.remaining,
            )

        self.processed_events.add(event_id)

        if self.remaining == 0:
            return PlanningDecision(
                False,
                "Planning budget exhausted",
                self.remaining,
            )

        should_plan = (
            event in REPLAN_EVENTS
            or (
                event == PlanningEvent.COMPLEX_REQUEST
                and not has_plan
            )
        )

        if not should_plan:
            return PlanningDecision(
                False,
                "Existing execution strategy sufficient",
                self.remaining,
            )

        self.planning_calls += 1

        return PlanningDecision(
            True,
            event.value,
            self.remaining,
        )

    def snapshot(self) -> dict:
        return {
            "max_planning_calls": self.max_planning_calls,
            "planning_calls": self.planning_calls,
            "processed_events": sorted(self.processed_events),
        }

    @classmethod
    def restore(cls, snapshot: dict):
        return cls(
            max_planning_calls=snapshot["max_planning_calls"],
            planning_calls=snapshot["planning_calls"],
            processed_events=set(snapshot["processed_events"]),
        )
