
import pytest

from agents.replanning import (
    PlanningController,
    PlanningEvent,
)


def test_initial_complex_request():
    controller = PlanningController()

    result = controller.decide(
        PlanningEvent.COMPLEX_REQUEST,
        "E1",
    )

    assert result.should_plan
    assert controller.planning_calls == 1


def test_existing_plan_not_recreated():
    controller = PlanningController()

    result = controller.decide(
        PlanningEvent.COMPLEX_REQUEST,
        "E1",
        has_plan=True,
    )

    assert not result.should_plan
    assert controller.planning_calls == 0


@pytest.mark.parametrize("event", [
    PlanningEvent.REQUIREMENT_CHANGED,
    PlanningEvent.BUSINESS_CONFLICT,
    PlanningEvent.ALTERNATIVE_REQUIRED,
    PlanningEvent.PLAN_INFEASIBLE,
])
def test_significant_event_triggers_replanning(event):
    controller = PlanningController()

    result = controller.decide(
        event,
        "E1",
        has_plan=True,
    )

    assert result.should_plan


@pytest.mark.parametrize("event", [
    PlanningEvent.SIMPLE_REQUEST,
    PlanningEvent.TOOL_SUCCEEDED,
    PlanningEvent.USER_CONFIRMED,
    PlanningEvent.ROUTINE_OBSERVATION,
])
def test_routine_event_skips_planning(event):
    controller = PlanningController()

    result = controller.decide(event, "E1")

    assert not result.should_plan
    assert controller.planning_calls == 0


def test_duplicate_event():
    controller = PlanningController()

    first = controller.decide(
        PlanningEvent.BUSINESS_CONFLICT,
        "E1",
    )

    second = controller.decide(
        PlanningEvent.BUSINESS_CONFLICT,
        "E1",
    )

    assert first.should_plan
    assert not second.should_plan
    assert controller.planning_calls == 1


def test_planning_budget():
    controller = PlanningController()

    for index in range(3):
        result = controller.decide(
            PlanningEvent.REQUIREMENT_CHANGED,
            f"E{index}",
        )
        assert result.should_plan

    result = controller.decide(
        PlanningEvent.PLAN_INFEASIBLE,
        "E4",
    )

    assert not result.should_plan
    assert result.remaining == 0
    assert controller.planning_calls == 3


def test_remaining_budget():
    controller = PlanningController()

    result = controller.decide(
        PlanningEvent.COMPLEX_REQUEST,
        "E1",
    )

    assert result.remaining == 2


def test_checkpoint_restoration():
    controller = PlanningController()

    controller.decide(
        PlanningEvent.COMPLEX_REQUEST,
        "E1",
    )

    restored = PlanningController.restore(
        controller.snapshot()
    )

    assert restored.planning_calls == 1
    assert restored.remaining == 2

    result = restored.decide(
        PlanningEvent.COMPLEX_REQUEST,
        "E1",
    )

    assert not result.should_plan


def test_session_isolation():
    first = PlanningController()
    second = PlanningController()

    first.decide(
        PlanningEvent.COMPLEX_REQUEST,
        "E1",
    )

    assert second.planning_calls == 0
    assert not second.processed_events


def test_missing_event_identifier():
    controller = PlanningController()

    with pytest.raises(ValueError):
        controller.decide(
            PlanningEvent.COMPLEX_REQUEST,
            "",
        )


def test_invalid_budget():
    with pytest.raises(ValueError):
        PlanningController(max_planning_calls=0)


def test_routine_turns_do_not_consume_budget():
    controller = PlanningController()

    for index in range(20):
        controller.decide(
            PlanningEvent.TOOL_SUCCEEDED,
            f"E{index}",
        )

    assert controller.remaining == 3
    assert controller.planning_calls == 0
