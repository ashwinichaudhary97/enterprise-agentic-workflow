"""Session-isolated application adapter for the frozen E03 agent."""

import os
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from threading import RLock
from time import perf_counter
from uuid import uuid4

from agents.recovered_agent import RecoveredAgent
from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment


@dataclass
class TurnResult:
    response: str
    events: list[dict]
    elapsed_seconds: float
    reasoning_turns: int
    tool_calls: int
    tool_errors: int


class RetailSession:
    """Own an independent agent, environment and checkpoint database."""

    TRACE_FIELDS = (
        "planner_called",
        "planner_fallback",
        "verification_rejections",
        "verified_mutations",
        "uncertain_mutations",
        "prerequisite_reads",
        "autonomous_discovery_reads",
        "inference_calls",
        "usage_complete",
    )

    def __init__(self, max_steps=50, max_tools=50):
        if max_steps < 1 or max_tools < 1:
            raise ValueError("Execution limits must be positive.")

        self.session_id = uuid4().hex
        self.lock = RLock()
        self.max_steps = max_steps
        self.max_tools = max_tools
        self.steps = 0
        self.executed_tools = 0
        self.failed_tools = 0
        self.closed = False
        self.interrupted = False
        self.events = []

        self.directory = TemporaryDirectory(
            prefix="retail_session_"
        )

        try:
            self.environment = get_environment()

            self.agent = RecoveredAgent(
                tools=self.environment.get_tools(),
                domain_policy=self.environment.get_policy(),
                llm=os.environ["QUBRID_MODEL"],
                llm_args={"seed": 42},
                checkpoint_path=os.path.join(
                    self.directory.name,
                    "checkpoint.sqlite",
                ),
                thread_id=self.session_id,
            )

            self.state = self.agent.get_init_state()

        except Exception:
            if hasattr(self, "agent"):
                self.agent.close()
            self.directory.cleanup()
            raise

    def send(self, message):
        message = message.strip()

        if not message:
            raise ValueError("Enter a non-empty request.")

        if len(message) > 4000:
            raise ValueError("Request exceeds 4000 characters.")

        with self.lock:

            if self.closed or self.interrupted:
                raise RuntimeError(
                    "Start a new session before continuing."
                )

            started = perf_counter()
            events = []
            self.events = events

            incoming = UserMessage(
                role="user",
                content=message,
            )

            try:
                while self.steps < self.max_steps:
                    self.steps += 1

                    response, self.state = (
                        self.agent.generate_next_message(
                            incoming,
                            self.state,
                        )
                    )

                    trace = (response.raw_data or {}).get(
                        "verification", {}
                    )

                    events.append({
                        "type": "verification",
                        **{
                            key: trace[key]
                            for key in self.TRACE_FIELDS
                            if key in trace
                        },
                    })

                    calls = list(response.tool_calls or [])

                    if not calls:
                        return TurnResult(
                            response=response.content or "",
                            events=list(events),
                            elapsed_seconds=round(
                                perf_counter() - started, 2
                            ),
                            reasoning_turns=self.steps,
                            tool_calls=self.executed_tools,
                            tool_errors=self.failed_tools,
                        )

                    if (
                        self.executed_tools + len(calls)
                        > self.max_tools
                    ):
                        raise RuntimeError(
                            "Session tool limit reached."
                        )

                    observations = []

                    for call in calls:
                        self.executed_tools += 1

                        event = {
                            "type": "tool",
                            "name": call.name,
                            "status": "started",
                        }

                        events.append(event)

                        observation = (
                            self.environment.get_response(call)
                        )

                        observations.append(observation)

                        if observation.error:
                            self.failed_tools += 1
                            event["status"] = "error"
                        else:
                            event["status"] = "success"

                    incoming = (
                        observations[0]
                        if len(observations) == 1
                        else MultiToolMessage(
                            role="tool",
                            tool_messages=observations,
                        )
                    )

                raise RuntimeError(
                    "Session execution limit reached."
                )

            except Exception as exc:
                self.interrupted = True

                events.append({
                    "type": "session",
                    "status": "interrupted",
                    "error_type": type(exc).__name__,
                })

                raise

    def close(self):
        """Discard the sandbox and release checkpoint resources."""

        with self.lock:
            if self.closed:
                return

            self.closed = True

            try:
                self.agent.close()
            finally:
                self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
