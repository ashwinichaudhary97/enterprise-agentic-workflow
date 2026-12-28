
import json

from dataclasses import dataclass, field
from typing import Any


MUTATION_TOOLS = frozenset({
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
})


@dataclass
class Observation:
    call_id: str
    tool_name: str
    arguments: dict
    status: str
    data: Any = None
    error: str | None = None


@dataclass
class ObservationStore:
    pending: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)
    successful_mutations: set = field(default_factory=set)

    @staticmethod
    def signature(name: str, arguments: dict) -> str:
        return json.dumps(
            {"name": name, "arguments": arguments},
            sort_keys=True,
            separators=(",", ":"),
        )

    def register_call(
        self,
        call_id: str,
        name: str,
        arguments: dict,
    ):
        if not call_id:
            raise ValueError("Missing tool call identifier")

        if call_id in self.pending or call_id in self.observations:
            raise ValueError("Duplicate tool call identifier")

        self.pending[call_id] = {
            "name": name,
            "arguments": dict(arguments),
        }

    def record_result(
        self,
        call_id: str,
        content: Any,
        error: bool = False,
    ) -> Observation:

        if call_id not in self.pending:
            raise ValueError("Unmatched tool observation")

        call = self.pending.pop(call_id)

        data = content

        if isinstance(content, str):
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                data = content

        explicit_error = (
            isinstance(data, dict)
            and bool(data.get("error"))
        )

        text_error = (
            isinstance(data, str)
            and data.strip().lower().startswith(
                ("error:", "exception:")
            )
        )

        if error or explicit_error or text_error:
            status = "failed"
            error_message = str(content)

        elif data is None or (
            isinstance(data, str) and not data.strip()
        ):
            status = "unverified"
            error_message = None

        elif call["name"] in MUTATION_TOOLS:
            status = "unverified"
            error_message = None

        else:
            status = "observed"
            error_message = None

        observation = Observation(
            call_id=call_id,
            tool_name=call["name"],
            arguments=call["arguments"],
            status=status,
            data=data,
            error=error_message,
        )

        self.observations[call_id] = observation

        if status == "observed":
            self.observe_entities(data)

        return observation

    def observe_entities(self, data: Any):
        if not isinstance(data, dict):
            return

        for entity_type, key in [
            ("order", "order_id"),
            ("product", "product_id"),
            ("user", "user_id"),
        ]:
            identifier = data.get(key)

            if isinstance(identifier, str) and identifier:
                self.entities.setdefault(
                    entity_type, {}
                )[identifier] = dict(data)

                # Avoid interpreting an order's user_id
                # as a complete user record.
                break

    def latest_entity(
        self,
        entity_type: str,
        identifier: str,
    ):
        return self.entities.get(
            entity_type, {}
        ).get(identifier)

    def confirm_mutation(
        self,
        call_id: str,
        verified: bool,
    ) -> bool:

        observation = self.observations[call_id]

        if observation.tool_name not in MUTATION_TOOLS:
            return False

        if observation.status == "failed":
            return False

        if not verified:
            return False

        observation.status = "succeeded"

        self.successful_mutations.add(
            self.signature(
                observation.tool_name,
                observation.arguments,
            )
        )

        self.observe_entities(observation.data)

        return True

    def previously_succeeded(
        self,
        name: str,
        arguments: dict,
    ) -> bool:

        return self.signature(
            name, arguments
        ) in self.successful_mutations
