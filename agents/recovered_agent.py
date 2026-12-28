from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from agents.verified_agent import (
    VerifiedAgent,
    MUTATION_TOOLS,
    REPLACEMENT_TOOLS,
    reconstruct,
    target_of,
)


class RecoveredAgent(VerifiedAgent):

    def __init__(
        self,
        tools,
        domain_policy,
        llm=None,
        llm_args=None,
        checkpoint_path="runtime/recovered_checkpoints.sqlite",
        thread_id=None,
    ):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
            checkpoint_path=checkpoint_path,
            thread_id=thread_id,
        )

    def _read_candidate(self, name, args):
        return AIMessage(
            content="",
            tool_calls=[{
                "id": "prerequisite_" + uuid4().hex,
                "name": name,
                "args": args,
                "type": "tool_call",
            }],
        )

    def _past_calls(self, messages):
        return [
            call
            for message in messages
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        ]

    def _safe_read(self, name, args, state, evidence):
        candidate = self._read_candidate(name, args)
        call = candidate.tool_calls[0]

        if self._validate_action(call, evidence):
            return None

        previous = [
            c for c in self._past_calls(state["messages"])
            if c["name"] == name and c["args"] == args
        ]

        failed = {
            issue["id"]
            for issue in evidence["issues"]
        }

        # Never automatically replay the last failed read.
        if previous and previous[-1]["id"] in failed:
            return None

        return candidate

    def _prerequisite(self, call, state, evidence):

        name = call["name"]
        args = call["args"]

        if not self.argument_validator.validate(name, args).valid:
            return None

        user_id = evidence["authenticated_user"]

        if not user_id:
            return None

        entities = evidence["entities"]
        profile = entities["user"].get(user_id)

        def profile_read():
            return self._safe_read(
                "get_user_details",
                {"user_id": user_id},
                state,
                evidence,
            )

        if name == "get_order_details":
            if profile is None:
                return profile_read()

            return None

        if name not in MUTATION_TOOLS:
            return None

        if target_of(name, args) in evidence["uncertain"]:
            return None

        if evidence["store"].previously_succeeded(name, args):
            return None

        if name == "modify_user_address":
            if args["user_id"] == user_id and profile is None:
                return profile_read()

            return None

        order_id = args.get("order_id")
        order = entities["order"].get(order_id)

        if order is not None and order["user_id"] != user_id:
            return None

        if order is None:
            if profile is None:
                return profile_read()

            if order_id in profile["orders"]:
                return self._safe_read(
                    "get_order_details",
                    {"order_id": order_id},
                    state,
                    evidence,
                )

            return None

        # Always refresh payment evidence following invalidation.
        if "payment_method_id" in args and profile is None:
            return profile_read()

        if name in REPLACEMENT_TOOLS:
            original_items = {
                item["item_id"]: item
                for item in order["items"]
            }

            for item_id in args["item_ids"]:
                original = original_items.get(item_id)

                if original is None:
                    return None

                product_id = original["product_id"]

                if product_id not in entities["product"]:
                    return self._safe_read(
                        "get_product_details",
                        {"product_id": product_id},
                        state,
                        evidence,
                    )

        return None

    def _discover_order(self, state, evidence):

        user_id = evidence["authenticated_user"]
        profile = evidence["entities"]["user"].get(user_id)

        if not profile:
            return None

        user_text = "\n".join(
            str(message.content).lower()
            for message in state["messages"]
            if isinstance(message, HumanMessage)
        )

        order_related = any(word in user_text for word in (
            "order", "exchange", "return", "cancel",
            "shipping", "shipped", "delivery", "refund",
            "payment", "item",
        ))

        if not order_related:
            return None

        owned_orders = list(dict.fromkeys(profile["orders"]))

        attempted = {
            call["args"]["order_id"]
            for call in self._past_calls(state["messages"])
            if call["name"] == "get_order_details"
            and "order_id" in call["args"]
        }

        if len(attempted.intersection(owned_orders)) >= 6:
            return None

        # Prioritize explicit identifiers when provided.
        explicit = [
            order_id for order_id in owned_orders
            if order_id.lower() in user_text
        ]

        ordered_ids = explicit + [
            order_id for order_id in owned_orders
            if order_id not in explicit
        ]

        for order_id in ordered_ids:
            if order_id in attempted:
                continue

            if order_id in evidence["entities"]["order"]:
                continue

            candidate = self._safe_read(
                "get_order_details",
                {"order_id": order_id},
                state,
                evidence,
            )

            if candidate is not None:
                return candidate

        return None

    def _reason(self, state):
        evidence = reconstruct(state["messages"])

        discovery = self._discover_order(state, evidence)

        if discovery is not None:
            trace = dict(state["trace"])
            trace["autonomous_discovery_reads"] = (
                trace.get("autonomous_discovery_reads", 0) + 1
            )

            return {
                "candidate": discovery,
                "trace": trace,
            }

        feedback = list(state.get("feedback", []))

        feedback.append(
            "Treat distinct requested actions as separate objectives. "
            "Compare retrieved orders against every objective, including "
            "their actual status, address and item contents. "
            "Do not assume different requested actions concern the same order. "
            "An existing matching value does not prove an explicitly "
            "requested update operation has been performed. "
            "Follow policy and obtain confirmation before mutations. "
            "If a missing prerequisite can be retrieved through an "
            "authorized tool, retrieve it rather than refusing. "
            "After prerequisite retrieval, continue previously confirmed "
            "actions if the relevant terms have not changed. "
            "Never claim a reminder or future execution was scheduled "
            "unless an actual tool supports and confirms it."
        )

        return super()._reason({
            **state,
            "feedback": feedback,
        })

    def _accept(self, state, candidate):
        result = super()._accept(state, candidate)

        # Deterministic read selection may require no inference.
        if not state["usages"]:
            accepted = result["messages"][-1]

            result["messages"][-1] = accepted.model_copy(
                update={
                    "usage_metadata": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    }
                }
            )

            result["trace"]["usage_complete"] = True

        return result

    def _verify(self, state):
        candidate = state["candidate"]
        evidence = reconstruct(state["messages"])
        calls = candidate.tool_calls or []

        if (
            len(calls) == 1
            and not candidate.invalid_tool_calls
            and not candidate.additional_kwargs.get("refusal")
            and candidate.response_metadata.get("finish_reason")
                != "content_filter"
        ):
            prerequisite = self._prerequisite(
                calls[0], state, evidence
            )

            if prerequisite is not None:

                trace = dict(state["trace"])
                trace["prerequisite_reads"] = (
                    trace.get("prerequisite_reads", 0) + 1
                )

                trace["deferred_action"] = calls[0]["name"]

                return self._accept(
                    {**state, "trace": trace},
                    prerequisite,
                )

        violations = []

        for call in calls:
            violations.extend(
                self._validate_action(call, evidence)
            )

        result = super()._verify(state)

        trace = dict(result.get("trace", state["trace"]))

        if violations:
            trace["rejection_reasons"] = (
                trace.get("rejection_reasons", []) + violations
            )

        result["trace"] = trace

        # Provide a meaningful explanation if recovery is exhausted.
        if (
            violations
            and result.get("verification_route") == "response"
            and "messages" in result
        ):
            message = result["messages"][-1]

            if message.content == (
                "I could not safely verify the requested action. "
                "I will not make an unverified change."
            ):
                result["messages"][-1] = message.model_copy(
                    update={
                        "content": (
                            "I could not safely complete the requested "
                            "action. The unresolved issue is: "
                            + "; ".join(violations)
                            + " No unverified change has been made "
                              "by this attempt."
                        )
                    }
                )

        return result
