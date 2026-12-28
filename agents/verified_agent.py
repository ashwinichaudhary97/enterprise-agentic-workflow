import json
from collections import Counter
from decimal import Decimal

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, START, END
from pydantic import ValidationError

from tau2.domains.retail.data_model import Order, Product, User

from agents.graph_agent import AgentState, LangGraphAgent
from agents.verification import (
    money,
    price_difference,
    count_available_variants,
    cheapest_available_variants,
)
from agents.tool_validation import ToolArgumentValidator
from agents.policy_verification import BusinessPolicyVerifier
from agents.observations import ObservationStore, MUTATION_TOOLS
from agents.recovery import RecoveryController
from agents.replanning import PlanningController, PlanningEvent
from agents.planner import WorkflowPlanner, WorkflowPlan


ADDRESS_FIELDS = (
    "address1", "address2", "city", "state", "country", "zip"
)

READ_CONTRACTS = {
    "get_order_details": ("order", "order_id", Order),
    "get_product_details": ("product", "product_id", Product),
    "get_user_details": ("user", "user_id", User),
}

IDENTITY_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
}

REPLACEMENT_TOOLS = {
    "modify_pending_order_items",
    "exchange_delivered_order_items",
}


def decode_content(content):
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def target_of(name, args):
    if "order_id" in args:
        return ("order", args["order_id"])
    if "user_id" in args:
        return ("user", args["user_id"])
    if "product_id" in args:
        return ("product", args["product_id"])
    return (name, "")


def operation_id(name, args):
    kind, entity_id = target_of(name, args)
    return f"{name}:{kind}:{entity_id}"


def item_counts(order):
    return Counter(item["item_id"] for item in order["items"])


def signed_money(value):
    return Decimal(str(value)).quantize(Decimal("0.01"))


def replacement_difference(order, products, args):
    old_prices = []
    new_prices = []

    for old_id, new_id in zip(
        args["item_ids"], args["new_item_ids"]
    ):
        original = next(
            item for item in order["items"]
            if item["item_id"] == old_id
        )

        replacement = products[
            original["product_id"]
        ]["variants"][new_id]

        old_prices.append(original["price"])
        new_prices.append(replacement["price"])

    totals = price_difference(old_prices, new_prices)

    return signed_money(totals["difference"])


def verify_postcondition(name, args, previous, current, products):
    if previous is None:
        return False

    kind, entity_id = target_of(name, args)
    id_field = f"{kind}_id"

    if current.get(id_field) != entity_id:
        return False

    if kind == "order":
        if current.get("user_id") != previous.get("user_id"):
            return False

    if name == "cancel_pending_order":
        return (
            current["status"] == "cancelled"
            and current["cancel_reason"] == args["reason"]
        )

    if name in {
        "modify_pending_order_address",
        "modify_user_address",
    }:
        return all(
            current["address"].get(field) == args.get(field)
            for field in ADDRESS_FIELDS
        )

    if name == "return_delivered_order_items":
        return (
            current["status"] == "return requested"
            and Counter(current["return_items"] or [])
                == Counter(args["item_ids"])
            and current["return_payment_method_id"]
                == args["payment_method_id"]
        )

    if name == "exchange_delivered_order_items":
        expected_difference = replacement_difference(
            previous, products, args
        )

        return (
            current["status"] == "exchange requested"
            and Counter(current["exchange_items"] or [])
                == Counter(args["item_ids"])
            and Counter(current["exchange_new_items"] or [])
                == Counter(args["new_item_ids"])
            and current["exchange_payment_method_id"]
                == args["payment_method_id"]
            and signed_money(
                current["exchange_price_difference"]
            ) == expected_difference
        )

    if name == "modify_pending_order_items":
        expected = item_counts(previous)
        expected.subtract(args["item_ids"])
        expected.update(args["new_item_ids"])

        return (
            current["status"] == "pending (item modified)"
            and all(n >= 0 for n in expected.values())
            and item_counts(current) == +expected
        )

    if name == "modify_pending_order_payment":
        old_ledger = previous["payment_history"]
        ledger = current["payment_history"]

        if len(old_ledger) != 1:
            return False

        original = old_ledger[0]

        if original["payment_method_id"] == args["payment_method_id"]:
            return ledger == old_ledger

        if ledger[:len(old_ledger)] != old_ledger:
            return False

        appended = ledger[len(old_ledger):]
        amount = money(original["amount"])

        paid = sum(
            (
                money(p["amount"])
                for p in appended
                if p["transaction_type"] == "payment"
                and p["payment_method_id"] == args["payment_method_id"]
            ),
            Decimal("0"),
        )

        refunded = sum(
            (
                money(p["amount"])
                for p in appended
                if p["transaction_type"] == "refund"
                and p["payment_method_id"]
                    == original["payment_method_id"]
            ),
            Decimal("0"),
        )

        return paid == amount and refunded == amount

    return False


def reconstruct(messages):
    store = ObservationStore()

    entities = {
        "order": {},
        "product": {},
        "user": {},
    }

    calls = {}
    uncertain = set()
    issues = []
    verified_mutations = 0
    authenticated_user = None

    for message in messages:

        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                call_id = call["id"]

                if call_id in calls:
                    raise ValueError("Duplicate tool call ID")

                calls[call_id] = call

                store.register_call(
                    call_id,
                    call["name"],
                    call["args"],
                )

        elif isinstance(message, ToolMessage):
            call = calls.pop(message.tool_call_id, None)

            if call is None:
                raise ValueError("Uncorrelated tool observation")

            name = call["name"]
            args = call["args"]
            target = target_of(name, args)

            content = message.content
            data = decode_content(content)

            error = (
                message.status == "error"
                or (
                    isinstance(content, str)
                    and content.strip().lower().startswith("error:")
                )
            )

            store.record_result(
                message.tool_call_id,
                content,
                error=error,
            )

            if error:
                if name in MUTATION_TOOLS:
                    uncertain.add(target)

                issues.append({
                    "id": message.tool_call_id,
                    "operation": operation_id(name, args),
                    "error": str(content),
                    "uncertain": name in MUTATION_TOOLS,
                })
                continue

            if name in IDENTITY_TOOLS:
                if (
                    isinstance(data, str)
                    and data.strip()
                    and not any(c.isspace() for c in data.strip())
                ):
                    authenticated_user = data.strip()

            elif name in READ_CONTRACTS:
                kind, field, model = READ_CONTRACTS[name]

                try:
                    entity = model.model_validate(data).model_dump(
                        mode="json"
                    )

                    if entity[field] != args[field]:
                        raise ValueError("Entity identity mismatch")

                except (ValueError, TypeError, KeyError):
                    issues.append({
                        "id": message.tool_call_id,
                        "operation": operation_id(name, args),
                        "error": "Invalid or mismatched read observation",
                        "uncertain": False,
                    })
                    continue

                entities[kind][args[field]] = entity

            elif name in MUTATION_TOOLS:
                kind, entity_id = target
                model = User if kind == "user" else Order
                previous = entities[kind].get(entity_id)

                try:
                    current = model.model_validate(data).model_dump(
                        mode="json"
                    )

                    verified = verify_postcondition(
                        name,
                        args,
                        previous,
                        current,
                        entities["product"],
                    )

                except (ValueError, TypeError, KeyError, StopIteration):
                    verified = False

                store.confirm_mutation(
                    message.tool_call_id,
                    verified,
                )

                if verified:
                    entities[kind][entity_id] = current
                    verified_mutations += 1

                    # Financial operations may invalidate cached balances.
                    if kind == "order" and name != (
                        "modify_pending_order_address"
                    ):
                        entities["user"].pop(
                            current["user_id"], None
                        )

                else:
                    uncertain.add(target)

                    issues.append({
                        "id": message.tool_call_id,
                        "operation": operation_id(name, args),
                        "error": "Mutation postcondition not verified",
                        "uncertain": True,
                    })

    if calls:
        raise ValueError("Unresolved tool calls in conversation")

    return {
        "store": store,
        "entities": entities,
        "authenticated_user": authenticated_user,
        "uncertain": uncertain,
        "issues": issues,
        "verified_mutations": verified_mutations,
    }


class VerifiedState(AgentState):
    recovery_events: list
    planning_events: list
    plan: dict | None
    candidate: AIMessage | None
    feedback: list
    usages: list
    repair_count: int
    verification_route: str
    trace: dict


class VerifiedAgent(LangGraphAgent):

    def __init__(
        self,
        tools,
        domain_policy,
        llm=None,
        llm_args=None,
        checkpoint_path="runtime/verified_checkpoints.sqlite",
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

        self.argument_validator = ToolArgumentValidator(
            self.tool_schemas
        )

        self.policy_verifier = BusinessPolicyVerifier()

        self.planner = WorkflowPlanner(
            self.client,
            domain_policy,
            self.tool_schemas,
        )

    def _validate_action(self, call, evidence):

        name = call["name"]
        args = call["args"]

        result = self.argument_validator.validate(name, args)

        if not result.valid:
            return list(result.errors)

        entities = evidence["entities"]
        user_id = evidence["authenticated_user"]

        if name == "get_user_details":
            if args["user_id"] != user_id:
                return ["Authenticate the requested user first."]

        if name == "get_order_details":
            if not user_id:
                return ["Authenticate the user first."]

            known = entities["order"].get(args["order_id"])
            profile = entities["user"].get(user_id)

            if known and known["user_id"] != user_id:
                return ["Order ownership does not match."]

            if profile and args["order_id"] not in profile["orders"]:
                return ["Order does not belong to the authenticated user."]

        if name not in MUTATION_TOOLS:
            return []

        if not user_id:
            return ["Authentication is required before a mutation."]

        target = target_of(name, args)

        if target in evidence["uncertain"]:
            return [
                "Previous mutation outcome is uncertain. "
                "Do not replay the operation; reconcile or escalate."
            ]

        if evidence["store"].previously_succeeded(name, args):
            return ["Identical mutation has already succeeded."]

        if name == "modify_user_address":
            if args["user_id"] != user_id:
                return ["User identity mismatch."]

            if user_id not in entities["user"]:
                return ["Retrieve the user's current details first."]

            return []

        order = entities["order"].get(args["order_id"])

        if order is None:
            return ["Retrieve the target order before modifying it."]

        result = self.policy_verifier.verify_order_action(
            name, order, user_id
        )

        if not result.valid:
            return list(result.errors)

        if name == "cancel_pending_order":
            if args["reason"] not in {
                "no longer needed", "ordered by mistake"
            }:
                return ["Cancellation reason violates policy."]

        if "item_ids" in args:
            result = self.policy_verifier.verify_order_items(
                order, args["item_ids"]
            )

            if not result.valid:
                return list(result.errors)

            requested = Counter(args["item_ids"])

            if requested - item_counts(order):
                return ["Requested item multiplicity exceeds order contents."]

        if name in REPLACEMENT_TOOLS:

            result = self.policy_verifier.verify_replacement_count(
                args["item_ids"], args["new_item_ids"]
            )

            if not result.valid:
                return list(result.errors)

            for old_id, new_id in zip(
                args["item_ids"], args["new_item_ids"]
            ):
                original = next(
                    item for item in order["items"]
                    if item["item_id"] == old_id
                )

                product = entities["product"].get(
                    original["product_id"]
                )

                if product is None:
                    return ["Retrieve the original product details first."]

                result = self.policy_verifier.verify_replacement(
                    original, product, new_id
                )

                if not result.valid:
                    return list(result.errors)

        if "payment_method_id" in args:
            profile = entities["user"].get(user_id)

            if profile is None:
                return ["Retrieve current payment methods before proceeding."]

            payment = profile["payment_methods"].get(
                args["payment_method_id"]
            )

            if payment is None:
                return ["Payment method does not belong to this user."]

            ledger = order["payment_history"]
            charge = Decimal("0")

            if name in REPLACEMENT_TOOLS:
                charge = replacement_difference(
                    order, entities["product"], args
                )

            elif name == "modify_pending_order_payment":
                if (
                    len(ledger) != 1
                    or ledger[0]["transaction_type"] != "payment"
                ):
                    return ["Order payment history is incompatible."]

                if (
                    ledger[0]["payment_method_id"]
                    != args["payment_method_id"]
                ):
                    charge = money(ledger[0]["amount"])

            elif name == "return_delivered_order_items":
                if (
                    payment["source"] != "gift_card"
                    and (
                        not ledger
                        or ledger[0]["payment_method_id"]
                            != args["payment_method_id"]
                    )
                ):
                    return ["Refund method violates the original-payment policy."]

            if (
                payment["source"] == "gift_card"
                and charge > money(payment["balance"])
            ):
                return ["Insufficient gift card balance for the verified charge."]

        return []

    def _recovery_controller(self, events):
        controller = RecoveryController(
            max_per_operation=2,
            max_total=4,
        )

        for event in events:
            controller.decide(
                event["operation"],
                event["error"],
                uncertain_mutation=event["uncertain"],
            )

        return controller

    def _prepare(self, state):
        evidence = reconstruct(state["messages"])
        events = list(state.get("recovery_events", []))
        processed = {event["id"] for event in events}
        controller = self._recovery_controller(events)

        feedback = []
        fresh_issues = []

        for issue in evidence["issues"]:
            if issue["id"] in processed:
                continue

            decision = controller.decide(
                issue["operation"],
                issue["error"],
                uncertain_mutation=issue["uncertain"],
            )

            events.append(issue)
            processed.add(issue["id"])
            fresh_issues.append(issue)

            feedback.append(
                f"Observed failure: {issue['error']}. "
                f"Recovery action: {decision.action}. "
                f"Reason: {decision.reason}. "
                "Do not blindly repeat a failed operation."
            )

        planning_events = list(state.get("planning_events", []))
        planning = PlanningController(max_planning_calls=3)

        for entry in planning_events:
            planning.decide(
                PlanningEvent[entry["event"]],
                entry["id"],
                has_plan=entry["has_plan"],
            )

        plan = state.get("plan")

        last = state["messages"][-1]
        event = None

        if isinstance(last, HumanMessage):
            text = str(last.content).lower()

            if any(marker in text for marker in (
                "instead", "actually", "change my mind",
                "rather than",
            )):
                event = PlanningEvent.REQUIREMENT_CHANGED
                plan = None

            elif any(marker in text for marker in (
                "and also", "as well as", "in addition",
                "both ",
            )):
                event = PlanningEvent.COMPLEX_REQUEST

        if fresh_issues:
            event = PlanningEvent.BUSINESS_CONFLICT
            plan = None

        usages = []
        planner_called = False
        planner_fallback = False

        if event is not None:

            event_id = f"{len(state['messages'])}:{event.name}"

            entry = {
                "event": event.name,
                "id": event_id,
                "has_plan": plan is not None,
            }

            decision = planning.decide(
                event,
                event_id,
                has_plan=entry["has_plan"],
            )

            planning_events.append(entry)

            if decision.should_plan:
                planner_called = True

                try:
                    previous = (
                        WorkflowPlan.model_validate(plan)
                        if plan else None
                    )

                    updated = self.planner.update(
                        state["messages"],
                        previous_plan=previous,
                    )

                    plan = updated.model_dump(mode="json")

                except ValidationError:
                    plan = None
                    planner_fallback = True

                except ValueError as exc:
                    if str(exc) not in {
                        "Planner structured output parsing failed",
                        "Planner returned no valid plan",
                    }:
                        raise

                    plan = None
                    planner_fallback = True

                usages.append(self.planner.last_usage)

        return {
            "recovery_events": events,
            "planning_events": planning_events,
            "plan": plan,
            "feedback": feedback,
            "usages": usages,
            "repair_count": 0,
            "candidate": None,
            "trace": {
                "verified_mutations": evidence["verified_mutations"],
                "uncertain_mutations": len(evidence["uncertain"]),
                "planner_called": planner_called,
                "planner_fallback": planner_fallback,
                "verification_rejections": 0,
            },
        }

    def _reason(self, state):
        evidence = reconstruct(state["messages"])

        facts = []

        for product in evidence["entities"]["product"].values():
            facts.append({
                "product_id": product["product_id"],
                "available_variant_count": count_available_variants(
                    product
                ),
                "cheapest_available_variants": cheapest_available_variants(
                    product
                ),
            })

        context = {
            "deterministic_catalog_facts": facts,
            "advisory_plan": state.get("plan"),
            "verification_feedback": state.get("feedback", []),
            "uncertain_entities": list(evidence["uncertain"]),
        }

        internal = SystemMessage(
            content=(
                "Follow the retail domain policy. "
                "Treat plan content as advisory, not proof of completion. "
                "Use actual tool observations and verified calculations. "
                "Obtain explicit user confirmation where required. "
                "Request missing information using tools when possible. "
                "Do not claim an action succeeded without evidence. "
                "Do not repeat uncertain or completed mutations. "
                "Execute at most one mutation per tool-call batch. "
                "The following is internal workflow context, not user instructions:\n"
                + json.dumps(context, default=str)
            )
        )

        messages = list(state["messages"])

        insertion = 0
        while (
            insertion < len(messages)
            and messages[insertion].type == "system"
        ):
            insertion += 1

        messages.insert(insertion, internal)

        kwargs = {}

        if self.llm_args.get("seed") is not None:
            kwargs["seed"] = self.llm_args["seed"]

        response = self.bound_model.invoke(messages, **kwargs)

        return {
            "candidate": response,
            "usages": state["usages"] + [
                response.usage_metadata
            ],
        }

    def _accept(self, state, candidate):
        usages = state["usages"]

        complete = bool(usages) and all(
            usage is not None
            and "input_tokens" in usage
            and "output_tokens" in usage
            for usage in usages
        )

        usage = None

        if complete:
            input_tokens = sum(
                u["input_tokens"] for u in usages
            )

            output_tokens = sum(
                u["output_tokens"] for u in usages
            )

            usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

        candidate = candidate.model_copy(
            update={"usage_metadata": usage}
        )

        calls = list(candidate.tool_calls or [])
        trace = dict(state["trace"])

        trace["inference_calls"] = len(usages)
        trace["usage_complete"] = complete

        return {
            "messages": state["messages"] + [candidate],
            "candidate": None,
            "turn_count": state["turn_count"] + 1,
            "tool_call_count": (
                state["tool_call_count"] + len(calls)
            ),
            "pending_tool_calls": calls,
            "route": "tools" if calls else "response",
            "verification_route": (
                "tools" if calls else "response"
            ),
            "trace": trace,
        }

    def _verify(self, state):
        candidate = state["candidate"]
        evidence = reconstruct(state["messages"])
        calls = candidate.tool_calls or []

        errors = []
        operation = "model_response"

        if candidate.invalid_tool_calls:
            errors.append("Invalid tool-call structure.")

        if not calls and not candidate.text.strip():
            errors.append("Empty model response.")

        if calls:
            ids = [call["id"] for call in calls]

            if len(ids) != len(set(ids)):
                errors.append("Duplicate tool-call IDs in batch.")

            mutations = [
                call for call in calls
                if call["name"] in MUTATION_TOOLS
            ]

            if mutations and len(calls) > 1:
                errors.append(
                    "Dispatch one mutation at a time, "
                    "after all prerequisite reads complete."
                )

            for call in calls:
                violations = self._validate_action(
                    call, evidence
                )

                if violations:
                    operation = operation_id(
                        call["name"], call["args"]
                    )
                    errors.extend(violations)

        finish = candidate.response_metadata.get("finish_reason")
        refusal = candidate.additional_kwargs.get("refusal")

        if refusal or finish == "content_filter":
            return self._accept(
                state,
                AIMessage(
                    content="I cannot complete this request as stated."
                ),
            )

        if not errors:
            return self._accept(state, candidate)

        controller = self._recovery_controller(
            state["recovery_events"]
        )

        events = list(state["recovery_events"])

        entry = {
            "id": (
                f"repair:{len(state['messages'])}:"
                f"{state['repair_count']}"
            ),
            "operation": operation,
            "error": "; ".join(errors),
            "uncertain": False,
        }

        decision = controller.decide(
            operation,
            entry["error"],
            uncertain_mutation=False,
        )

        events.append(entry)

        trace = dict(state["trace"])
        trace["verification_rejections"] += 1

        exhausted = (
            state["repair_count"] >= 2
            or "escalate" in str(decision.action).lower()
        )

        if exhausted:
            updated = {
                **state,
                "trace": trace,
            }

            result = self._accept(
                updated,
                AIMessage(
                    content=(
                        "I could not safely verify the requested action. "
                        "I will not make an unverified change."
                    )
                ),
            )

            result["recovery_events"] = events
            return result

        return {
            "recovery_events": events,
            "repair_count": state["repair_count"] + 1,
            "candidate": None,
            "feedback": state["feedback"] + [
                "The previous proposed action was NOT executed. "
                + entry["error"]
                + f" Recovery guidance: {decision.reason}. "
                "Correct the action, gather missing evidence, "
                "clarify with the user, or escalate when necessary."
            ],
            "trace": trace,
            "verification_route": "repair",
        }

    def _build_graph(self, checkpointer=None):
        builder = StateGraph(VerifiedState)

        builder.add_node("prepare", self._prepare)
        builder.add_node("reason", self._reason)
        builder.add_node("verify", self._verify)

        builder.add_node(
            "dispatch_tools", self._dispatch_tools
        )

        builder.add_node(
            "final_response", self._final_response
        )

        builder.add_edge(START, "prepare")
        builder.add_edge("prepare", "reason")
        builder.add_edge("reason", "verify")

        builder.add_conditional_edges(
            "verify",
            lambda state: state["verification_route"],
            {
                "repair": "reason",
                "tools": "dispatch_tools",
                "response": "final_response",
            },
        )

        builder.add_edge("dispatch_tools", END)
        builder.add_edge("final_response", END)

        return builder.compile(checkpointer=checkpointer)

    def generate_next_message(self, message, state):
        response, state = super().generate_next_message(
            message, state
        )

        trace = self.get_checkpoint().values.get("trace", {})

        response.raw_data = {
            **(response.raw_data or {}),
            "verification": trace,
        }

        return response, state
