import sqlite3
from pathlib import Path
from uuid import uuid4
from typing import Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_core.messages import BaseMessage
from langgraph.graph import END, START, StateGraph
from tau2.data_model.message import MultiToolMessage, ToolMessage

from agents.baseline import (
    LangChainAgent,
    to_benchmark_message,
    to_langchain_message,
)


class AgentState(TypedDict):
    messages: list[BaseMessage]
    turn_count: int
    tool_call_count: int
    tool_error_count: int
    pending_tool_calls: list[dict]
    route: Literal["tools", "response"]


class LangGraphAgent(LangChainAgent):

    def __init__(
        self,
        tools,
        domain_policy,
        llm=None,
        llm_args=None,
        checkpoint_path="runtime/checkpoints.sqlite",
        thread_id=None,
    ):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )

        self.turn_count = 0
        self.tool_call_count = 0
        self.tool_error_count = 0

        self.thread_id = thread_id or uuid4().hex

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.connection = sqlite3.connect(
            str(checkpoint_path),
            check_same_thread=False,
        )

        self.checkpointer = SqliteSaver(
            self.connection
        )

        self.graph_config = {
            "configurable": {
                "thread_id": self.thread_id
            }
        }

        self.graph = self._build_graph(
            self.checkpointer
        )

        self.restore_counters()

    def _reason(self, state: AgentState):
        kwargs = {}

        if self.llm_args.get("seed") is not None:
            kwargs["seed"] = self.llm_args["seed"]

        response = self.bound_model.invoke(
            state["messages"],
            **kwargs,
        )

        if response.invalid_tool_calls:
            raise ValueError("Model returned invalid tool calls")

        calls = list(response.tool_calls or [])

        return {
            "messages": state["messages"] + [response],
            "turn_count": state["turn_count"] + 1,
            "tool_call_count": (
                state["tool_call_count"] + len(calls)
            ),
            "pending_tool_calls": calls,
            "route": "tools" if calls else "response",
        }

    @staticmethod
    def _route(state: AgentState):
        return state["route"]

    @staticmethod
    def _dispatch_tools(state: AgentState):
        return {
            "route": "tools",
        }

    @staticmethod
    def _final_response(state: AgentState):
        return {
            "route": "response",
            "pending_tool_calls": [],
        }

    def _build_graph(self, checkpointer=None):
        builder = StateGraph(AgentState)

        builder.add_node("reason", self._reason)
        builder.add_node("dispatch_tools", self._dispatch_tools)
        builder.add_node("final_response", self._final_response)

        builder.add_edge(START, "reason")

        builder.add_conditional_edges(
            "reason",
            self._route,
            {
                "tools": "dispatch_tools",
                "response": "final_response",
            },
        )

        builder.add_edge("dispatch_tools", END)
        builder.add_edge("final_response", END)

        return builder.compile(
            checkpointer=checkpointer
        )

    def get_checkpoint(self):
        return self.graph.get_state(
            self.graph_config
        )

    def restore_counters(self):
        values = self.get_checkpoint().values

        self.turn_count = values.get(
            "turn_count", 0
        )
        self.tool_call_count = values.get(
            "tool_call_count", 0
        )
        self.tool_error_count = values.get(
            "tool_error_count", 0
        )

    def restore_conversation(self):
        from langchain_core.messages import (
            AIMessage,
            HumanMessage,
            SystemMessage as LCSystemMessage,
            ToolMessage as LCToolMessage,
        )
        from tau2.data_model.message import (
            SystemMessage,
            UserMessage,
            ToolMessage,
        )

        checkpoint = self.get_checkpoint()
        values = checkpoint.values

        if not values:
            raise ValueError("No checkpoint available")

        if checkpoint.next:
            raise ValueError(
                "Cannot restore an incomplete graph invocation"
            )

        if values.get("pending_tool_calls"):
            raise ValueError(
                "Outstanding tools require environment reconciliation"
            )

        state = self.get_init_state()

        system_messages = []
        messages = []

        for message in values["messages"]:
            if isinstance(message, LCSystemMessage):
                system_messages.append(
                    SystemMessage(
                        role="system",
                        content=message.content,
                    )
                )
            elif isinstance(message, HumanMessage):
                messages.append(
                    UserMessage(
                        role="user",
                        content=message.content,
                    )
                )
            elif isinstance(message, AIMessage):
                messages.append(
                    to_benchmark_message(message)
                )
            elif isinstance(message, LCToolMessage):
                messages.append(
                    ToolMessage(
                        id=message.tool_call_id,
                        role="tool",
                        content=message.content,
                        requestor="assistant",
                        error=message.status == "error",
                    )
                )
            else:
                raise TypeError(
                    f"Unsupported checkpoint message: {type(message)}"
                )

        state.system_messages = system_messages
        state.messages = messages

        self.restore_counters()

        return state

    def close(self):
        self.connection.close()

    def generate_next_message(self, message, state):
        incoming = (
            message.tool_messages
            if isinstance(message, MultiToolMessage)
            else [message]
        )

        state.messages.extend(incoming)

        self.tool_error_count += sum(
            int(bool(item.error))
            for item in incoming
            if isinstance(item, ToolMessage)
        )

        graph_state = {
            "messages": [
                to_langchain_message(item)
                for item in state.system_messages + state.messages
            ],
            "turn_count": self.turn_count,
            "tool_call_count": self.tool_call_count,
            "tool_error_count": self.tool_error_count,
            "pending_tool_calls": [],
            "route": "response",
        }

        result = self.graph.invoke(
            graph_state,
            config=self.graph_config,
        )

        self.turn_count = result["turn_count"]
        self.tool_call_count = result["tool_call_count"]
        self.tool_error_count = result["tool_error_count"]

        assistant_message = to_benchmark_message(
            result["messages"][-1]
        )

        state.messages.append(assistant_message)

        return assistant_message, state
