import os

from dotenv import load_dotenv

load_dotenv(".env")

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage as LCSystemMessage,
    ToolMessage as LCToolMessage,
)
from langchain_openai import ChatOpenAI
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def to_langchain_message(message):
    if isinstance(message, SystemMessage):
        return LCSystemMessage(content=message.content or "")

    if isinstance(message, UserMessage):
        return HumanMessage(content=message.content or "")

    if isinstance(message, AssistantMessage):
        return AIMessage(
            content=message.content or "",
            tool_calls=[
                {
                    "id": call.id,
                    "name": call.name,
                    "args": call.arguments,
                    "type": "tool_call",
                }
                for call in (message.tool_calls or [])
            ],
        )

    if isinstance(message, ToolMessage):
        return LCToolMessage(
            content=message.content or "",
            tool_call_id=message.id,
            status="error" if message.error else "success",
        )

    raise TypeError(f"Unsupported message: {type(message).__name__}")


def to_benchmark_message(response):
    if response.invalid_tool_calls:
        raise ValueError("Model returned invalid tool calls")

    calls = [
        ToolCall(
            id=call["id"],
            name=call["name"],
            arguments=call["args"],
            requestor="assistant",
        )
        for call in response.tool_calls
    ]

    content = response.content

    if not isinstance(content, str):
        content = response.text

    if not calls and not content.strip():
        raise ValueError("Model returned an empty response")

    return AssistantMessage(
        role="assistant",
        content=None if calls else content,
        tool_calls=calls or None,
        usage={
            "prompt_tokens": response.usage_metadata["input_tokens"],
            "completion_tokens": response.usage_metadata["output_tokens"],
        } if response.usage_metadata else None,
    )


class LangChainAgent(LLMAgent):
    def __init__(
        self,
        tools,
        domain_policy,
        llm=None,
        llm_args=None,
    ):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )

        self.client = ChatOpenAI(
            model=llm or os.environ["QUBRID_MODEL"],
            api_key=os.environ["QUBRID_API_KEY"],
            base_url=os.environ["QUBRID_BASE_URL"],
            temperature=0,
            max_tokens=2048,
            max_retries=0,
            timeout=90,
        )

        self.tool_schemas = [
            tool.openai_schema
            for tool in self.tools
        ]

        self.bound_model = self.client.bind_tools(
            self.tool_schemas
        )

    def generate_next_message(self, message, state):
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        messages = [
            to_langchain_message(item)
            for item in state.system_messages + state.messages
        ]

        kwargs = {}

        if self.llm_args.get("seed") is not None:
            kwargs["seed"] = self.llm_args["seed"]

        response = self.bound_model.invoke(
            messages,
            **kwargs,
        )

        assistant_message = to_benchmark_message(response)

        state.messages.append(assistant_message)

        return assistant_message, state
