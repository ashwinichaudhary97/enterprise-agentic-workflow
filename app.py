"""Interactive demonstration of the evaluated E03 retail agent."""

import json
from hmac import compare_digest
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from demo.session import RetailSession
from tau2.domains.retail.data_model import get_db


ROOT = Path(__file__).resolve().parent

CSS = """
.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
}
.hero {
    background: linear-gradient(120deg, #101c35, #173d54);
    color: #f8fafc;
    border-radius: 18px;
    padding: 24px;
    margin-bottom: 12px;
}
.hero h1 {
    color: white !important;
    font-size: clamp(24px, 3vw, 36px);
    margin: 0 0 10px;
}
.hero p {
    color: #cbd5e1;
    margin: 0;
}
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 12px 0 20px;
}
.metric-card {
    border: 1px solid var(--border-color-primary);
    background: var(--block-background-fill);
    border-radius: 14px;
    padding: 18px;
}
.metric-card small {
    color: var(--body-text-color-subdued);
}
.metric-card strong {
    display: block;
    font-size: 29px;
    margin: 8px 0;
}
.metric-card .positive {
    color: #16a34a;
}
@media (max-width: 700px) {
    .metric-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
"""


def benchmark_metrics():
    source = ROOT / "results/heldout/summary.json"

    data = json.loads(
        source.read_text(encoding="utf-8-sig")
    )

    baseline = data["results"]["e00"]
    final = data["results"]["e03_recovered"]

    a = baseline["task_status"]
    b = final["task_status"]

    common = [
        task for task in a.keys() & b.keys()
        if a[task] in {"pass", "fail"}
        and b[task] in {"pass", "fail"}
    ]

    baseline_rate = sum(
        a[task] == "pass" for task in common
    ) / len(common)

    final_rate = sum(
        b[task] == "pass" for task in common
    ) / len(common)

    return {
        "baseline": baseline_rate,
        "final": final_rate,
        "relative": (final_rate / baseline_rate) - 1,
        "paired": len(common),
        "baseline_full": baseline["operational_success"],
        "final_full": final["operational_success"],
        "coverage": final["coverage"],
    }


def metric_cards():
    m = benchmark_metrics()

    cards = [
        ("Baseline success", f'{m["baseline"]:.2%}', ""),
        ("Final agent success", f'{m["final"]:.2%}', "positive"),
        ("Relative improvement", f'+{m["relative"]:.0%}', "positive"),
        ("Paired held-out tasks", str(m["paired"]), ""),
    ]

    content = "".join(
        f'<div class="metric-card"><small>{label}</small>'
        f'<strong class="{style}">{value}</strong></div>'
        for label, value, style in cards
    )

    return f'<div class="metric-grid">{content}</div>'


def example_requests():
    """Read example identities from the sandbox, not benchmark tasks."""

    db = get_db()

    pending = next(
        order for order in db.orders.values()
        if order.status == "pending"
    )

    delivered = next(
        order for order in db.orders.values()
        if order.status == "delivered"
    )

    pending_user = db.users[pending.user_id]
    delivered_user = db.users[delivered.user_id]

    return [
        (
            "Check order",
            f"My demo email is {pending_user.email}. "
            f"Could you check order {pending.order_id}?"
        ),
        (
            "Cancel order",
            f"My demo email is {pending_user.email}. "
            f"I would like to cancel order {pending.order_id} "
            "because I no longer need it."
        ),
        (
            "Return item",
            f"My demo email is {delivered_user.email}. "
            f"I would like to return the "
            f"{delivered.items[0].name} from "
            f"order {delivered.order_id}."
        ),
    ]


def format_events(events):
    """Display observable execution metadata only."""

    rows = []

    for event in events:
        kind = event.get("type")

        if kind == "tool":
            rows.append([
                "Tool",
                event.get("name", ""),
                event.get("status", ""),
            ])

        elif kind == "verification":
            if event.get("planner_called"):
                rows.append([
                    "Planning",
                    "Dynamic planner",
                    "Fallback" if event.get("planner_fallback")
                    else "Invoked",
                ])

            for field, label in [
                ("verification_rejections", "Rejected actions"),
                ("prerequisite_reads", "Prerequisite retrieval"),
                ("autonomous_discovery_reads", "Autonomous discovery"),
                ("verified_mutations", "Verified mutations in history"),
                ("uncertain_mutations", "Uncertain mutation outcomes"),
                ("inference_calls", "Recorded inference calls"),
            ]:
                if field in event:
                    rows.append([
                        "Verification",
                        label,
                        str(event[field]),
                    ])

        elif kind == "session":
            rows.append([
                "Session",
                "Execution interrupted",
                event.get("error_type", "Error"),
            ])

    return rows


class DemoController:
    """Bound session creation and disable paid execution by default."""

    def __init__(
        self,
        live_enabled=False,
        session_factory=RetailSession,
        max_sessions=6,
        max_requests=25,
        access_code="",
    ):
        self.live_enabled = live_enabled
        self.access_code = access_code
        self.session_factory = session_factory
        self.max_sessions = max_sessions
        self.max_requests = max_requests
        self.requests_used = 0
        self.sessions = {}
        self.lock = RLock()

    def release(self, session_id):
        with self.lock:
            session = self.sessions.pop(session_id, None)

        if session is not None:
            session.close()

    def submit(self, message, history, session_id, access_code=""):
        history = list(history or [])
        message = (message or "").strip()

        if not message:
            return (
                "", history, [], "No request submitted.",
                "Enter a request.", session_id,
            )

        if len(message) > 4000:
            return (
                message, history, [], "Request rejected.",
                "Maximum request length: 4000 characters.",
                session_id,
            )

        if not self.live_enabled:
            return (
                message, history, [], "No inference executed.",
                "Preview mode: live inference is disabled.",
                session_id,
            )

        if self.access_code and not compare_digest(
            (access_code or "").encode("utf-8"),
            self.access_code.encode("utf-8"),
        ):
            return (
                message, history, [], "Access denied.",
                "A valid demo access code is required.",
                session_id,
            )

        session = None

        try:
            with self.lock:
                if self.requests_used >= self.max_requests:
                    raise RuntimeError("Request budget exhausted.")

                session = self.sessions.get(session_id)

                if session is None:
                    if len(self.sessions) >= self.max_sessions:
                        raise RuntimeError("Session capacity reached.")

                    session = self.session_factory()
                    self.sessions[session_id] = session

                self.requests_used += 1

            result = session.send(message)

            history.extend([
                {"role": "user", "content": message},
                {"role": "assistant", "content": result.response},
            ])

            stats = (
                f"**{result.elapsed_seconds:.2f}s** last request | "
                f"**{result.reasoning_turns}** agent turns | "
                f"**{result.tool_calls}** tool calls | "
                f"**{result.tool_errors}** tool errors"
            )

            return (
                "", history, format_events(result.events),
                stats, "Request completed.", session_id,
            )

        except Exception:
            history.extend([
                {"role": "user", "content": message},
                {
                    "role": "assistant",
                    "content": (
                        "Execution could not be completed. "
                        "An interrupted action is not automatically "
                        "retried. Reset the sandbox before continuing."
                    ),
                },
            ])

            events = (
                getattr(session, "events", [])
                if session is not None else []
            )

            return (
                "", history, format_events(events),
                "Execution interrupted.",
                "Reset the session or contact the demo owner.",
                session_id,
            )

    def reset(self, session_id):
        self.release(session_id)

        return (
            "", [], [], "No execution yet.",
            "Sandbox reset.", uuid4().hex,
        )


def resolve_live_config(requested, host, access_code):
    """Fail closed if a public deployment lacks protection."""

    if not requested:
        return False

    if host not in {"127.0.0.1", "localhost", "::1"}:
        return (
            len(access_code) >= 16
            and bool(os.getenv("QUBRID_API_KEY"))
        )

    return True


def build_app(live_enabled=None):

    if live_enabled is None:
        live_enabled = (
            os.getenv("DEMO_LIVE_ENABLED", "0") == "1"
        )

    access_code = os.getenv("DEMO_ACCESS_CODE", "")
    host = os.getenv("DEMO_HOST", "127.0.0.1")

    live_enabled = resolve_live_config(
        live_enabled,
        host,
        access_code,
    )

    controller = DemoController(
        live_enabled=live_enabled,
        access_code=access_code,
        session_factory=lambda: RetailSession(
            max_steps=20,
            max_tools=20,
        ),
        max_requests=int(
            os.getenv("DEMO_MAX_REQUESTS", "25")
        ),
    )

    examples = example_requests()
    m = benchmark_metrics()

    mode = (
        "Live sandbox enabled"
        if live_enabled else
        "Preview mode: paid inference disabled"
    )

    with gr.Blocks(
        title="Enterprise Agentic Workflow Automation",
        analytics_enabled=False,
    ) as application:

        session_id = gr.State(
            value=lambda: uuid4().hex,
            time_to_live=1800,
            delete_callback=controller.release,
        )

        gr.HTML(
            """
            <div class="hero">
              <h1>Enterprise Agentic Workflow Automation</h1>
              <p>
                Stateful workflow execution, business-policy
                validation and autonomous recovery.
              </p>
              <p style="margin-top:12px">
                LangGraph &nbsp; | &nbsp;
                GPT-OSS 120B &nbsp; | &nbsp;
                Verified Retail Sandbox
              </p>
            </div>
            """
        )

        gr.HTML(metric_cards())

        gr.Markdown(
            f"**{mode}**"
            " - Simulated customer records only. "
            "No real payments or external orders are processed."
        )

        access_input = gr.Textbox(
            label="Live demo access code",
            type="password",
            placeholder="Enter the code provided by the owner",
            visible=bool(access_code and live_enabled),
        )

        with gr.Tabs():

            with gr.Tab("Workflow assistant"):

                with gr.Row():

                    with gr.Column(scale=3):

                        chatbot = gr.Chatbot(
                            label="Retail workflow assistant",
                            height=360,
                            sanitize_html=True,
                            allow_tags=False,
                        )

                        message = gr.Textbox(
                            label="Customer request",
                            placeholder=(
                                "Ask about an order, cancellation, "
                                "exchange or return..."
                            ),
                            lines=2,
                        )

                        with gr.Row():
                            send = gr.Button(
                                "Send request",
                                variant="primary",
                                interactive=live_enabled,
                            )

                            reset = gr.Button(
                                "Reset sandbox"
                            )

                        gr.Markdown("**Try a sample workflow**")

                        with gr.Row():
                            for label, prompt in examples:
                                button = gr.Button(
                                    label,
                                    size="sm",
                                )

                                button.click(
                                    lambda p=prompt: p,
                                    outputs=message,
                                    api_visibility="private",
                                )

                    with gr.Column(scale=2):

                        gr.Markdown("### Execution monitor")

                        stats = gr.Markdown(
                            "No execution yet."
                        )

                        trace = gr.Dataframe(
                            headers=[
                                "Component",
                                "Action",
                                "Outcome",
                            ],
                            datatype=["str", "str", "str"],
                            value=[],
                            interactive=False,
                            label="Latest request trace",
                        )

                        status = gr.Markdown(
                            "Waiting for a request."
                        )

                        gr.Markdown(
                            "Execution metadata is generated from "
                            "real agent and tool events. Internal "
                            "reasoning and raw tool payloads "
                            "are not displayed."
                        )

            with gr.Tab("Benchmark results"):

                gr.Markdown(
                    f"""
### Held-out evaluation

| Metric | Baseline | Recovered agent |
|---|---:|---:|
| Paired task success | {m["baseline"]:.2%} | {m["final"]:.2%} |
| Full-set operational success | {m["baseline_full"]:.2%} | {m["final_full"]:.2%} |
| Evaluation coverage | 100% | {m["coverage"]:.2%} |

The paired comparison includes {m["paired"]} tasks evaluated
by both architectures. One provider-blocked task is excluded
from the paired comparison and retained in the full-set score.

Results are from the frozen held-out evaluation, not from
interactive demo conversations.

[Source code and reproducible evaluation](https://github.com/ashwinichaudhary97/enterprise-agentic-workflow)
"""
                )

            with gr.Tab("System architecture"):

                gr.Markdown(
                    """
### Agent execution pipeline

**User request**

- Stateful LangGraph orchestration

- Event-driven planning and prerequisite retrieval

- Tool argument and business-policy validation

- Benchmark environment tool execution

- Observation and outcome verification

- Bounded recovery where required

**Final response**

### Implemented capabilities

- Persistent SQLite agent checkpoints
- Session-isolated simulated retail databases
- Native tool calling across 16 retail tools
- Dynamic planning and event-driven replanning
- Deterministic numerical and policy checks
- Autonomous prerequisite retrieval
- Bounded error recovery
- Duplicate mutation protection
"""
                )

        inputs = [
            message, chatbot, session_id, access_input
        ]

        outputs = [
            message, chatbot, trace,
            stats, status, session_id,
        ]

        for event in (send.click, message.submit):
            event(
                controller.submit,
                inputs=inputs,
                outputs=outputs,
                concurrency_id="retail_execution",
                concurrency_limit=1,
                api_visibility="private",
            )

        reset.click(
            controller.reset,
            inputs=session_id,
            outputs=outputs,
            concurrency_id="retail_execution",
            concurrency_limit=1,
            api_visibility="private",
        )

    return application.queue(
        max_size=8,
        default_concurrency_limit=1,
    )


if __name__ == "__main__":
    from loguru import logger

    logger.disable("tau2")

    host = os.getenv("DEMO_HOST", "127.0.0.1")

    build_app().launch(
        server_name=host,
        server_port=int(os.getenv("DEMO_PORT", "7860")),
        share=False,
        inbrowser=host == "127.0.0.1",
        theme=gr.themes.Soft(
            primary_hue="teal",
            neutral_hue="slate",
        ),
        css=CSS,
        footer_links=["gradio"],
    )
