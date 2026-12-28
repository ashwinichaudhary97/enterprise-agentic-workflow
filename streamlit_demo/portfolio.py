"""Streamlit portfolio interface for the evaluated E03 agent."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="Enterprise Agentic Workflow Automation",
    page_icon=":material/account_tree:",
    layout="wide",
)

try:
    secrets = dict(st.secrets)
except FileNotFoundError:
    secrets = {}

for key in (
    "QUBRID_API_KEY",
    "QUBRID_BASE_URL",
    "QUBRID_MODEL",
    "DEMO_ACCESS_CODE",
    "DEMO_LIVE_ENABLED",
    "DEMO_MAX_REQUESTS",
):
    if key in secrets:
        os.environ[key] = str(secrets[key])

os.environ.setdefault(
    "QUBRID_MODEL",
    "openai/gpt-oss-120b",
)

os.environ.setdefault(
    "QUBRID_BASE_URL",
    "https://api.qubrid.com/api/v1",
)

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

REVISION = "864350a8971a8f8ee9e7b8472e2edc380a806b0c"


@st.cache_resource(show_spinner="Preparing verified retail sandbox...")
def benchmark_directory():

    configured = os.getenv("TAU2_DATA_DIR")

    if configured and Path(configured).is_dir():
        return configured

    directory = tempfile.mkdtemp(
        prefix="retail_benchmark_"
    )

    subprocess.run(
        ["git", "init", directory],
        check=True,
        timeout=30,
        capture_output=True,
    )

    subprocess.run(
        [
            "git", "-C", directory, "fetch", "--depth=1",
            "https://github.com/amazon-agi/tau2-bench-verified.git",
            REVISION,
        ],
        check=True,
        timeout=300,
        capture_output=True,
    )

    subprocess.run(
        [
            "git", "-C", directory,
            "checkout", "--detach", "FETCH_HEAD",
        ],
        check=True,
        timeout=60,
        capture_output=True,
    )

    revision = subprocess.check_output(
        ["git", "-C", directory, "rev-parse", "HEAD"],
        text=True,
    ).strip()

    if revision != REVISION:
        raise RuntimeError("Benchmark revision mismatch.")

    return str(Path(directory) / "data")


os.environ["TAU2_DATA_DIR"] = benchmark_directory()

from loguru import logger

logger.disable("tau2")

from app import (
    DemoController,
    benchmark_metrics,
    example_requests,
)

from demo.session import RetailSession


@st.cache_resource
def controller_resource():

    access_code = os.getenv("DEMO_ACCESS_CODE", "")

    enabled = (
        os.getenv("DEMO_LIVE_ENABLED", "0") == "1"
        and len(access_code) >= 16
        and bool(os.getenv("QUBRID_API_KEY"))
    )

    return DemoController(
        live_enabled=enabled,
        access_code=access_code,
        max_sessions=2,
        max_requests=int(
            os.getenv("DEMO_MAX_REQUESTS", "12")
        ),
        session_factory=lambda: RetailSession(
            max_steps=20,
            max_tools=20,
        ),
    )


@st.cache_resource(
    scope="session",
    on_release=lambda lease: lease[0].release(lease[1]),
)
def session_lease():
    return controller_resource(), uuid4().hex


@st.cache_data
def sample_workflows():
    return example_requests()


controller, session_id = session_lease()
metrics = benchmark_metrics()

state = st.session_state

state.setdefault("history", [])
state.setdefault("trace", [])
state.setdefault("stats", "No execution yet.")
state.setdefault("status", "Waiting for a request.")

st.title("Enterprise Agentic Workflow Automation")

st.caption(
    "LangGraph | GPT-OSS 120B | "
    "Policy-aware execution | Verified retail sandbox"
)

columns = st.columns(4)

columns[0].metric(
    "Baseline success",
    f'{metrics["baseline"]:.2%}',
)

columns[1].metric(
    "Final agent success",
    f'{metrics["final"]:.2%}',
)

columns[2].metric(
    "Relative improvement",
    f'+{metrics["relative"]:.0%}',
)

columns[3].metric(
    "Paired held-out tasks",
    metrics["paired"],
)

with st.sidebar:

    st.header("Demo controls")

    access_code = st.text_input(
        "Live demo access code",
        type="password",
    )

    if controller.live_enabled:
        st.success("Protected live inference available")
    else:
        st.info("Preview mode: inference disabled")

    st.caption(
        "Use only supplied simulated customer records."
    )

    if st.button(
        "Reset sandbox",
        use_container_width=True,
    ):

        controller.release(session_id)

        state.history = []
        state.trace = []
        state.stats = "No execution yet."
        state.status = "Sandbox reset."

        st.rerun()

    st.divider()

    st.link_button(
        "GitHub repository",
        "https://github.com/ashwinichaudhary97/"
        "enterprise-agentic-workflow",
    )

assistant_tab, benchmark_tab, architecture_tab = st.tabs([
    "Workflow assistant",
    "Benchmark results",
    "System architecture",
])

with assistant_tab:

    left, right = st.columns([3, 2])

    with left:

        st.subheader("Retail workflow assistant")

        samples = dict(sample_workflows())

        selected = st.selectbox(
            "Example workflow",
            list(samples),
        )

        if st.button("Load example"):
            state["draft"] = samples[selected]

        with st.container(height=360):

            if not state.history:
                st.info(
                    "Load a sample workflow or enter a request."
                )

            for item in state.history:
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])

        with st.form("customer_request"):

            message = st.text_area(
                "Customer request",
                key="draft",
                placeholder=(
                    "Ask about an order, cancellation or return..."
                ),
            )

            submitted = st.form_submit_button(
                "Send request",
                type="primary",
                disabled=not controller.live_enabled,
            )

        if submitted:

            with st.spinner("Executing workflow..."):

                result = controller.submit(
                    message,
                    state.history,
                    session_id,
                    access_code,
                )

            (
                _,
                state.history,
                state.trace,
                state.stats,
                state.status,
                _,
            ) = result

            st.rerun()

    with right:

        st.subheader("Execution monitor")

        st.markdown(state.stats)
        st.info(state.status)

        if state.trace:

            st.dataframe(
                [
                    {
                        "Component": row[0],
                        "Action": row[1],
                        "Outcome": row[2],
                    }
                    for row in state.trace
                ],
                hide_index=True,
                use_container_width=True,
            )

        else:
            st.caption(
                "Actual tool and verification events "
                "appear here after execution."
            )

with benchmark_tab:

    st.subheader("Frozen held-out evaluation")

    st.table([
        {
            "Metric": "Paired task success",
            "Baseline": f'{metrics["baseline"]:.2%}',
            "Final agent": f'{metrics["final"]:.2%}',
        },
        {
            "Metric": "Full-set operational success",
            "Baseline": f'{metrics["baseline_full"]:.2%}',
            "Final agent": f'{metrics["final_full"]:.2%}',
        },
        {
            "Metric": "Evaluation coverage",
            "Baseline": "100%",
            "Final agent": f'{metrics["coverage"]:.2%}',
        },
    ])

    st.caption(
        "One provider-blocked task is excluded from the paired "
        "comparison and retained in the full-set operational score."
    )

with architecture_tab:

    st.subheader("Agent execution pipeline")

    st.markdown(
        """
1. User request and conversation state
2. Stateful LangGraph orchestration
3. Event-driven planning and prerequisite retrieval
4. Tool argument and business-policy validation
5. Benchmark environment tool execution
6. Observation and outcome verification
7. Bounded recovery when required
8. Final response
"""
    )

    st.info(
        "The Streamlit interface uses the existing E03 agent, "
        "not a redesigned or separately benchmarked agent."
    )
