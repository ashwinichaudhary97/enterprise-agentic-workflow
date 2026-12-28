"""Native Hugging Face Gradio Space entry point."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import sys
import tempfile

REVISION = "864350a8971a8f8ee9e7b8472e2edc380a806b0c"
UPSTREAM = "https://github.com/amazon-agi/tau2-bench-verified.git"


def enter_locked_runtime():
    """Keep the application independent of SDK dependency extras."""

    if os.environ.get("DEMO_LOCKED_RUNTIME") == "1":
        return

    project = Path(__file__).resolve().parent

    if not (project / "uv.lock").is_file():
        project = project.parent

    if not (project / "uv.lock").is_file():
        raise RuntimeError("Application lockfile missing.")

    runtime = (
        Path(tempfile.gettempdir())
        / "enterprise_agentic_locked_runtime"
    )

    environment = os.environ.copy()

    environment.update({
        "UV_PROJECT_ENVIRONMENT": str(runtime),
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_LINK_MODE": "copy",
        "UV_NO_PROGRESS": "1",
    })

    print(
        "Installing isolated locked application dependencies...",
        flush=True,
    )

    subprocess.run(
        [
            sys.executable,
            "-m", "uv",
            "sync",
            "--locked",
            "--no-dev",
            "--no-install-project",
            "--python", sys.executable,
            "--project", str(project),
        ],
        cwd=project,
        env=environment,
        check=True,
        timeout=1200,
    )

    executable = (
        runtime / "Scripts" / "python.exe"
        if os.name == "nt"
        else runtime / "bin" / "python"
    )

    if not executable.is_file():
        raise RuntimeError(
            "Isolated Python executable missing."
        )

    environment["DEMO_LOCKED_RUNTIME"] = "1"

    print(
        "Locked application environment: READY",
        flush=True,
    )

    os.execve(
        str(executable),
        [
            str(executable),
            str(Path(__file__).resolve()),
        ],
        environment,
    )


def launch_space(benchmark_directory):

    os.environ["TAU2_DATA_DIR"] = str(
        benchmark_directory / "data"
    )

    os.environ["DEMO_HOST"] = "0.0.0.0"

    defaults = {
        "DEMO_PORT": "7860",
        "DEMO_LIVE_ENABLED": "0",
        "DEMO_MAX_REQUESTS": "12",
        "QUBRID_MODEL": "openai/gpt-oss-120b",
        "QUBRID_BASE_URL": "https://api.qubrid.com/api/v1",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "MPLBACKEND": "Agg",
    }

    for key, value in defaults.items():
        os.environ.setdefault(key, value)

    from loguru import logger
    logger.disable("tau2")

    import gradio as gr
    from app import build_app, CSS

    from fastapi import FastAPI
    import uvicorn

    server = gr.mount_gradio_app(
        FastAPI(
            docs_url=None,
            redoc_url=None,
            openapi_url=None,
        ),
        build_app(),
        path="/",
        theme=gr.themes.Soft(
            primary_hue="teal",
            neutral_hue="slate",
        ),
        css=CSS,
        footer_links=["gradio"],
        ssr_mode=False,
        mcp_server=False,
        show_error=False,
    )

    print(
        "Gradio ASGI application: READY",
        flush=True,
    )

    uvicorn.run(
        server,
        host="0.0.0.0",
        port=7860,
        log_level="warning",
    )


def main():
    enter_locked_runtime()

    with TemporaryDirectory(
        prefix="verified_benchmark_"
    ) as directory:

        benchmark = Path(directory)

        subprocess.run(
            ["git", "init", directory],
            check=True,
            timeout=30,
        )

        subprocess.run(
            ["git", "-C", directory,
             "remote", "add", "origin", UPSTREAM],
            check=True,
            timeout=30,
        )

        subprocess.run(
            ["git", "-C", directory,
             "fetch", "--depth=1", "origin", REVISION],
            check=True,
            timeout=300,
        )

        subprocess.run(
            ["git", "-C", directory,
             "checkout", "--detach", "FETCH_HEAD"],
            check=True,
            timeout=60,
        )

        actual = subprocess.check_output(
            ["git", "-C", directory, "rev-parse", "HEAD"],
            text=True,
        ).strip()

        if actual != REVISION:
            raise RuntimeError(
                "Benchmark revision mismatch."
            )

        if not (benchmark / "data").is_dir():
            raise RuntimeError(
                "Benchmark data directory missing."
            )

        print("Pinned benchmark data: VERIFIED", flush=True)

        launch_space(benchmark)


if __name__ == "__main__":
    main()
