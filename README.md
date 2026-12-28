<h1 align="center">
  &#9881; Enterprise Agentic Workflow Automation
</h1>

<p align="center">
  <a href="https://enterprise-agentic-workflow.streamlit.app/">
    <img src="https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live application">
  </a>
</p>


<p align="center">
  <strong>Stateful, self-correcting AI agents for autonomous business operations</strong>
</p>

<p align="center">
  <a href="https://github.com/ashwinichaudhary97/enterprise-agentic-workflow/actions/workflows/ci.yml"><img src="https://github.com/ashwinichaudhary97/enterprise-agentic-workflow/actions/workflows/ci.yml/badge.svg?branch=main" alt="Continuous Integration"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/LangChain-Orchestration-1C3C3C?style=flat-square" alt="LangChain">
  <img src="https://img.shields.io/badge/LangGraph-Stateful_Agents-2E8555?style=flat-square" alt="LangGraph">
  <img src="https://img.shields.io/badge/GPT--OSS-120B-334155?style=flat-square" alt="GPT-OSS">
  <img src="https://img.shields.io/badge/SQLite-Persistence-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Pytest-132_Tests_Passed-16A34A?style=flat-square&logo=pytest&logoColor=white" alt="Previously verified tests">
</p>

<p align="center">
  <strong>30% relative improvement</strong>
  &nbsp;&bull;&nbsp;
  <strong>16 integrated tools</strong>
  &nbsp;&bull;&nbsp;
  <strong>40 held-out benchmark tasks</strong>
</p>

---

## &#127919; Overview

A stateful agentic AI system that autonomously interprets customer
requests, plans business workflows, executes tools, validates outcomes
and recovers from failures in a simulated retail environment.

The system combines LLM reasoning with deterministic business-policy
checks, execution verification and persistent workflow state.

## &#127760; Live Application

**[Launch the live application](https://enterprise-agentic-workflow.streamlit.app/)**

The hosted Streamlit application exposes the evaluated
agent through an interactive retail sandbox, execution
monitor, benchmark dashboard and architecture overview.

Public visitors can explore benchmark results.
Live inference is protected by an access code.

### Hosted verification

| Metric | Observed value |
|:---|---:|
| Last request latency | 4.37 s |
| Recorded agent turns | 7 |
| Recorded tool calls | 6 |
| Recorded tool errors | 0 |

These observations are from a hosted order-lookup smoke
test, not an aggregate benchmark latency measurement.

All business operations use simulated customer records.

## &#128202; Benchmark Results

Evaluated on the retail domain of **tau2-Bench-Verified**.

| Metric | Baseline | Final Agent |
|:---|---:|---:|
| Common evaluated task success | 51.28% | **66.67%** |
| Held-out operational success | 50.00% | **65.00%** |
| Development task success | 50.00% | **65.00%** |
| Expected mutation action matches | 63.64% | **78.18%** |
| Multiple-mutation workflow success | 66.67% | **83.33%** |
| Average held-out task duration | 25.4 s | 28.5 s |

> The common-task comparison covers 39 jointly evaluated scenarios.
> One provider-blocked task was excluded from both architectures in
> that comparison only. Full-set operational success uses all 40
> planned tasks, with 97.5% coverage for the final agent.

See the [evaluation methodology and results](docs/evaluation.md)
for denominators, paired outcomes and limitations.

## &#129302; Agent Architecture

```mermaid
flowchart TD
    A[User request or observation] --> B[Stateful LangGraph agent]
    B --> C[Planning and prerequisite discovery]
    C --> D[Argument and policy validation]
    D --> E{Valid action?}
    E -->|No| F[Bounded self-correction]
    F --> B
    E -->|Yes| G[Tool execution in benchmark environment]
    G --> H[Observation and outcome verification]
    H --> B
    B --> I[Final response]
    B -.-> J[(SQLite checkpoints)]
```

*Conceptual execution flow. The benchmark environment executes
the actual business operations.*

## &#10024; Core Capabilities

| Capability | Implementation |
|:---|:---|
| Autonomous execution | Native tool calling across 16 business tools |
| Dynamic planning | Structured objectives and dependency-aware plans |
| Replanning | Event-driven adaptation after observations and failures |
| Self-correction | Failure classification, bounded recovery and retry protection |
| Verification | Numerical, tool-schema and business-policy validation |
| State management | SQLite checkpoints, session isolation and conversation restoration |
| Execution safeguards | Observation correlation, duplicate mutation protection and selected postcondition checks |

## &#128193; Repository Structure

```text
enterprise-agentic-workflow/
|-- agents/          # Agent orchestration and execution safeguards
|-- demo/            # Isolated application sessions
|-- streamlit_demo/  # Hosted portfolio interface
|-- deploy/          # Deployment configurations
|-- app.py           # Gradio application
|-- benchmark/       # Frozen evaluation split manifest
|-- docs/            # Evaluation methodology
|-- results/         # Published benchmark summaries
|-- tests/           # Unit and integration tests
|-- evaluate.py
|-- evaluate_recovered.py
|-- evaluate_heldout_baseline.py
|-- evaluate_heldout_recovered.py
|-- pyproject.toml
|-- uv.lock
`-- README.md
```

## &#128640; Getting Started

### Installation

Prerequisites: Python 3.11, Git, uv and a Qubrid API account.

~~~powershell
git clone https://github.com/ashwinichaudhary97/enterprise-agentic-workflow.git
Set-Location enterprise-agentic-workflow
uv sync --locked --python 3.11

New-Item -ItemType Directory -Path runtime -Force | Out-Null
git clone https://github.com/amazon-agi/tau2-bench-verified.git runtime/benchmark
git -C runtime/benchmark checkout --detach 864350a8971a8f8ee9e7b8472e2edc380a806b0c

$env:TAU2_DATA_DIR = Join-Path (Get-Location) "runtime/benchmark/data"

if (-not (Test-Path ".env")) {
    Copy-Item .env.example .env
}
~~~

Configure your API credentials in the local `.env` file.
Never commit API keys.

### Configuration validation

~~~powershell
uv run --locked python evaluate_recovered.py --split development --limit 1
~~~

### Development evaluation

~~~powershell
uv run --locked python evaluate_recovered.py --split development --limit 20 --execute
~~~

### Held-out evaluation

~~~powershell
uv run --locked python evaluate_heldout_baseline.py --limit 40 --execute
uv run --locked python evaluate_heldout_recovered.py --limit 40 --execute
~~~

The `--execute` flag enables paid inference. Existing task
results are preserved by the evaluation runners.

### Testing

The selected architecture previously passed 132 offline unit
and integration tests.

~~~powershell
uv run --locked python -m pytest tests -q
~~~

## &#128214; Evaluation Evidence

- [Baseline results](results/e00/summary.json)
- [Selected architecture results](results/e03_recovered/summary.json)
- [Architecture selection](results/architecture_selection.json)
- [Held-out comparison](results/heldout/summary.json)
- [Evaluation methodology](docs/evaluation.md)

Raw execution traces, local checkpoints and rejected experiment
implementations are excluded from this streamlined repository.

## References

- [tau2-Bench-Verified](https://github.com/amazon-agi/tau2-bench-verified)
- [tau2-Bench research paper](https://arxiv.org/abs/2506.07982)

---

<p align="center">
  Developed by <a href="https://github.com/ashwinichaudhary97">Ashwini Kumar Chaudhary</a>
</p>
