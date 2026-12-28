---
title: Enterprise Agentic Workflow Automation
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.34.0"
python_version: "3.12.12"
app_file: space_app.py
startup_duration_timeout: 30m
pinned: false
---
# Enterprise Agentic Workflow Automation

Interactive demonstration of the benchmark-evaluated E03 recovered agent.

## Benchmark results

| Metric | Result |
|---|---:|
| Paired baseline success | 51.28% |
| Paired final agent success | 66.67% |
| Relative improvement | +30% |
| Paired held-out tasks | 39 |
| Full-set operational success | 65.00% |

One provider-blocked task is excluded from the paired comparison
and retained in the full-set operational score.

All transactions operate inside a simulated retail environment.
Live inference requires an authorized access code.

[Source code and evaluation methodology](https://github.com/ashwinichaudhary97/enterprise-agentic-workflow)
