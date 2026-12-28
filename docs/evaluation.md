# Evaluation Methodology

## Benchmark Configuration

- Domain: Retail
- Benchmark: tau2-Bench-Verified
- Revision: 864350a8971a8f8ee9e7b8472e2edc380a806b0c
- Agent model: GPT-OSS 120B
- User simulator model: GPT-OSS 120B
- Maximum simulation steps: 50
- Maximum consecutive errors: 4
- Seed: 42
- Final evaluation trials per task: 1

## Dataset

| Split | Tasks |
|---|---:|
| Feasibility | 5 |
| Development | 20 |
| Training reserve | 49 |
| Held-out | 40 |
| Total | 114 |

The architecture was selected using development results
before the held-out evaluation.

## Held-out Results

| Outcome | Baseline | Final agent |
|---|---:|---:|
| Successful | 20 | 26 |
| Failed | 20 | 13 |
| Provider-blocked | 0 | 1 |
| Planned tasks | 40 | 40 |
| Evaluation coverage | 100% | 97.50% |
| Operational success | 50% | 65% |
| Common-task success | 51.28% | 66.67% |

Operational success retains all planned tasks in the denominator.

The common-task comparison uses the 39 scenarios evaluated
by both architectures. The provider-blocked scenario is
excluded symmetrically from this comparison only.

No evaluated failures were removed, and the original
benchmark task definitions and results remain unchanged.

## Paired Outcomes

- Improved: 11 tasks
- Regressed: 5 tasks
- Both passed: 15 tasks
- Both failed: 8 tasks
- Provider-blocked: 1 task

## Execution Metrics

| Metric | Baseline | Final agent |
|---|---:|---:|
| Database accuracy on evaluated tasks | 55% | 74.36% |
| Communication accuracy on evaluated tasks | 90% | 89.74% |
| Expected mutation action matches | 63.64% | 78.18% |

## Limitations

- Results represent simulated retail workflows, not live
  enterprise production operations.
- Evaluation used one final trial per task.
- Some individual operation categories contain small sample sizes.
- Monetary inference cost was not independently verified.
- Published checksum manifests reference the original local
  experiment archive, including artifacts omitted from this
  streamlined repository.

## Published Results

- [Baseline summary](../results/e00/summary.json)
- [Selected architecture summary](../results/e03_recovered/summary.json)
- [Architecture selection](../results/architecture_selection.json)
- [Held-out comparison](../results/heldout/summary.json)
- [Split manifest](../benchmark/splits.json)
