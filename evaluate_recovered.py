import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from agents.recovered_agent import RecoveredAgent
from tau2.registry import registry
from tau2.run import run_task


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["feasibility", "development"],
        default="feasibility",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    manifest = json.loads(
        Path("benchmark/splits.json").read_text(
            encoding="utf-8-sig"
        )
    )

    splits = manifest.get("splits", manifest)
    task_ids = splits[args.split]

    if not 1 <= args.limit <= len(task_ids):
        parser.error("Invalid task limit")

    selected_ids = task_ids[:args.limit]

    registry.register_agent(
        RecoveredAgent,
        name="langgraph_recovered",
    )

    loader = registry.get_tasks_loader("retail")

    tasks = {
        task.id: task
        for task in loader("train")
    }

    assert all(
        task_id in tasks
        for task_id in selected_ids
    )

    model = os.environ["QUBRID_MODEL"]
    base_url = os.environ["QUBRID_BASE_URL"]

    simulator_model = f"openai/{model}"

    print("\n========== E03_RECOVERED CONFIGURATION ==========")
    print("Experiment: E03_RECOVERED")
    print("Domain: retail")
    print("Split:", args.split)
    print("Task IDs:", selected_ids)
    print("Agent model:", model)
    print("Simulator model:", simulator_model)
    print("Provider:", base_url)
    print("Maximum steps: 50")
    print("Maximum consecutive errors: 4")
    print("Agent output limit: 2048")
    print("Simulator output limit: 1024")
    print("Concurrency: 1")
    print("Retries: 0")
    print("Seed: 42")
    print("Execution enabled:", args.execute)

    if not args.execute:
        print("\nDry run: PASSED")
        print("Paid inference requests: 0")
        return

    output_dir = Path("results/e03_recovered") / args.split
    output_dir.mkdir(parents=True, exist_ok=True)

    for task_id in selected_ids:
        output_path = output_dir / f"{task_id}.json"

        if output_path.exists():
            print("Existing result preserved:", task_id)
            continue

        print(f"\n========== TASK {task_id} ==========")

        if (output_dir / "blocked" / f"{task_id}.json").exists():
            print("Recorded provider rejection preserved:", task_id)
            continue
        try:
            simulation = run_task(
                domain="retail",
                task=tasks[task_id],
                agent="langgraph_recovered",
                user="user_simulator",
                llm_agent=model,
                llm_args_agent={},
                llm_user=simulator_model,
                llm_args_user={
                    "api_base": base_url,
                    "api_key": os.environ["QUBRID_API_KEY"],
                    "temperature": 0,
                    "max_tokens": 1024,
                    "num_retries": 0,
                    "timeout": 90,
                },
                max_steps=50,
                max_errors=4,
                seed=42,
                enforce_communication_protocol=True,
            )
        except Exception as exc:
            if "content safety check" not in str(exc).lower():
                raise
            blocked_dir = output_dir / "blocked"
            blocked_dir.mkdir(parents=True, exist_ok=True)
            blocked_path = blocked_dir / f"{task_id}.json"
            blocked_path.write_text(json.dumps({
                "task_id": task_id,
                "status": "provider_blocked",
                "official_reward": None,
                "error_type": type(exc).__name__,
            }, indent=2), encoding="utf-8")
            print("Provider-blocked task:", task_id)
            continue

        output_path.write_text(
            simulation.model_dump_json(indent=2),
            encoding="utf-8",
        )

        print("Task:", task_id)
        print("Reward:", simulation.reward_info.reward)
        print("Termination:", simulation.termination_reason)
        print("Duration:", simulation.duration)
        print("Saved:", output_path)
        print("Monetary cost: unverified")


if __name__ == "__main__":
    main()
