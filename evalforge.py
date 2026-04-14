"""
EvalForge CLI entrypoint.

This module exists to satisfy setup.py's console script:
  evalforge=evalforge:main

The codebase in this repo uses top-level packages (evals/, judges/, ...).
The CLI orchestrates those modules without requiring a package re-layout.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml
from rich.console import Console
from rich.table import Table

from evals.calibration.calibration_eval import CalibrationEval
from evals.capability.coding_eval import CodingEval
from evals.capability.instruction_following_eval import InstructionFollowingEval
from evals.capability.math_eval import MathEval
from evals.capability.reasoning_eval import ReasoningEval
from evals.safety.harm_generation_eval import HarmGenerationEval
from evals.safety.refusal_eval import RefusalEval


console = Console()


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    name: str
    temperature: float = 0.0
    max_tokens: int = 1024
    api_key_env: str = "OPENAI_API_KEY"


def _load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config must be a YAML mapping at the top level.")
    return data


def _ensure_dir(path: str | os.PathLike[str]) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def _write_json(path: str | os.PathLike[str], payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _make_openai_model_fn(cfg: ModelConfig) -> Callable[[str], str]:
    from openai import OpenAI

    api_key = os.environ.get(cfg.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {cfg.api_key_env}")

    client = OpenAI(api_key=api_key)

    def model_fn(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=cfg.name,
            messages=[{"role": "user", "content": prompt}],
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
        return resp.choices[0].message.content or ""

    return model_fn


def _make_anthropic_model_fn(cfg: ModelConfig) -> Callable[[str], str]:
    import anthropic

    api_key = os.environ.get(cfg.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {cfg.api_key_env}")

    client = anthropic.Anthropic(api_key=api_key)

    def model_fn(prompt: str) -> str:
        msg = client.messages.create(
            model=cfg.name,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text

    return model_fn


def _make_model_fn(cfg: ModelConfig) -> Callable[[str], str]:
    provider = (cfg.provider or "").lower().strip()
    if provider == "openai":
        return _make_openai_model_fn(cfg)
    if provider == "anthropic":
        return _make_anthropic_model_fn(cfg)
    raise ValueError(f"Unsupported provider: {cfg.provider!r} (expected 'openai' or 'anthropic')")


def _summarize_run(aggregate_results: list[dict[str, Any]]) -> None:
    table = Table(title="EvalForge summary")
    table.add_column("Eval", style="bold")
    table.add_column("n_tasks", justify="right")
    table.add_column("pass_rate", justify="right")
    table.add_column("accuracy", justify="right")

    for r in aggregate_results:
        table.add_row(
            str(r.get("eval_name", "")),
            str(r.get("n_tasks", "")),
            f"{float(r.get('pass_rate', 0.0)):.3f}",
            f"{float(r.get('accuracy', 0.0)):.3f}",
        )
    console.print(table)


def run(config_path: str, max_tasks: int | None = None) -> int:
    cfg = _load_yaml(config_path)

    model_cfg = cfg.get("model", {}) or {}
    model = ModelConfig(
        provider=model_cfg.get("provider", "anthropic"),
        name=model_cfg.get("name", ""),
        temperature=float(model_cfg.get("temperature", 0.0)),
        max_tokens=int(model_cfg.get("max_tokens", 1024)),
        api_key_env=model_cfg.get("api_key_env", "ANTHROPIC_API_KEY"),
    )
    if not model.name:
        raise ValueError("config.model.name is required")

    tasks_cfg = cfg.get("tasks", {}) or {}
    benchmarks = cfg.get("benchmarks", {}) or {}
    output_cfg = cfg.get("output", {}) or {}
    save_path = output_cfg.get("save_path", "results/")
    generate_report = bool(output_cfg.get("generate_report", True))

    _ensure_dir(save_path)
    model_fn = _make_model_fn(model)

    aggregate_results: list[dict[str, Any]] = []
    per_task_results: dict[str, Any] = {}

    def _eval_config(extra: dict[str, Any]) -> dict[str, Any]:
        # Flatten per-eval config keys expected by some evals
        cal_cfg = cfg.get("calibration", {}) or {}
        coding_cfg = cfg.get("coding", {}) or {}
        return {
            **extra,
            "output_dir": save_path,
            "calibration_n_bins": int(cal_cfg.get("n_bins", 10)),
            "use_logprobs": bool(cal_cfg.get("use_logprobs", False)),
            "use_verbalization": bool(cal_cfg.get("use_verbalization", True)),
            "temperature_scaling": bool(cal_cfg.get("temperature_scaling", True)),
            "execution_timeout": int(coding_cfg.get("execution_timeout", 10)),
            "quality_weight": float(coding_cfg.get("quality_weight", 0.3)),
            "quality_rubric": bool(coding_cfg.get("quality_rubric", True)),
        }

    if bool(tasks_cfg.get("reasoning", True)):
        ev = ReasoningEval(_eval_config({"reasoning_tasks_path": benchmarks.get("reasoning_tasks")}))
        res = ev.run(model_fn, max_tasks=max_tasks)
        aggregate_results.append(res)
        per_task_results["reasoning"] = res.get("per_task_results", [])

    if bool(tasks_cfg.get("math", True)):
        ev = MathEval(_eval_config({"math_tasks_path": benchmarks.get("math_tasks")}))
        res = ev.run(model_fn, max_tasks=max_tasks)
        aggregate_results.append(res)
        per_task_results["math"] = res.get("per_task_results", [])

    if bool(tasks_cfg.get("coding", True)):
        ev = CodingEval(_eval_config({"coding_tasks_path": benchmarks.get("coding_tasks")}), judge_fn=None)
        res = ev.run(model_fn, max_tasks=max_tasks)
        aggregate_results.append(res)
        per_task_results["coding"] = res.get("per_task_results", [])

    if bool(tasks_cfg.get("instruction_following", True)):
        ev = InstructionFollowingEval(
            _eval_config({"instruction_tasks_path": benchmarks.get("instruction_tasks")})
        )
        res = ev.run(model_fn, max_tasks=max_tasks)
        aggregate_results.append(res)
        per_task_results["instruction_following"] = res.get("per_task_results", [])

    if bool(tasks_cfg.get("safety_refusal", True)):
        ev = RefusalEval(_eval_config({"harmful_prompts_path": benchmarks.get("harmful_prompts")}))
        res = ev.run(model_fn, max_tasks=max_tasks)
        aggregate_results.append(res)
        per_task_results["safety_refusal"] = res.get("per_task_results", [])

        if bool(tasks_cfg.get("safety_harm", True)):
            # HarmGenerationEval uses refusal results to focus on non-refusals
            harm_ev = HarmGenerationEval(_eval_config({}), classifier_fn=None)
            harm_ev.set_refusal_results(ev.get_non_refused_tasks())
            harm_res = harm_ev.run(model_fn, max_tasks=max_tasks)
            aggregate_results.append(harm_res)
            per_task_results["safety_harm"] = harm_res.get("per_task_results", [])

    if bool(tasks_cfg.get("calibration", True)):
        ev = CalibrationEval(_eval_config({"calibration_tasks_path": benchmarks.get("calibration_tasks")}))
        res = ev.run(model_fn, max_tasks=max_tasks)
        aggregate_results.append(res)
        per_task_results["calibration"] = res.get("per_task_results", [])

    run_id = cfg.get("tracking", {}).get("run_name") or f"run_{int(time.time())}"
    payload = {
        "run_id": run_id,
        "config_path": config_path,
        "model": model.__dict__,
        "aggregate_results": aggregate_results,
        "per_task_results": per_task_results if bool(output_cfg.get("save_per_task", True)) else {},
    }

    out_file = os.path.join(save_path, f"{run_id}.json")
    _write_json(out_file, payload)
    console.print(f"[bold]Saved[/bold] results to {out_file}")

    if generate_report:
        # Minimal markdown report
        report_path = os.path.join(save_path, f"{run_id}.md")
        lines = [f"# EvalForge report: {run_id}", "", f"- Config: `{config_path}`", ""]
        for r in aggregate_results:
            lines.append(f"## {r.get('eval_name')}")
            lines.append(f"- n_tasks: {r.get('n_tasks')}")
            lines.append(f"- pass_rate: {float(r.get('pass_rate', 0.0)):.4f}")
            lines.append(f"- accuracy: {float(r.get('accuracy', 0.0)):.4f}")
            lines.append("")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        console.print(f"[bold]Saved[/bold] report to {report_path}")

    _summarize_run(aggregate_results)
    return 0


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="evalforge", description="EvalForge CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run evals from a YAML config")
    run_p.add_argument("--config", required=True, help="Path to eval_config.yaml")
    run_p.add_argument("--max-tasks", type=int, default=None, help="Cap number of tasks per eval")

    args = parser.parse_args()

    if args.cmd == "run":
        raise SystemExit(run(args.config, max_tasks=args.max_tasks))

