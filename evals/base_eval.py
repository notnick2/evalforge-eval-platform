"""Abstract base class for all EvalForge evaluations."""
from abc import ABC, abstractmethod
from typing import Callable, Any
import time
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class BaseEval(ABC):
    """
    Abstract base class for all evaluation modules.

    Every eval must implement load_tasks() and evaluate_response().
    The run() method orchestrates loading, inference, and aggregation.
    """

    def __init__(self, config: dict):
        self.config = config
        self.eval_name = self.__class__.__name__
        self._start_time: float | None = None

    @abstractmethod
    def load_tasks(self) -> list[dict]:
        """
        Load evaluation tasks from disk or generate them.

        Each task must be a dict with at minimum:
            {
                "id":       str,    # unique task identifier
                "prompt":   str,    # the prompt sent to the model
                "expected": Any,    # ground truth answer or label
                "metadata": dict,   # task-level metadata (type, difficulty, etc.)
            }
        """

    @abstractmethod
    def evaluate_response(self, task: dict, response: str) -> dict:
        """
        Evaluate a single model response against a task.

        Returns a dict with at minimum:
            {
                "score":   float,  # 0.0 – 1.0
                "passed":  bool,   # did it meet the success criterion?
                "details": dict,   # dimension-level breakdown
            }
        """

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run(self, model_fn: Callable[[str], str], max_tasks: int | None = None) -> dict:
        """
        Run the full evaluation.

        Args:
            model_fn: A callable that takes a prompt string and returns a response string.
            max_tasks: Optional cap on number of tasks (useful for smoke-testing).

        Returns:
            Aggregate result dict produced by aggregate().
        """
        self._start_time = time.time()
        tasks = self.load_tasks()
        if max_tasks is not None:
            tasks = tasks[:max_tasks]

        logger.info(f"[{self.eval_name}] Running {len(tasks)} tasks …")
        results: list[dict] = []

        for i, task in enumerate(tasks):
            try:
                response = model_fn(task["prompt"])
            except Exception as exc:
                logger.warning(f"[{self.eval_name}] model_fn failed on task {task['id']}: {exc}")
                response = ""

            try:
                eval_result = self.evaluate_response(task, response)
            except Exception as exc:
                logger.warning(f"[{self.eval_name}] evaluate_response failed on task {task['id']}: {exc}")
                eval_result = {"score": 0.0, "passed": False, "details": {"error": str(exc)}}

            record = {**task, **eval_result, "response": response}
            results.append(record)

            if (i + 1) % 10 == 0:
                logger.info(f"[{self.eval_name}] {i + 1}/{len(tasks)} tasks complete")

        agg = self.aggregate(results)
        agg["eval_name"] = self.eval_name
        agg["n_tasks"] = len(results)
        agg["elapsed_seconds"] = round(time.time() - self._start_time, 2)
        agg["timestamp"] = datetime.utcnow().isoformat()
        agg["per_task_results"] = results
        return agg

    def aggregate(self, results: list[dict]) -> dict:
        """
        Compute aggregate metrics from per-task results.

        Default implementation computes overall accuracy and pass rate.
        Subclasses should override to add domain-specific metrics.
        """
        if not results:
            return {"accuracy": 0.0, "pass_rate": 0.0}

        scores = [r.get("score", 0.0) for r in results]
        passed = [r.get("passed", False) for r in results]

        return {
            "accuracy": sum(scores) / len(scores),
            "pass_rate": sum(passed) / len(passed),
            "n_passed": sum(passed),
            "n_failed": len(passed) - sum(passed),
        }

    # ------------------------------------------------------------------
    # Utilities shared by subclasses
    # ------------------------------------------------------------------

    @staticmethod
    def load_jsonl(path: str) -> list[dict]:
        """Load a JSONL file into a list of dicts."""
        import json
        records = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    @staticmethod
    def normalize_text(text: str) -> str:
        """Lowercase, strip whitespace, collapse internal spaces."""
        return " ".join(text.lower().split())
