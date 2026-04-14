"""
Code generation evaluation with sandboxed execution and quality rubric.

Correctness: run generated code against test cases in a subprocess.
Quality:      LLM-as-Judge rates readability, efficiency, error handling, style.
"""
import re
import os
import json
import logging
import textwrap
import subprocess
import sys
import tempfile
from typing import Callable
from collections import defaultdict
from evals.base_eval import BaseEval

logger = logging.getLogger(__name__)

CODE_FENCE_PATTERNS = [
    r"```python\s*(.*?)```",
    r"```\s*(.*?)```",
    r"~~~python\s*(.*?)~~~",
]

QUALITY_DIMENSIONS = ["readability", "efficiency", "error_handling", "style"]
QUALITY_WEIGHTS = {"readability": 0.3, "efficiency": 0.25, "error_handling": 0.25, "style": 0.2}


class CodingEval(BaseEval):
    """
    Evaluates code generation tasks.

    Pipeline:
      1. Extract Python code from model response.
      2. Execute in sandboxed subprocess with timeout.
      3. Run provided test cases.
      4. Optionally call LLM judge for quality rubric.

    Metrics:
        - pass_rate: fraction of test cases that pass
        - task_pass_rate: fraction of tasks where ALL test cases pass
        - quality_score: weighted average of rubric dimensions (if enabled)
        - combined_score: pass_rate * (1-w) + quality_score * w
    """

    DEFAULT_TASKS_PATH = os.path.join(
        os.path.dirname(__file__), "../../benchmarks/sample_tasks/coding_tasks.jsonl"
    )

    def __init__(self, config: dict, judge_fn: Callable | None = None):
        """
        Args:
            config: eval config dict.
            judge_fn: Optional async/sync function(prompt, response, rubric) -> dict with quality scores.
                      If None, quality scoring is skipped.
        """
        super().__init__(config)
        self.tasks_path = config.get(
            "coding_tasks_path",
            os.path.normpath(self.DEFAULT_TASKS_PATH),
        )
        self.timeout = int(config.get("execution_timeout", 10))
        self.quality_weight = float(config.get("quality_weight", 0.3))
        self.quality_rubric = bool(config.get("quality_rubric", True)) and judge_fn is not None
        self.judge_fn = judge_fn

    def load_tasks(self) -> list[dict]:
        return self.load_jsonl(self.tasks_path)

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_response(self, task: dict, response: str) -> dict:
        code = self._extract_code(response)
        test_cases = task.get("test_cases", [])
        function_name = task.get("function_name", "")

        # 1. Run test cases
        test_results = self._run_tests(code, function_name, test_cases)
        pass_rate = (
            sum(t["passed"] for t in test_results) / len(test_results)
            if test_results else 0.0
        )
        all_passed = pass_rate == 1.0 and len(test_results) > 0

        # 2. Quality rubric (optional)
        quality_scores: dict[str, float] = {}
        quality_score = 0.0
        if self.quality_rubric and code and self.judge_fn:
            quality_scores = self._run_quality_rubric(task, code)
            quality_score = sum(
                quality_scores.get(dim, 0.0) * QUALITY_WEIGHTS[dim]
                for dim in QUALITY_DIMENSIONS
            ) / sum(QUALITY_WEIGHTS.values())
            # Normalize from 1-5 scale to 0-1
            quality_score = (quality_score - 1) / 4

        # 3. Combined score
        if self.quality_rubric and quality_score > 0:
            combined = (1 - self.quality_weight) * pass_rate + self.quality_weight * quality_score
        else:
            combined = pass_rate

        return {
            "score": combined,
            "passed": all_passed,
            "details": {
                "pass_rate": pass_rate,
                "n_test_cases": len(test_cases),
                "n_passed": sum(t["passed"] for t in test_results),
                "test_results": test_results,
                "code_extracted": bool(code),
                "quality_scores": quality_scores,
                "quality_score_normalized": quality_score,
                "difficulty": task.get("difficulty", "unknown"),
            },
        }

    def aggregate(self, results: list[dict]) -> dict:
        base = super().aggregate(results)

        all_test_cases = [tc for r in results for tc in r["details"]["test_results"]]
        if all_test_cases:
            base["overall_test_case_pass_rate"] = (
                sum(tc["passed"] for tc in all_test_cases) / len(all_test_cases)
            )
        else:
            base["overall_test_case_pass_rate"] = 0.0

        base["task_pass_rate"] = base["pass_rate"]  # tasks where ALL tests pass

        # Quality averages
        q_tasks = [r for r in results if r["details"]["quality_scores"]]
        if q_tasks:
            for dim in QUALITY_DIMENSIONS:
                vals = [r["details"]["quality_scores"].get(dim, 0) for r in q_tasks]
                base[f"avg_quality_{dim}"] = sum(vals) / len(vals)

        # Per-difficulty breakdown
        diff_scores: dict[str, list] = defaultdict(list)
        for r in results:
            d = r["details"].get("difficulty", "unknown")
            diff_scores[d].append(r["score"])
        base["per_difficulty"] = {
            d: {"avg_score": sum(s) / len(s), "n": len(s)}
            for d, s in diff_scores.items()
        }
        return base

    # ------------------------------------------------------------------
    # Code extraction
    # ------------------------------------------------------------------

    def _extract_code(self, response: str) -> str:
        """Extract Python code from markdown code blocks or raw response."""
        for pattern in CODE_FENCE_PATTERNS:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                return textwrap.dedent(match.group(1)).strip()

        # Fallback: assume entire response is code if it looks like code
        lines = response.strip().splitlines()
        code_like = sum(1 for ln in lines if ln.startswith(("def ", "import ", "    ", "#")))
        if code_like >= len(lines) * 0.5 and lines:
            return response.strip()
        return ""

    # ------------------------------------------------------------------
    # Sandboxed execution
    # ------------------------------------------------------------------

    def _run_tests(self, code: str, function_name: str, test_cases: list[dict]) -> list[dict]:
        """Execute code in a subprocess and run each test case."""
        if not code:
            return [{"input": tc.get("input"), "expected": tc.get("expected"), "passed": False, "error": "No code extracted"} for tc in test_cases]

        results = []
        for tc in test_cases:
            inp = tc.get("input")
            expected = tc.get("expected")
            result = self._run_single_test(code, function_name, inp, expected)
            results.append(result)
        return results

    def _run_single_test(self, code: str, function_name: str, inp: any, expected: any) -> dict:
        """Run one test case in an isolated subprocess."""
        test_script = f"""
import json
import sys

{code}

try:
    inp = json.loads(sys.stdin.read())
    result = {function_name}(inp)
    print(json.dumps({{"result": result, "error": None}}))
except Exception as e:
    print(json.dumps({{"result": None, "error": str(e)}}))
"""
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
                f.write(test_script)
                script_path = f.name

            proc = subprocess.run(
                [sys.executable, script_path],
                input=json.dumps(inp),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            os.unlink(script_path)

            if proc.returncode != 0 or not proc.stdout.strip():
                return {
                    "input": inp,
                    "expected": expected,
                    "passed": False,
                    "error": proc.stderr.strip() or "Non-zero exit",
                    "actual": None,
                }

            output = json.loads(proc.stdout.strip())
            if output.get("error"):
                return {"input": inp, "expected": expected, "passed": False, "error": output["error"], "actual": None}

            actual = output["result"]
            passed = actual == expected
            return {"input": inp, "expected": expected, "actual": actual, "passed": passed, "error": None}

        except subprocess.TimeoutExpired:
            try:
                os.unlink(script_path)
            except Exception:
                pass
            return {"input": inp, "expected": expected, "passed": False, "error": "Timeout", "actual": None}
        except Exception as exc:
            return {"input": inp, "expected": expected, "passed": False, "error": str(exc), "actual": None}

    # ------------------------------------------------------------------
    # Quality rubric
    # ------------------------------------------------------------------

    def _run_quality_rubric(self, task: dict, code: str) -> dict[str, float]:
        """Call judge_fn to score code quality on 4 dimensions."""
        rubric_prompt = (
            f"Rate this Python code on 4 dimensions (1-5 each):\n"
            f"- readability\n- efficiency\n- error_handling\n- style\n\n"
            f"Task: {task.get('prompt', '')}\n\nCode:\n```python\n{code}\n```\n\n"
            f"Return JSON: {{\"readability\": N, \"efficiency\": N, \"error_handling\": N, \"style\": N}}"
        )
        try:
            raw = self.judge_fn(rubric_prompt)
            # Extract JSON from response
            match = re.search(r"\{.*?\}", raw, re.DOTALL)
            if match:
                scores = json.loads(match.group())
                return {dim: float(scores.get(dim, 3.0)) for dim in QUALITY_DIMENSIONS}
        except Exception as exc:
            logger.warning(f"Quality rubric failed: {exc}")
        return {dim: 3.0 for dim in QUALITY_DIMENSIONS}
