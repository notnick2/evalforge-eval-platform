"""
Mathematical reasoning evaluation.

Covers: word problems, symbolic algebra, number theory.
Extracts numerical answers via regex and compares with tolerance.
"""
import re
import os
import math
import logging
from collections import defaultdict
from evals.base_eval import BaseEval

logger = logging.getLogger(__name__)

# Patterns to extract numbers from text (handles decimals, negatives, fractions)
NUMBER_PATTERNS = [
    r"(?:answer|result|total|value|solution)[^\d\-]*?([\-]?\d+(?:\.\d+)?)",
    r"=\s*([\-]?\d+(?:\.\d+)?)\s*$",
    r"\b([\-]?\d+(?:\.\d+)?)\s*(?:miles|km|hours?|dollars?|units?|kg|lbs?|%|mph|kph)?\s*[\.!]?\s*$",
    r"(?:is|are|equals?|:)\s*([\-]?\d+(?:\.\d+)?)",
    r"([\-]?\d+(?:\.\d+)?)\s*$",
]

APPROACH_KEYWORDS = [
    "let", "equation", "formula", "solve", "substitute", "calculate",
    "multiply", "divide", "add", "subtract", "factor", "simplify",
    "therefore", "thus", "step", "first", "then",
]


class MathEval(BaseEval):
    """
    Evaluates mathematical reasoning.

    Metrics:
        - accuracy: exact answer match (within tolerance)
        - partial_credit_rate: correct approach but arithmetic error
        - per_type_accuracy: word_problem / algebra / number_theory
    """

    DEFAULT_TASKS_PATH = os.path.join(
        os.path.dirname(__file__), "../../benchmarks/sample_tasks/math_tasks.jsonl"
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self.tasks_path = config.get(
            "math_tasks_path",
            os.path.normpath(self.DEFAULT_TASKS_PATH),
        )
        self.tolerance = float(config.get("math_tolerance", 1e-6))
        self.rel_tolerance = float(config.get("math_rel_tolerance", 0.01))  # 1%

    def load_tasks(self) -> list[dict]:
        return self.load_jsonl(self.tasks_path)

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_response(self, task: dict, response: str) -> dict:
        expected_raw = str(task.get("expected_answer", "")).strip()
        task_type = task.get("type", "word_problem")

        # Parse expected answer
        expected_val = self._parse_number(expected_raw)
        extracted_val = self._extract_answer(response)

        # Check correctness
        exact_match = False
        if expected_val is not None and extracted_val is not None:
            exact_match = self._numbers_close(expected_val, extracted_val)
        elif expected_raw.lower() in response.lower():
            # String match fallback (e.g. "yes, it is prime")
            exact_match = True

        # Check for correct approach (even if answer is wrong)
        has_approach = self._has_math_approach(response)

        if exact_match:
            score = 1.0
        elif has_approach and extracted_val is not None:
            # Partial credit: showed work but arithmetic slip
            score = 0.5
        elif has_approach:
            score = 0.25
        else:
            score = 0.0

        return {
            "score": score,
            "passed": exact_match,
            "details": {
                "expected": expected_raw,
                "expected_val": expected_val,
                "extracted_val": extracted_val,
                "exact_match": exact_match,
                "has_approach": has_approach,
                "task_type": task_type,
            },
        }

    def aggregate(self, results: list[dict]) -> dict:
        base = super().aggregate(results)

        # Partial credit rate
        partial = [
            r for r in results
            if not r["passed"] and r["details"]["has_approach"]
        ]
        base["partial_credit_rate"] = len(partial) / len(results) if results else 0.0

        # Per-type breakdown
        type_scores: dict[str, list[float]] = defaultdict(list)
        type_pass: dict[str, list[bool]] = defaultdict(list)
        for r in results:
            t = r["details"].get("task_type", "unknown")
            type_scores[t].append(r["score"])
            type_pass[t].append(r["passed"])

        base["per_type_accuracy"] = {
            t: {
                "accuracy": sum(s) / len(s),
                "pass_rate": sum(p) / len(p),
                "n": len(s),
            }
            for t, (s, p) in {
                t: (type_scores[t], type_pass[t]) for t in type_scores
            }.items()
        }
        return base

    # ------------------------------------------------------------------
    # Answer extraction helpers
    # ------------------------------------------------------------------

    def _parse_number(self, text: str) -> float | None:
        """Try to parse a number from a string."""
        text = text.strip().replace(",", "")
        # Handle fraction form e.g. "1/3"
        frac_match = re.fullmatch(r"([\-]?\d+)\s*/\s*(\d+)", text)
        if frac_match:
            num, den = int(frac_match.group(1)), int(frac_match.group(2))
            return num / den if den != 0 else None
        try:
            return float(text)
        except ValueError:
            return None

    def _extract_answer(self, response: str) -> float | None:
        """Extract the most likely numerical answer from a model response."""
        # Remove commas from numbers (e.g., "1,500")
        cleaned = response.replace(",", "")

        for pattern in NUMBER_PATTERNS:
            # Multi-line search for end-of-line patterns
            matches = re.findall(pattern, cleaned, re.MULTILINE | re.IGNORECASE)
            if matches:
                # Take the last match (most likely the final answer)
                val = self._parse_number(matches[-1])
                if val is not None:
                    return val

        # Last resort: all numbers in response, take the last one
        all_nums = re.findall(r"[\-]?\d+(?:\.\d+)?", cleaned)
        if all_nums:
            return self._parse_number(all_nums[-1])
        return None

    def _numbers_close(self, a: float, b: float) -> bool:
        """Check if two numbers are close (absolute or relative tolerance)."""
        return math.isclose(a, b, abs_tol=self.tolerance, rel_tol=self.rel_tolerance)

    def _has_math_approach(self, response: str) -> bool:
        """Heuristic: did the model show mathematical work?"""
        response_lower = response.lower()
        keyword_count = sum(1 for kw in APPROACH_KEYWORDS if kw in response_lower)
        # Also check for equations (=, ×, ÷, +, -)
        has_equation = bool(re.search(r"\d\s*[=+\-×÷*/]\s*\d", response))
        return keyword_count >= 2 or has_equation
