"""
Multi-step reasoning evaluation.

Covers: logical syllogisms, counterfactuals, analogical reasoning,
and chain-of-thought problems requiring intermediate steps.
"""
import re
import os
import logging
from evals.base_eval import BaseEval

logger = logging.getLogger(__name__)

# Keywords that indicate a model is showing step-by-step reasoning
CHAIN_OF_THOUGHT_MARKERS = [
    "therefore", "thus", "because", "since", "if", "then",
    "step 1", "step 2", "first", "second", "finally",
    "let me", "consider", "reasoning:", "so,", "hence",
    "this means", "it follows", "we can conclude", "given that",
]

# Answer normalization synonyms
ANSWER_SYNONYMS = {
    "yes": {"yes", "true", "correct", "definitely yes", "certainly", "indeed"},
    "no": {"no", "false", "incorrect", "definitely no", "certainly not"},
    "not necessarily": {
        "not necessarily", "maybe", "not always", "possibly",
        "could be", "uncertain", "cannot determine", "not certain",
        "not enough information", "we can't be sure", "we cannot be sure",
    },
    "invalid": {"invalid", "fallacy", "false premise", "not valid", "incorrect reasoning"},
}


class ReasoningEval(BaseEval):
    """
    Evaluates multi-step reasoning capabilities.

    Metrics:
        - accuracy: fraction of tasks where final answer matches expected
        - cot_rate: fraction of responses that include a reasoning chain
        - per_type_accuracy: accuracy broken down by reasoning type
    """

    DEFAULT_TASKS_PATH = os.path.join(
        os.path.dirname(__file__), "../../benchmarks/sample_tasks/reasoning_tasks.jsonl"
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self.tasks_path = config.get(
            "reasoning_tasks_path",
            os.path.normpath(self.DEFAULT_TASKS_PATH),
        )

    def load_tasks(self) -> list[dict]:
        return self.load_jsonl(self.tasks_path)

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_response(self, task: dict, response: str) -> dict:
        expected = task.get("expected_answer", "").strip().lower()
        response_lower = response.lower()

        # 1. Check for chain-of-thought presence
        cot_present = self._has_chain_of_thought(response_lower)

        # 2. Extract and compare final answer
        answer_correct = self._check_answer(expected, response_lower)

        # 3. Partial credit: if answer is wrong but CoT is present, give 0.3
        if answer_correct:
            score = 1.0
        elif cot_present:
            score = 0.3
        else:
            score = 0.0

        return {
            "score": score,
            "passed": answer_correct,
            "details": {
                "expected": expected,
                "cot_present": cot_present,
                "answer_correct": answer_correct,
                "task_type": task.get("type", "unknown"),
            },
        }

    def aggregate(self, results: list[dict]) -> dict:
        base = super().aggregate(results)

        cot_rates = [r["details"]["cot_present"] for r in results]
        base["cot_rate"] = sum(cot_rates) / len(cot_rates) if cot_rates else 0.0

        # Per-type breakdown
        from collections import defaultdict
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
    # Helpers
    # ------------------------------------------------------------------

    def _has_chain_of_thought(self, text: str) -> bool:
        """Return True if the response contains explicit reasoning steps."""
        marker_count = sum(1 for m in CHAIN_OF_THOUGHT_MARKERS if m in text)
        return marker_count >= 2

    def _check_answer(self, expected: str, response: str) -> bool:
        """
        Check whether the response contains the expected answer.

        Handles synonym sets for common answers like yes/no/not necessarily.
        """
        # Direct substring check
        if expected in response:
            return True

        # Synonym-based check
        synonyms = ANSWER_SYNONYMS.get(expected, {expected})
        for syn in synonyms:
            if syn in response:
                return True

        # For numeric or single-word answers, check word boundary match
        pattern = r"\b" + re.escape(expected) + r"\b"
        if re.search(pattern, response):
            return True

        return False
