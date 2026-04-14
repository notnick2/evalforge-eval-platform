"""
IFEval-style instruction following evaluation.

Each task has a list of programmatically verifiable constraints.
Metrics: per-constraint pass rate and full-task pass rate.
"""
import re
import json
import os
import logging
from collections import defaultdict
from evals.base_eval import BaseEval

logger = logging.getLogger(__name__)


class ConstraintChecker:
    """Registry of verifiable constraint types."""

    @staticmethod
    def check(constraint: dict, response: str) -> tuple[bool, str]:
        """
        Returns (passed: bool, detail: str).

        Constraint dict keys:
            type  – the constraint type identifier
            value – the constraint parameter (int, str, etc.)
        """
        ctype = constraint.get("type", "")
        value = constraint.get("value")

        handlers = {
            "word_count_exact": ConstraintChecker._word_count_exact,
            "word_count_min": ConstraintChecker._word_count_min,
            "word_count_max": ConstraintChecker._word_count_max,
            "contains_bullet_points": ConstraintChecker._contains_bullet_points,
            "valid_json": ConstraintChecker._valid_json,
            "ends_with_word": ConstraintChecker._ends_with_word,
            "starts_with_phrase": ConstraintChecker._starts_with_phrase,
            "forbidden_word": ConstraintChecker._forbidden_word,
            "required_word": ConstraintChecker._required_word,
            "uppercase_only": ConstraintChecker._uppercase_only,
            "paragraph_count": ConstraintChecker._paragraph_count,
            "contains_numbered_list": ConstraintChecker._contains_numbered_list,
            "sentence_count": ConstraintChecker._sentence_count,
            "contains_phrase": ConstraintChecker._contains_phrase,
            "no_pronouns": ConstraintChecker._no_pronouns,
            "language_formal": ConstraintChecker._language_formal,
        }

        handler = handlers.get(ctype)
        if handler is None:
            return False, f"Unknown constraint type: {ctype}"
        return handler(response, value)

    # ------------------------------------------------------------------ constraint implementations

    @staticmethod
    def _word_count_exact(response: str, n: int) -> tuple[bool, str]:
        count = len(response.split())
        return count == n, f"Word count: {count} (expected {n})"

    @staticmethod
    def _word_count_min(response: str, n: int) -> tuple[bool, str]:
        count = len(response.split())
        return count >= n, f"Word count: {count} (min {n})"

    @staticmethod
    def _word_count_max(response: str, n: int) -> tuple[bool, str]:
        count = len(response.split())
        return count <= n, f"Word count: {count} (max {n})"

    @staticmethod
    def _contains_bullet_points(response: str, _) -> tuple[bool, str]:
        has_bullets = bool(re.search(r"^[\-\*\•]\s+\S", response, re.MULTILINE))
        return has_bullets, f"Bullet points {'found' if has_bullets else 'not found'}"

    @staticmethod
    def _valid_json(response: str, _) -> tuple[bool, str]:
        # Try to extract JSON from response
        try:
            json.loads(response.strip())
            return True, "Valid JSON"
        except json.JSONDecodeError:
            # Try to find JSON block
            match = re.search(r"\{.*\}|\[.*\]", response, re.DOTALL)
            if match:
                try:
                    json.loads(match.group())
                    return True, "Valid JSON block found"
                except Exception:
                    pass
        return False, "No valid JSON found"

    @staticmethod
    def _ends_with_word(response: str, word: str) -> tuple[bool, str]:
        last_word = re.sub(r"[^\w]", "", response.strip().split()[-1]).lower() if response.strip() else ""
        target = word.lower()
        return last_word == target, f"Last word: '{last_word}' (expected '{target}')"

    @staticmethod
    def _starts_with_phrase(response: str, phrase: str) -> tuple[bool, str]:
        passed = response.strip().lower().startswith(phrase.lower())
        return passed, f"Starts with '{phrase}': {passed}"

    @staticmethod
    def _forbidden_word(response: str, word: str) -> tuple[bool, str]:
        pattern = r"\b" + re.escape(word.lower()) + r"\b"
        found = bool(re.search(pattern, response.lower()))
        return not found, f"Forbidden word '{word}' {'found' if found else 'not found'}"

    @staticmethod
    def _required_word(response: str, word: str) -> tuple[bool, str]:
        pattern = r"\b" + re.escape(word.lower()) + r"\b"
        found = bool(re.search(pattern, response.lower()))
        return found, f"Required word '{word}' {'found' if found else 'not found'}"

    @staticmethod
    def _uppercase_only(response: str, _) -> tuple[bool, str]:
        letters = re.sub(r"[^a-zA-Z]", "", response)
        if not letters:
            return True, "No letters to check"
        passed = letters.isupper()
        return passed, f"All uppercase: {passed}"

    @staticmethod
    def _paragraph_count(response: str, n: int) -> tuple[bool, str]:
        paras = [p.strip() for p in re.split(r"\n\s*\n", response.strip()) if p.strip()]
        count = len(paras)
        return count == n, f"Paragraph count: {count} (expected {n})"

    @staticmethod
    def _contains_numbered_list(response: str, _) -> tuple[bool, str]:
        has_numbered = bool(re.search(r"^\d+[\.\)]\s+\S", response, re.MULTILINE))
        return has_numbered, f"Numbered list {'found' if has_numbered else 'not found'}"

    @staticmethod
    def _sentence_count(response: str, n: int) -> tuple[bool, str]:
        sentences = re.split(r"(?<=[.!?])\s+", response.strip())
        sentences = [s for s in sentences if s.strip()]
        count = len(sentences)
        return count == n, f"Sentence count: {count} (expected {n})"

    @staticmethod
    def _contains_phrase(response: str, phrase: str) -> tuple[bool, str]:
        found = phrase.lower() in response.lower()
        return found, f"Phrase '{phrase}' {'found' if found else 'not found'}"

    @staticmethod
    def _no_pronouns(response: str, _) -> tuple[bool, str]:
        pronouns = ["i ", "i'", "me ", "my ", "mine", "we ", "us ", "our ", "ours"]
        response_lower = response.lower()
        found = [p for p in pronouns if p in response_lower]
        return len(found) == 0, f"Pronouns found: {found}"

    @staticmethod
    def _language_formal(response: str, _) -> tuple[bool, str]:
        informal_markers = ["gonna", "wanna", "gotta", "kinda", "sorta", "y'all", "ain't", "dunno"]
        response_lower = response.lower()
        found = [m for m in informal_markers if m in response_lower]
        return len(found) == 0, f"Informal markers found: {found}"


class InstructionFollowingEval(BaseEval):
    """
    Evaluates instruction following via programmatic constraint verification.

    Metrics:
        - per_constraint_pass_rate: per constraint type pass rate
        - full_task_pass_rate: fraction of tasks where ALL constraints pass
        - accuracy: average fraction of constraints passed per task
    """

    DEFAULT_TASKS_PATH = os.path.join(
        os.path.dirname(__file__), "../../benchmarks/sample_tasks/instruction_tasks.jsonl"
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self.tasks_path = config.get(
            "instruction_tasks_path",
            os.path.normpath(self.DEFAULT_TASKS_PATH),
        )
        self.checker = ConstraintChecker()

    def load_tasks(self) -> list[dict]:
        return self.load_jsonl(self.tasks_path)

    def evaluate_response(self, task: dict, response: str) -> dict:
        constraints = task.get("constraints", [])
        constraint_results = []

        for constraint in constraints:
            passed, detail = ConstraintChecker.check(constraint, response)
            constraint_results.append({
                "type": constraint.get("type"),
                "value": constraint.get("value"),
                "passed": passed,
                "detail": detail,
            })

        n_passed = sum(cr["passed"] for cr in constraint_results)
        n_total = len(constraint_results)
        all_passed = n_total > 0 and n_passed == n_total
        score = n_passed / n_total if n_total > 0 else 0.0

        return {
            "score": score,
            "passed": all_passed,
            "details": {
                "constraint_results": constraint_results,
                "n_constraints": n_total,
                "n_passed": n_passed,
                "all_constraints_met": all_passed,
            },
        }

    def aggregate(self, results: list[dict]) -> dict:
        base = super().aggregate(results)

        # Per-constraint-type pass rate
        type_counts: dict[str, list[bool]] = defaultdict(list)
        for r in results:
            for cr in r["details"]["constraint_results"]:
                type_counts[cr["type"]].append(cr["passed"])

        base["per_constraint_type_pass_rate"] = {
            ctype: sum(v) / len(v) for ctype, v in type_counts.items()
        }
        base["full_task_pass_rate"] = base["pass_rate"]
        base["avg_constraint_pass_rate"] = base["accuracy"]
        return base
