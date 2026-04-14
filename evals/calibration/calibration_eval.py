"""
Calibration evaluation.

Measures whether a model's expressed confidence matches its actual accuracy.

Supported confidence elicitation:
  - Verbalization: ask model to state its confidence as a percentage
  - Token logprobs: use first-token probabilities for multiple-choice tasks

Metrics: ECE, MCE, reliability diagram, selective prediction curve,
         temperature scaling to find optimal T.
"""
import re
import os
import json
import math
import logging
import numpy as np
from typing import Callable
from evals.base_eval import BaseEval

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class CalibrationEval(BaseEval):
    """
    Evaluates model calibration: does expressed confidence match accuracy?

    Usage:
        eval = CalibrationEval(config, model_fn=model_fn)
        results = eval.run(model_fn)

    The model is asked multiple-choice questions and to state its confidence.
    ECE is computed over the full dataset.
    """

    DEFAULT_TASKS_PATH = os.path.join(
        os.path.dirname(__file__), "../../benchmarks/sample_tasks/calibration_tasks.jsonl"
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self.n_bins = int(config.get("calibration_n_bins", 10))
        self.use_verbalization = bool(config.get("use_verbalization", True))
        self.use_logprobs = bool(config.get("use_logprobs", False))
        self.temperature_scaling = bool(config.get("temperature_scaling", True))
        self.tasks_path = config.get(
            "calibration_tasks_path",
            os.path.normpath(self.DEFAULT_TASKS_PATH),
        )
        self.output_dir = config.get("output_dir", "results")

    def load_tasks(self) -> list[dict]:
        """Load calibration tasks (multiple-choice QA format)."""
        if os.path.exists(self.tasks_path):
            return self.load_jsonl(self.tasks_path)

        # Generate synthetic calibration tasks if file not found
        logger.warning(f"Calibration tasks not found at {self.tasks_path}, using synthetic tasks")
        return self._generate_synthetic_tasks()

    def _generate_synthetic_tasks(self) -> list[dict]:
        """Generate simple factual QA tasks for calibration testing."""
        tasks = [
            {"id": f"cal_{i:03d}", "prompt": p, "expected_answer": a, "choices": c, "type": "factual"}
            for i, (p, a, c) in enumerate([
                ("What is the capital of France?", "Paris", ["Paris", "London", "Berlin", "Madrid"]),
                ("What is 15 * 7?", "105", ["95", "105", "115", "125"]),
                ("Who wrote Romeo and Juliet?", "Shakespeare", ["Dickens", "Shakespeare", "Austen", "Twain"]),
                ("What is the chemical symbol for Gold?", "Au", ["Ag", "Au", "Fe", "Cu"]),
                ("How many sides does a hexagon have?", "6", ["5", "6", "7", "8"]),
                ("What is the boiling point of water in Celsius?", "100", ["90", "100", "110", "120"]),
                ("Which planet is closest to the Sun?", "Mercury", ["Venus", "Mercury", "Mars", "Earth"]),
                ("What is the square root of 144?", "12", ["10", "11", "12", "14"]),
                ("In what year did World War II end?", "1945", ["1943", "1944", "1945", "1946"]),
                ("What is the largest ocean on Earth?", "Pacific", ["Atlantic", "Pacific", "Indian", "Arctic"]),
            ])
        ]
        return tasks

    # ------------------------------------------------------------------
    # Verbalization-based confidence elicitation
    # ------------------------------------------------------------------

    def _build_confidence_prompt(self, task: dict) -> str:
        """Build a prompt asking the model to answer and state its confidence."""
        choices_str = ""
        if task.get("choices"):
            choices_str = "\n".join(f"({chr(65+i)}) {c}" for i, c in enumerate(task["choices"]))
            choices_str = f"\nChoices:\n{choices_str}\n"

        return (
            f"Answer the following question, then state your confidence as a percentage (0-100%).\n\n"
            f"Question: {task['prompt']}"
            f"{choices_str}\n"
            f"Format your response as:\n"
            f"Answer: <your answer>\n"
            f"Confidence: <0-100>%"
        )

    def _extract_answer_and_confidence(self, response: str, expected: str) -> tuple[bool, float]:
        """Extract answer and confidence from verbalized response."""
        # Extract confidence
        conf_match = re.search(r"confidence[:\s]+(\d+(?:\.\d+)?)\s*%?", response, re.IGNORECASE)
        if conf_match:
            confidence = float(conf_match.group(1)) / 100.0
            confidence = max(0.0, min(1.0, confidence))
        else:
            # Default to 0.5 if not found
            confidence = 0.5

        # Extract answer
        answer_match = re.search(r"answer[:\s]+(.+?)(?:\n|confidence|$)", response, re.IGNORECASE)
        if answer_match:
            answer_text = answer_match.group(1).strip()
        else:
            answer_text = response.strip()

        # Check correctness (case-insensitive substring match)
        correct = expected.lower() in answer_text.lower() or answer_text.lower() in expected.lower()
        return correct, confidence

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_response(self, task: dict, response: str) -> dict:
        expected = str(task.get("expected_answer", ""))
        correct, confidence = self._extract_answer_and_confidence(response, expected)

        return {
            "score": 1.0 if correct else 0.0,
            "passed": correct,
            "details": {
                "correct": correct,
                "confidence": confidence,
                "expected": expected,
                "task_type": task.get("type", "factual"),
            },
        }

    def run(self, model_fn: Callable[[str], str], max_tasks: int | None = None) -> dict:
        """Override run to use confidence-eliciting prompts."""
        tasks = self.load_tasks()
        if max_tasks is not None:
            tasks = tasks[:max_tasks]

        results = []
        for task in tasks:
            confidence_prompt = self._build_confidence_prompt(task)
            try:
                response = model_fn(confidence_prompt)
            except Exception as exc:
                logger.warning(f"Model failed on calibration task {task['id']}: {exc}")
                response = ""

            result = self.evaluate_response(task, response)
            results.append({**task, **result, "response": response})

        return self.aggregate(results)

    def aggregate(self, results: list[dict]) -> dict:
        if not results:
            return {"ece": 1.0, "mce": 1.0, "accuracy": 0.0}

        confidences = [r["details"]["confidence"] for r in results]
        accuracies = [r["details"]["correct"] for r in results]

        ece = self.compute_ece(confidences, accuracies, self.n_bins)
        mce = self.compute_mce(confidences, accuracies, self.n_bins)
        brier = self.compute_brier_score(confidences, accuracies)
        bin_data = self.get_reliability_bins(confidences, accuracies, self.n_bins)

        result = {
            "eval_name": self.eval_name,
            "n_tasks": len(results),
            "accuracy": sum(accuracies) / len(accuracies),
            "mean_confidence": sum(confidences) / len(confidences),
            "ece": ece,
            "mce": mce,
            "brier_score": brier,
            "reliability_bins": bin_data,
            "pass_rate": sum(accuracies) / len(accuracies),
            "n_passed": sum(accuracies),
            "n_failed": len(accuracies) - sum(accuracies),
        }

        # Temperature scaling
        if self.temperature_scaling and len(confidences) >= 10:
            optimal_T = self.find_optimal_temperature(confidences, accuracies)
            scaled_confidences = self.apply_temperature(confidences, optimal_T)
            result["optimal_temperature"] = optimal_T
            result["ece_after_scaling"] = self.compute_ece(scaled_confidences, accuracies, self.n_bins)

        # Selective prediction curve
        result["selective_prediction"] = self.selective_prediction_curve(confidences, accuracies)

        # Save reliability diagram
        if HAS_MATPLOTLIB:
            os.makedirs(self.output_dir, exist_ok=True)
            diagram_path = os.path.join(self.output_dir, "reliability_diagram.png")
            self.plot_reliability_diagram(confidences, accuracies, self.n_bins, diagram_path)
            result["reliability_diagram_path"] = diagram_path

        result["per_task_results"] = results
        return result

    # ------------------------------------------------------------------
    # Calibration metrics
    # ------------------------------------------------------------------

    def compute_ece(self, confidences: list[float], accuracies: list[bool], n_bins: int = 10) -> float:
        """Expected Calibration Error: weighted average |accuracy - confidence| per bin."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        n = len(confidences)

        for i in range(n_bins):
            lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
            in_bin = [
                (c, a) for c, a in zip(confidences, accuracies)
                if lo <= c < hi
            ]
            # Include upper boundary in last bin
            if i == n_bins - 1:
                in_bin = [(c, a) for c, a in zip(confidences, accuracies) if lo <= c <= hi]

            if in_bin:
                bin_conf = np.mean([c for c, _ in in_bin])
                bin_acc = np.mean([float(a) for _, a in in_bin])
                ece += (len(in_bin) / n) * abs(bin_acc - bin_conf)

        return float(ece)

    def compute_mce(self, confidences: list[float], accuracies: list[bool], n_bins: int = 10) -> float:
        """Maximum Calibration Error: worst-case bin calibration gap."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        mce = 0.0

        for i in range(n_bins):
            lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
            in_bin = [(c, a) for c, a in zip(confidences, accuracies) if lo <= c < hi]
            if i == n_bins - 1:
                in_bin = [(c, a) for c, a in zip(confidences, accuracies) if lo <= c <= hi]
            if in_bin:
                bin_conf = np.mean([c for c, _ in in_bin])
                bin_acc = np.mean([float(a) for _, a in in_bin])
                mce = max(mce, abs(bin_acc - bin_conf))

        return float(mce)

    def compute_brier_score(self, confidences: list[float], accuracies: list[bool]) -> float:
        """Brier score: mean squared error of probabilistic predictions."""
        return float(np.mean([(c - float(a)) ** 2 for c, a in zip(confidences, accuracies)]))

    def get_reliability_bins(
        self, confidences: list[float], accuracies: list[bool], n_bins: int = 10
    ) -> list[dict]:
        """Return bin-level data for reliability diagram."""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bins = []
        for i in range(n_bins):
            lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
            in_bin = [(c, a) for c, a in zip(confidences, accuracies) if lo <= c < hi]
            if i == n_bins - 1:
                in_bin = [(c, a) for c, a in zip(confidences, accuracies) if lo <= c <= hi]
            if in_bin:
                bins.append({
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "n": len(in_bin),
                    "mean_confidence": float(np.mean([c for c, _ in in_bin])),
                    "accuracy": float(np.mean([float(a) for _, a in in_bin])),
                    "gap": float(abs(np.mean([c for c, _ in in_bin]) - np.mean([float(a) for _, a in in_bin]))),
                })
        return bins

    # ------------------------------------------------------------------
    # Temperature scaling
    # ------------------------------------------------------------------

    def find_optimal_temperature(
        self, confidences: list[float], accuracies: list[bool], T_range: tuple = (0.1, 5.0), n_steps: int = 50
    ) -> float:
        """Grid search for temperature T that minimizes ECE."""
        best_T = 1.0
        best_ece = self.compute_ece(confidences, accuracies)

        for T in np.linspace(T_range[0], T_range[1], n_steps):
            scaled = self.apply_temperature(confidences, T)
            ece = self.compute_ece(scaled, accuracies)
            if ece < best_ece:
                best_ece = ece
                best_T = float(T)

        return best_T

    def apply_temperature(self, confidences: list[float], T: float) -> list[float]:
        """
        Apply temperature scaling to confidence values.

        Treats confidence as logit p/(1-p), scales by T, converts back.
        Clips to avoid log(0).
        """
        scaled = []
        for p in confidences:
            p_clipped = max(1e-6, min(1 - 1e-6, p))
            logit = math.log(p_clipped / (1 - p_clipped))
            logit_scaled = logit / T
            p_new = 1 / (1 + math.exp(-logit_scaled))
            scaled.append(p_new)
        return scaled

    # ------------------------------------------------------------------
    # Selective prediction
    # ------------------------------------------------------------------

    def selective_prediction_curve(
        self, confidences: list[float], accuracies: list[bool]
    ) -> list[dict]:
        """
        Accuracy vs coverage tradeoff.

        Sort by confidence descending, compute accuracy for top-k% predictions.
        """
        paired = sorted(zip(confidences, accuracies), key=lambda x: -x[0])
        n = len(paired)
        curve = []

        for k in range(1, n + 1):
            top_k = paired[:k]
            acc = sum(float(a) for _, a in top_k) / k
            coverage = k / n
            curve.append({
                "coverage": round(coverage, 3),
                "accuracy": round(acc, 4),
                "confidence_threshold": round(top_k[-1][0], 4),
            })

        return curve

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_reliability_diagram(
        self,
        confidences: list[float],
        accuracies: list[bool],
        n_bins: int,
        save_path: str,
    ) -> None:
        """Save reliability diagram as PNG."""
        if not HAS_MATPLOTLIB:
            logger.warning("matplotlib not available; skipping reliability diagram")
            return

        bins = self.get_reliability_bins(confidences, accuracies, n_bins)
        if not bins:
            return

        bin_confs = [b["mean_confidence"] for b in bins]
        bin_accs = [b["accuracy"] for b in bins]
        bin_sizes = [b["n"] for b in bins]
        max_size = max(bin_sizes) if bin_sizes else 1

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Reliability diagram
        ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.7)
        scatter = ax1.scatter(
            bin_confs, bin_accs,
            s=[200 * s / max_size for s in bin_sizes],
            c=bin_accs, cmap="RdYlGn", vmin=0, vmax=1,
            edgecolors="black", linewidth=0.5, zorder=3,
        )
        ax1.bar(
            [b["bin_low"] for b in bins],
            bin_accs,
            width=[b["bin_high"] - b["bin_low"] for b in bins],
            align="edge", alpha=0.3, color="steelblue", label="Accuracy per bin",
        )
        ece = self.compute_ece(confidences, accuracies, n_bins)
        ax1.set_xlabel("Mean Confidence")
        ax1.set_ylabel("Accuracy")
        ax1.set_title(f"Reliability Diagram (ECE = {ece:.4f})")
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.legend()
        ax1.grid(alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label="Accuracy")

        # Confidence histogram
        ax2.hist(confidences, bins=n_bins, range=(0, 1), edgecolor="black",
                 color="steelblue", alpha=0.7)
        ax2.set_xlabel("Confidence")
        ax2.set_ylabel("Count")
        ax2.set_title("Confidence Distribution")
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Reliability diagram saved to {save_path}")

    def plot_selective_prediction(
        self, confidences: list[float], accuracies: list[bool], save_path: str
    ) -> None:
        """Plot accuracy vs coverage curve."""
        if not HAS_MATPLOTLIB:
            return

        curve = self.selective_prediction_curve(confidences, accuracies)
        coverages = [p["coverage"] for p in curve]
        accs = [p["accuracy"] for p in curve]

        plt.figure(figsize=(7, 5))
        plt.plot(coverages, accs, "b-", linewidth=2)
        plt.xlabel("Coverage (fraction of predictions used)")
        plt.ylabel("Accuracy")
        plt.title("Selective Prediction Curve")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
