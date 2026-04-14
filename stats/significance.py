"""Statistical significance testing for eval comparisons.
Covers: Statistical significance testing
"""
import numpy as np
from scipy import stats


class StatisticalTests:
    """Statistical significance tests for comparing LLM evaluation results."""

    def bootstrap_confidence_interval(
        self,
        scores: list,
        n_bootstrap: int = 10000,
        confidence: float = 0.95,
    ) -> tuple:
        """Compute bootstrap confidence interval for the mean using only numpy.

        Args:
            scores: List of numeric scores
            n_bootstrap: Number of bootstrap iterations (default 10000)
            confidence: Confidence level (default 0.95 for 95% CI)

        Returns:
            (lower_bound, upper_bound) confidence interval tuple
        """
        scores_arr = np.array(scores, dtype=float)
        n = len(scores_arr)

        if n == 0:
            return (np.nan, np.nan)

        if n == 1:
            return (scores_arr[0], scores_arr[0])

        # Bootstrap: sample with replacement and compute means
        bootstrap_means = np.empty(n_bootstrap)
        for i in range(n_bootstrap):
            sample_indices = np.random.randint(0, n, size=n)
            sample = scores_arr[sample_indices]
            bootstrap_means[i] = np.mean(sample)

        # Sort and extract percentiles
        bootstrap_means.sort()
        alpha = 1.0 - confidence
        lower_percentile = alpha / 2.0
        upper_percentile = 1.0 - alpha / 2.0

        lower_idx = int(np.floor(lower_percentile * n_bootstrap))
        upper_idx = int(np.ceil(upper_percentile * n_bootstrap)) - 1

        lower_idx = max(0, min(lower_idx, n_bootstrap - 1))
        upper_idx = max(0, min(upper_idx, n_bootstrap - 1))

        return (float(bootstrap_means[lower_idx]), float(bootstrap_means[upper_idx]))

    def mcnemar_test(
        self,
        model_a_correct: list,
        model_b_correct: list,
    ) -> dict:
        """McNemar's test for paired binary outcomes (with continuity correction).

        Args:
            model_a_correct: List of bool — whether model A was correct per example
            model_b_correct: List of bool — whether model B was correct per example

        Returns:
            {b: int, c: int, statistic: float, p_value: float, significant: bool}
        """
        if len(model_a_correct) != len(model_b_correct):
            raise ValueError("Both lists must have the same length")

        n = len(model_a_correct)
        if n == 0:
            return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "significant": False}

        # Build contingency table
        # b = A correct, B wrong
        # c = A wrong, B correct
        b = sum(1 for a, bv in zip(model_a_correct, model_b_correct) if a and not bv)
        c = sum(1 for a, bv in zip(model_a_correct, model_b_correct) if not a and bv)

        # Also count diagonal
        both_correct = sum(1 for a, bv in zip(model_a_correct, model_b_correct) if a and bv)
        both_wrong = sum(1 for a, bv in zip(model_a_correct, model_b_correct) if not a and not bv)

        if b + c == 0:
            # Perfect agreement between models
            return {
                "b": b,
                "c": c,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "note": "No discordant pairs — models agree on all examples",
            }

        # McNemar statistic with continuity correction
        statistic = (abs(b - c) - 1) ** 2 / (b + c)

        # p-value from chi-squared distribution with df=1
        p_value = float(stats.chi2.sf(statistic, df=1))
        significant = p_value < 0.05

        return {
            "b": b,
            "c": c,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "n_discordant": b + c,
            "statistic": round(float(statistic), 6),
            "p_value": round(p_value, 6),
            "significant": significant,
            "interpretation": (
                f"Model A has significantly better accuracy (b={b} > c={c})"
                if significant and b > c
                else f"Model B has significantly better accuracy (c={c} > b={b})"
                if significant and c > b
                else "No significant difference in accuracy"
            ),
        }

    def wilcoxon_signed_rank_test(
        self,
        scores_a: list,
        scores_b: list,
    ) -> dict:
        """Wilcoxon signed-rank test for paired continuous scores.

        Args:
            scores_a: Continuous scores from model A
            scores_b: Continuous scores from model B

        Returns:
            {statistic: float, p_value: float, significant: bool, effect_size: float}
        """
        if len(scores_a) != len(scores_b):
            raise ValueError("Score lists must have equal length")

        scores_a_arr = np.array(scores_a, dtype=float)
        scores_b_arr = np.array(scores_b, dtype=float)
        n = len(scores_a_arr)

        if n == 0:
            return {
                "statistic": np.nan,
                "p_value": np.nan,
                "significant": False,
                "effect_size": np.nan,
            }

        differences = scores_a_arr - scores_b_arr

        # Check if all differences are zero
        if np.all(differences == 0):
            return {
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
                "effect_size": 0.0,
                "note": "All differences are zero — identical scores",
            }

        try:
            w_stat, p_value = stats.wilcoxon(scores_a_arr, scores_b_arr)
        except ValueError as e:
            return {
                "statistic": np.nan,
                "p_value": np.nan,
                "significant": False,
                "effect_size": np.nan,
                "error": str(e),
            }

        significant = p_value < 0.05

        # Effect size r = Z / sqrt(N)
        # Z from normal approximation: Z = (W - mu_W) / sigma_W
        # For large N, we approximate from p-value
        z_score = stats.norm.ppf(1 - p_value / 2)  # two-tailed
        effect_size = abs(z_score) / np.sqrt(n)

        # Interpret effect size (Cohen's conventions)
        if effect_size < 0.1:
            effect_label = "negligible"
        elif effect_size < 0.3:
            effect_label = "small"
        elif effect_size < 0.5:
            effect_label = "medium"
        else:
            effect_label = "large"

        mean_diff = float(np.mean(differences))
        winner = "A" if mean_diff > 0 else "B" if mean_diff < 0 else "tie"

        return {
            "statistic": round(float(w_stat), 6),
            "p_value": round(float(p_value), 6),
            "significant": significant,
            "effect_size": round(float(effect_size), 4),
            "effect_label": effect_label,
            "mean_difference": round(mean_diff, 4),
            "winner": winner if significant else "tie",
        }

    def compare_models(
        self,
        model_a_results: dict,
        model_b_results: dict,
        alpha: float = 0.05,
    ) -> dict:
        """Compare two models across all eval dimensions with appropriate tests.

        For binary outcomes (pass/fail): McNemar's test
        For continuous scores: Wilcoxon signed-rank test

        Args:
            model_a_results: {dimension: [scores or bool list], ...}
            model_b_results: {dimension: [scores or bool list], ...}
            alpha: Significance level

        Returns:
            {dimension: {model_a_score, model_b_score, ci_a, ci_b, p_value, significant, winner}}
        """
        dimensions = set(model_a_results.keys()) & set(model_b_results.keys())
        comparison = {}

        for dim in dimensions:
            scores_a = model_a_results[dim]
            scores_b = model_b_results[dim]

            if not scores_a or not scores_b:
                continue

            # Determine if binary or continuous
            is_binary = all(isinstance(v, bool) for v in scores_a + scores_b)

            mean_a = float(np.mean([int(v) if isinstance(v, bool) else v for v in scores_a]))
            mean_b = float(np.mean([int(v) if isinstance(v, bool) else v for v in scores_b]))

            # Bootstrap CIs
            ci_a = self.bootstrap_confidence_interval(
                [int(v) if isinstance(v, bool) else v for v in scores_a]
            )
            ci_b = self.bootstrap_confidence_interval(
                [int(v) if isinstance(v, bool) else v for v in scores_b]
            )

            # Statistical test
            if is_binary:
                test_result = self.mcnemar_test(
                    [bool(v) for v in scores_a],
                    [bool(v) for v in scores_b],
                )
                p_value = test_result["p_value"]
                significant = test_result["significant"]
            else:
                # Truncate to same length
                min_len = min(len(scores_a), len(scores_b))
                test_result = self.wilcoxon_signed_rank_test(
                    scores_a[:min_len], scores_b[:min_len]
                )
                p_value = test_result["p_value"]
                significant = test_result["significant"]

            # Determine winner
            if significant:
                winner = "A" if mean_a > mean_b else "B"
            else:
                winner = "tie"

            comparison[dim] = {
                "model_a_score": round(mean_a, 4),
                "model_b_score": round(mean_b, 4),
                "ci_a": (round(ci_a[0], 4), round(ci_a[1], 4)),
                "ci_b": (round(ci_b[0], 4), round(ci_b[1], 4)),
                "p_value": round(p_value, 6) if not np.isnan(p_value) else None,
                "significant": significant,
                "winner": winner,
                "test_used": "mcnemar" if is_binary else "wilcoxon",
                "test_details": test_result,
            }

        # Summary
        wins_a = sum(1 for v in comparison.values() if v["winner"] == "A")
        wins_b = sum(1 for v in comparison.values() if v["winner"] == "B")
        ties = sum(1 for v in comparison.values() if v["winner"] == "tie")

        return {
            "dimensions": comparison,
            "summary": {
                "model_a_wins": wins_a,
                "model_b_wins": wins_b,
                "ties": ties,
                "overall_winner": (
                    "A" if wins_a > wins_b else "B" if wins_b > wins_a else "tie"
                ),
            },
        }

    def is_significant(self, p_value: float, alpha: float = 0.05) -> bool:
        """Check if a p-value is statistically significant.

        Args:
            p_value: The computed p-value
            alpha: Significance threshold (default 0.05)

        Returns:
            True if p_value < alpha
        """
        return p_value < alpha
