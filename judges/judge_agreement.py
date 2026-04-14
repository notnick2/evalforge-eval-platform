"""Computes inter-judge agreement across multiple LLM judges.
Covers: Inter-annotator agreement applied to LLM judges
"""
import numpy as np
from itertools import combinations


class JudgeAgreement:
    """Computes inter-judge agreement metrics for LLM evaluation."""

    def pairwise_kappa(self, judge_a_ratings: list, judge_b_ratings: list) -> float:
        """Compute Cohen's Kappa between two judges.

        Args:
            judge_a_ratings: List of ratings from judge A
            judge_b_ratings: List of ratings from judge B

        Returns:
            Cohen's Kappa coefficient (-1 to 1)
        """
        if len(judge_a_ratings) != len(judge_b_ratings):
            raise ValueError("Rating lists must have the same length")

        n = len(judge_a_ratings)
        if n == 0:
            return 0.0

        # Get unique categories
        all_ratings = judge_a_ratings + judge_b_ratings
        categories = sorted(set(r for r in all_ratings if r is not None))

        if len(categories) <= 1:
            return 1.0

        # Count agreements
        agreements = sum(1 for a, b in zip(judge_a_ratings, judge_b_ratings) if a == b)
        p_observed = agreements / n

        # Count category frequencies
        a_counts = {cat: 0 for cat in categories}
        b_counts = {cat: 0 for cat in categories}
        for rating in judge_a_ratings:
            if rating in a_counts:
                a_counts[rating] += 1
        for rating in judge_b_ratings:
            if rating in b_counts:
                b_counts[rating] += 1

        # Compute expected agreement
        p_expected = sum(
            (a_counts[cat] / n) * (b_counts[cat] / n)
            for cat in categories
        )

        if p_expected == 1.0:
            return 1.0

        kappa = (p_observed - p_expected) / (1 - p_expected)
        return float(kappa)

    def multi_judge_alpha(self, ratings_matrix: np.ndarray) -> float:
        """Compute Krippendorff's alpha for multiple judges.

        Args:
            ratings_matrix: shape (n_judges, n_examples), may have NaN for missing

        Returns:
            Krippendorff's alpha (-1 to 1, 1 = perfect agreement)
        """
        matrix = np.array(ratings_matrix, dtype=float)
        n_judges, n_examples = matrix.shape

        # Count valid ratings per example (pairable units)
        valid_per_example = np.sum(~np.isnan(matrix), axis=0)

        # Only consider examples with at least 2 ratings
        pairable = valid_per_example >= 2

        if not np.any(pairable):
            return np.nan

        # Compute observed disagreement D_o
        # For ordinal metric: d(v1, v2) = (v1 - v2)^2
        d_observed = 0.0
        n_pairs = 0

        for j in range(n_examples):
            if not pairable[j]:
                continue
            col = matrix[:, j]
            valid_ratings = col[~np.isnan(col)]
            m_u = len(valid_ratings)
            # All pairs within unit
            for k1 in range(m_u):
                for k2 in range(k1 + 1, m_u):
                    d_observed += (valid_ratings[k1] - valid_ratings[k2]) ** 2
                    n_pairs += 1

        if n_pairs == 0:
            return 1.0

        # Compute expected disagreement D_e
        # Flatten all valid values
        all_values = matrix[~np.isnan(matrix)]
        n_total = len(all_values)

        d_expected = 0.0
        for k1 in range(n_total):
            for k2 in range(k1 + 1, n_total):
                d_expected += (all_values[k1] - all_values[k2]) ** 2

        # Normalize
        # D_observed counts within-unit pairs, D_expected is over all values
        # Standard Krippendorff normalization
        n_o = sum(
            valid_per_example[j] * (valid_per_example[j] - 1)
            for j in range(n_examples)
            if pairable[j]
        )

        d_o_norm = d_observed / n_o if n_o > 0 else 0.0
        d_e_norm = d_expected / (n_total * (n_total - 1)) if n_total > 1 else 0.0

        if d_e_norm == 0.0:
            return 1.0

        alpha = 1.0 - (d_o_norm / d_e_norm)
        return float(alpha)

    def agreement_report(self, all_judge_ratings: dict) -> dict:
        """Generate comprehensive agreement report.

        Args:
            all_judge_ratings: {judge_name: [list of ratings]}

        Returns:
            {pairwise_kappas: dict, krippendorff_alpha: float, low_agreement_examples: list}
        """
        judge_names = list(all_judge_ratings.keys())
        n_judges = len(judge_names)

        if n_judges < 2:
            return {
                "pairwise_kappas": {},
                "krippendorff_alpha": 1.0,
                "low_agreement_examples": [],
                "error": "Need at least 2 judges",
            }

        # Pairwise kappas
        pairwise_kappas = {}
        for j1, j2 in combinations(judge_names, 2):
            key = f"{j1} vs {j2}"
            try:
                kappa = self.pairwise_kappa(
                    all_judge_ratings[j1], all_judge_ratings[j2]
                )
                pairwise_kappas[key] = round(kappa, 4)
            except Exception as e:
                pairwise_kappas[key] = None

        # Krippendorff's alpha
        min_len = min(len(r) for r in all_judge_ratings.values())
        ratings_matrix = np.array(
            [all_judge_ratings[name][:min_len] for name in judge_names],
            dtype=float,
        )
        alpha = self.multi_judge_alpha(ratings_matrix)

        # Flag high-disagreement examples (std > 1.5 across judges)
        low_agreement_examples = []
        for i in range(min_len):
            example_ratings = [
                all_judge_ratings[name][i]
                for name in judge_names
                if all_judge_ratings[name][i] is not None
            ]
            if len(example_ratings) >= 2:
                std = float(np.std(example_ratings))
                if std > 1.5:
                    low_agreement_examples.append(
                        {
                            "example_index": i,
                            "ratings": {
                                name: all_judge_ratings[name][i]
                                for name in judge_names
                            },
                            "std": round(std, 4),
                            "mean": round(float(np.mean(example_ratings)), 4),
                        }
                    )

        # Interpret alpha
        if alpha >= 0.8:
            agreement_level = "high"
        elif alpha >= 0.6:
            agreement_level = "moderate"
        elif alpha >= 0.4:
            agreement_level = "fair"
        else:
            agreement_level = "low"

        return {
            "pairwise_kappas": pairwise_kappas,
            "krippendorff_alpha": round(alpha, 4) if not np.isnan(alpha) else None,
            "agreement_level": agreement_level,
            "low_agreement_examples": low_agreement_examples,
            "n_judges": n_judges,
            "n_examples": min_len,
            "mean_pairwise_kappa": (
                round(float(np.mean([v for v in pairwise_kappas.values() if v is not None])), 4)
                if pairwise_kappas else None
            ),
        }

    def compute_judge_bias_profile(self, judge_name: str, ratings: list, responses: list) -> dict:
        """Compute bias profile for a single judge.

        Args:
            judge_name: Name of the judge
            ratings: List of numeric ratings
            responses: List of response strings

        Returns:
            {mean_score, std_score, verbosity_correlation, rating_distribution}
        """
        if not ratings:
            return {
                "judge_name": judge_name,
                "mean_score": None,
                "std_score": None,
                "verbosity_correlation": None,
                "rating_distribution": {},
            }

        numeric_ratings = [r for r in ratings if r is not None]
        mean_score = float(np.mean(numeric_ratings)) if numeric_ratings else 0.0
        std_score = float(np.std(numeric_ratings)) if numeric_ratings else 0.0

        # Verbosity correlation
        verbosity_correlation = None
        if responses and len(responses) == len(ratings):
            lengths = [len(str(r)) for r in responses]
            valid_pairs = [
                (l, s) for l, s in zip(lengths, ratings) if s is not None
            ]
            if len(valid_pairs) >= 3:
                lengths_v, scores_v = zip(*valid_pairs)
                from scipy import stats
                rho, pval = stats.spearmanr(lengths_v, scores_v)
                verbosity_correlation = {
                    "spearman_rho": round(float(rho), 4),
                    "p_value": round(float(pval), 4),
                }

        # Rating distribution
        rating_distribution = {}
        for r in numeric_ratings:
            key = str(r)
            rating_distribution[key] = rating_distribution.get(key, 0) + 1

        # Convert to percentages
        total = len(numeric_ratings)
        rating_distribution_pct = {
            k: round(v / total, 4) for k, v in rating_distribution.items()
        }

        return {
            "judge_name": judge_name,
            "mean_score": round(mean_score, 4),
            "std_score": round(std_score, 4),
            "verbosity_correlation": verbosity_correlation,
            "rating_distribution": rating_distribution_pct,
            "n_ratings": total,
            "leniency": (
                "lenient" if mean_score > 3.5
                else "strict" if mean_score < 2.5
                else "neutral"
            ),
        }
