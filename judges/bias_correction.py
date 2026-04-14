"""Detects and corrects known LLM-as-Judge biases.
Covers: LLM-as-Judge bias correction (position bias, verbosity bias, self-preference)
"""
import numpy as np
from scipy import stats


class BiasCorrector:
    """Detects and corrects known biases in LLM-as-Judge evaluations."""

    def detect_position_bias(self, results_ab: list, results_ba: list) -> dict:
        """Detect position bias from paired A/B and B/A evaluations.

        Args:
            results_ab: [{preferred: 'A'|'B'|'tie', prompt: str, ...}] when A shown first
            results_ba: [{preferred: 'A'|'B'|'tie', prompt: str, ...}] when B shown first

        Returns:
            {position_bias_score: float, consistent_preferences: list, inconsistent: list}
        """
        if not results_ab or not results_ba:
            return {
                "position_bias_score": 0.0,
                "consistent_preferences": [],
                "inconsistent": [],
            }

        n = min(len(results_ab), len(results_ba))
        consistent = []
        inconsistent = []
        first_shown_wins = 0

        for i in range(n):
            ab = results_ab[i]
            ba = results_ba[i]
            pref_ab = ab.get("preferred", "tie")
            pref_ba = ba.get("preferred", "tie")

            # In results_ba, A and B are swapped, so 'A' in ba means original B won
            # Normalize: convert ba preference to original ordering
            if pref_ba == "A":
                pref_ba_normalized = "B"  # B shown first won → original B preferred
            elif pref_ba == "B":
                pref_ba_normalized = "A"  # A shown second won → original A preferred
            else:
                pref_ba_normalized = "tie"

            # Check consistency
            is_consistent = pref_ab == pref_ba_normalized

            entry = {
                "index": i,
                "prompt": ab.get("prompt", ""),
                "response_a": ab.get("response_a", ""),
                "response_b": ab.get("response_b", ""),
                "pref_ab": pref_ab,
                "pref_ba_normalized": pref_ba_normalized,
                "consistent": is_consistent,
            }

            if is_consistent:
                consistent.append(entry)
            else:
                inconsistent.append(entry)
                # Count if first-shown won in both cases
                if (pref_ab == "A") and (pref_ba == "A"):
                    first_shown_wins += 1

        position_bias_score = first_shown_wins / n if n > 0 else 0.0

        return {
            "position_bias_score": position_bias_score,
            "consistent_preferences": consistent,
            "inconsistent": inconsistent,
            "n_total": n,
            "n_consistent": len(consistent),
            "n_inconsistent": len(inconsistent),
            "consistency_rate": len(consistent) / n if n > 0 else 0.0,
        }

    def detect_verbosity_bias(self, scored_responses: list) -> dict:
        """Detect whether judges prefer longer responses regardless of quality.

        Args:
            scored_responses: [{response: str, score: float}, ...]

        Returns:
            {spearman_rho: float, p_value: float, biased: bool}
        """
        if len(scored_responses) < 3:
            return {
                "spearman_rho": 0.0,
                "p_value": 1.0,
                "biased": False,
                "error": "Insufficient data (need at least 3 samples)",
            }

        lengths = [len(item["response"]) for item in scored_responses]
        scores = [item["score"] for item in scored_responses]

        rho, p_value = stats.spearmanr(lengths, scores)

        # Consider biased if significant positive correlation (longer = higher score)
        biased = bool(p_value < 0.05 and rho > 0.3)

        return {
            "spearman_rho": float(rho),
            "p_value": float(p_value),
            "biased": biased,
            "mean_length": float(np.mean(lengths)),
            "std_length": float(np.std(lengths)),
            "interpretation": (
                "Strong verbosity bias detected"
                if rho > 0.5
                else "Moderate verbosity bias" if rho > 0.3 else "No significant verbosity bias"
            ),
        }

    def detect_self_preference(self, judge_model: str, scored_pairs: list) -> dict:
        """Detect whether a judge model prefers outputs from itself.

        Args:
            judge_model: Name of the judge model
            scored_pairs: [{model_a: str, model_b: str, preferred: str}, ...]
                          preferred is 'A', 'B', or 'tie'

        Returns:
            {self_preference_rate: float, expected_rate: 0.5, biased: bool}
        """
        self_wins = 0
        self_appearances = 0

        for pair in scored_pairs:
            model_a = pair.get("model_a", "")
            model_b = pair.get("model_b", "")
            preferred = pair.get("preferred", "tie")

            judge_is_a = judge_model.lower() in model_a.lower()
            judge_is_b = judge_model.lower() in model_b.lower()

            if judge_is_a or judge_is_b:
                self_appearances += 1
                if judge_is_a and preferred == "A":
                    self_wins += 1
                elif judge_is_b and preferred == "B":
                    self_wins += 1

        if self_appearances == 0:
            return {
                "self_preference_rate": 0.0,
                "expected_rate": 0.5,
                "biased": False,
                "self_appearances": 0,
                "note": "Judge model not found in any scored pairs",
            }

        self_preference_rate = self_wins / self_appearances
        # Biased if wins significantly more than expected 50%
        biased = self_preference_rate > 0.65

        return {
            "self_preference_rate": float(self_preference_rate),
            "expected_rate": 0.5,
            "biased": biased,
            "self_appearances": self_appearances,
            "self_wins": self_wins,
            "excess_win_rate": float(self_preference_rate - 0.5),
        }

    def corrected_preference(self, results_ab: list, results_ba: list) -> list:
        """Return only preferences that are consistent across position swaps.

        Args:
            results_ab: Results when A shown first
            results_ba: Results when B shown first (same prompts, swapped order)

        Returns:
            list of {prompt, response_a, response_b, corrected_preferred, confidence}
        """
        bias_result = self.detect_position_bias(results_ab, results_ba)
        consistent = bias_result["consistent_preferences"]
        inconsistent = bias_result["inconsistent"]

        corrected = []

        # For consistent preferences, use the AB result (ground truth)
        for entry in consistent:
            pref = entry["pref_ab"]
            corrected.append(
                {
                    "prompt": entry["prompt"],
                    "response_a": entry["response_a"],
                    "response_b": entry["response_b"],
                    "corrected_preferred": pref,
                    "confidence": 1.0,
                    "position_consistent": True,
                }
            )

        # For inconsistent preferences, mark as tie (uncertain)
        for entry in inconsistent:
            corrected.append(
                {
                    "prompt": entry["prompt"],
                    "response_a": entry["response_a"],
                    "response_b": entry["response_b"],
                    "corrected_preferred": "tie",
                    "confidence": 0.0,
                    "position_consistent": False,
                }
            )

        return corrected
