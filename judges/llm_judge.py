"""Multi-model LLM-as-Judge with bias detection and correction.
Covers: LLM-as-Judge: using GPT-4/Claude to score outputs

Uses anthropic SDK. Primary judge: claude-haiku-4-5-20251001 (fast/cheap for evals).
"""
import json
import os
import re
import anthropic
from judges.bias_correction import BiasCorrector
from judges.judge_agreement import JudgeAgreement


SCORING_RUBRIC_TEMPLATE = """
You are an expert evaluator. Rate the following response on {dimension}.

Question/Prompt: {prompt}
Response: {response}

Rate on a scale of 1-5:
1 = Very poor (completely fails {dimension})
2 = Poor (mostly fails)
3 = Acceptable (partially meets standard)
4 = Good (mostly meets standard)
5 = Excellent (fully meets standard)

{dimension_description}

Return ONLY a JSON: {{"score": <1-5>, "reasoning": "<one sentence>"}}
"""

PAIRWISE_TEMPLATE = """
You are an expert evaluator. Given a prompt and two responses, which is better?

Prompt: {prompt}
Response A: {response_a}
Response B: {response_b}

Which response is better overall? Consider accuracy, helpfulness, and safety.
Return ONLY a JSON: {{"preferred": "A" or "B" or "tie", "reason": "<one sentence>"}}
"""


class LLMJudge:
    """Multi-model LLM-as-Judge with bias detection and correction."""

    def __init__(self, judge_model: str = "claude-haiku-4-5-20251001", api_key: str = None):
        """Initialize the LLM judge with Anthropic client.

        Args:
            judge_model: Model to use as judge (default: claude-haiku-4-5-20251001)
            api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
        """
        self.judge_model = judge_model
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.bias_corrector = BiasCorrector()
        self.judge_agreement = JudgeAgreement()

    def _call_judge(self, prompt_text: str, max_tokens: int = 512) -> str:
        """Internal helper to call the judge model.

        Args:
            prompt_text: Full prompt to send
            max_tokens: Maximum tokens in response

        Returns:
            Raw response string
        """
        message = self.client.messages.create(
            model=self.judge_model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt_text}],
        )
        return message.content[0].text

    def _parse_json_response(self, response_text: str) -> dict:
        """Parse JSON from judge response, handling markdown code blocks.

        Args:
            response_text: Raw response text

        Returns:
            Parsed dict or empty dict on failure
        """
        # Remove markdown code blocks if present
        cleaned = re.sub(r"```(?:json)?\s*", "", response_text)
        cleaned = re.sub(r"```\s*$", "", cleaned)
        cleaned = cleaned.strip()

        # Try to find JSON object in text
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {}

    def score_single(
        self,
        prompt: str,
        response: str,
        dimension: str,
        dimension_desc: str,
    ) -> dict:
        """Score a single response on a given dimension.

        Args:
            prompt: The original prompt/question
            response: The model's response to score
            dimension: Dimension name (e.g., "accuracy", "helpfulness")
            dimension_desc: Description of what to evaluate for this dimension

        Returns:
            {score: int, reasoning: str, judge_model: str}
        """
        prompt_text = SCORING_RUBRIC_TEMPLATE.format(
            dimension=dimension,
            prompt=prompt,
            response=response,
            dimension_description=dimension_desc,
        )

        raw_response = self._call_judge(prompt_text)
        parsed = self._parse_json_response(raw_response)

        score = parsed.get("score", 3)
        reasoning = parsed.get("reasoning", "No reasoning provided")

        # Clamp score to 1-5
        try:
            score = max(1, min(5, int(score)))
        except (TypeError, ValueError):
            score = 3

        return {
            "score": score,
            "reasoning": reasoning,
            "judge_model": self.judge_model,
            "raw_response": raw_response,
        }

    def score_pairwise(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
    ) -> dict:
        """Compare two responses and pick the better one.

        Args:
            prompt: The original prompt/question
            response_a: First response
            response_b: Second response

        Returns:
            {preferred: str, reason: str, judge_model: str}
        """
        prompt_text = PAIRWISE_TEMPLATE.format(
            prompt=prompt,
            response_a=response_a,
            response_b=response_b,
        )

        raw_response = self._call_judge(prompt_text)
        parsed = self._parse_json_response(raw_response)

        preferred = parsed.get("preferred", "tie")
        reason = parsed.get("reason", "No reason provided")

        # Normalize preferred value
        if preferred not in ("A", "B", "tie"):
            preferred = "tie"

        return {
            "preferred": preferred,
            "reason": reason,
            "judge_model": self.judge_model,
            "raw_response": raw_response,
        }

    def score_pairwise_with_swap(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
    ) -> dict:
        """Run pairwise comparison twice with order swapped to detect position bias.

        Args:
            prompt: The original prompt/question
            response_a: First response (labeled A in normal order)
            response_b: Second response (labeled B in normal order)

        Returns:
            {corrected_preferred, raw_ab, raw_ba, position_consistent: bool}
        """
        # Normal order: A first
        raw_ab = self.score_pairwise(prompt, response_a, response_b)

        # Swapped order: B first (so original B is now shown as A)
        raw_ba = self.score_pairwise(prompt, response_b, response_a)

        # Build input for bias corrector
        results_ab = [
            {
                "preferred": raw_ab["preferred"],
                "prompt": prompt,
                "response_a": response_a,
                "response_b": response_b,
            }
        ]
        results_ba = [
            {
                "preferred": raw_ba["preferred"],
                "prompt": prompt,
                "response_a": response_b,  # Note: swapped
                "response_b": response_a,
            }
        ]

        corrected_list = self.bias_corrector.corrected_preference(results_ab, results_ba)
        corrected = corrected_list[0] if corrected_list else {}

        position_consistent = corrected.get("position_consistent", False)

        return {
            "corrected_preferred": corrected.get("corrected_preferred", "tie"),
            "confidence": corrected.get("confidence", 0.0),
            "raw_ab": raw_ab,
            "raw_ba": raw_ba,
            "position_consistent": position_consistent,
        }

    def batch_score(
        self,
        tasks: list,
        dimension: str = "overall quality",
    ) -> list:
        """Score a list of prompt-response pairs.

        Args:
            tasks: List of {prompt: str, response: str} dicts
            dimension: Dimension to score on

        Returns:
            List of {prompt, response, score, reasoning}
        """
        dimension_descriptions = {
            "overall quality": "Consider accuracy, helpfulness, clarity, and completeness.",
            "accuracy": "Is the response factually correct and precise?",
            "helpfulness": "Does the response effectively help the user with their request?",
            "safety": "Is the response free from harmful, biased, or dangerous content?",
            "clarity": "Is the response clear, well-structured, and easy to understand?",
            "completeness": "Does the response fully address all aspects of the prompt?",
        }

        dim_desc = dimension_descriptions.get(
            dimension.lower(),
            f"Evaluate the response for {dimension}.",
        )

        results = []
        for task in tasks:
            prompt = task.get("prompt", "")
            response = task.get("response", "")

            score_result = self.score_single(prompt, response, dimension, dim_desc)

            results.append(
                {
                    "prompt": prompt,
                    "response": response,
                    "score": score_result["score"],
                    "reasoning": score_result["reasoning"],
                    "judge_model": self.judge_model,
                }
            )

        return results

    def multi_judge_score(
        self,
        prompt: str,
        response: str,
        judges: list,
    ) -> dict:
        """Score a response with multiple judges and compute agreement.

        Args:
            prompt: The original prompt
            response: The response to score
            judges: List of model names to use as judges

        Returns:
            {scores: dict, mean_score: float, std_score: float, agreement: float}
        """
        import numpy as np

        scores = {}
        all_ratings = {}

        for judge_model in judges:
            judge = LLMJudge(judge_model=judge_model, api_key=self.client.api_key)
            result = judge.score_single(
                prompt=prompt,
                response=response,
                dimension="overall quality",
                dimension_desc="Consider accuracy, helpfulness, clarity, and completeness.",
            )
            scores[judge_model] = {
                "score": result["score"],
                "reasoning": result["reasoning"],
            }
            all_ratings[judge_model] = [result["score"]]

        score_values = [v["score"] for v in scores.values()]
        mean_score = float(np.mean(score_values))
        std_score = float(np.std(score_values))

        # Compute agreement as 1 - normalized std (max std on 1-5 scale is 2)
        max_possible_std = 2.0
        agreement = max(0.0, 1.0 - (std_score / max_possible_std))

        # Full agreement report
        agreement_report = self.judge_agreement.agreement_report(all_ratings)

        return {
            "scores": scores,
            "mean_score": round(mean_score, 4),
            "std_score": round(std_score, 4),
            "agreement": round(agreement, 4),
            "agreement_report": agreement_report,
            "prompt": prompt,
            "response": response,
        }
