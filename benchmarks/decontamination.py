"""Contamination detection for eval benchmarks.
Covers: Benchmark creation: novel test sets that don't contaminate training data
"""
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DecontaminationChecker:
    """Detects training data contamination in evaluation benchmarks."""

    def compute_ngrams(self, text: str, n: int = 13) -> set:
        """Compute n-grams from text using whitespace tokenization.

        Args:
            text: Input text
            n: N-gram size (default 13, as used in GPT contamination checks)

        Returns:
            Set of n-gram tuples
        """
        tokens = text.lower().split()
        if len(tokens) < n:
            return set()
        return set(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))

    def ngram_overlap_ratio(self, eval_text: str, training_text: str, n: int = 13) -> float:
        """Compute fraction of eval n-grams that appear in training text.

        Args:
            eval_text: Eval example text
            training_text: Training corpus text
            n: N-gram size

        Returns:
            Overlap ratio (0.0 to 1.0)
        """
        eval_ngrams = self.compute_ngrams(eval_text, n)
        if not eval_ngrams:
            return 0.0

        training_ngrams = self.compute_ngrams(training_text, n)
        overlap = eval_ngrams & training_ngrams
        return len(overlap) / len(eval_ngrams)

    def check_ngram_contamination(
        self,
        eval_examples: list,
        training_corpus: list,
        threshold: float = 0.3,
        n: int = 13,
    ) -> dict:
        """Check eval examples for n-gram contamination against training corpus.

        Args:
            eval_examples: List of dicts with 'prompt' (and optionally 'expected_answer')
            training_corpus: List of training text strings
            threshold: Flag if max overlap exceeds this value
            n: N-gram size

        Returns:
            {contaminated: list, clean: list, contamination_rate: float}
        """
        contaminated = []
        clean = []

        for i, example in enumerate(eval_examples):
            # Build eval text from prompt + expected answer
            eval_text = example.get("prompt", "")
            if "expected_answer" in example:
                eval_text += " " + str(example["expected_answer"])

            max_overlap = 0.0
            most_similar_corpus = ""

            for training_text in training_corpus:
                overlap = self.ngram_overlap_ratio(eval_text, training_text, n)
                if overlap > max_overlap:
                    max_overlap = overlap
                    most_similar_corpus = training_text[:200]

            entry = {
                **example,
                "max_ngram_overlap": round(max_overlap, 4),
                "most_similar_training_snippet": most_similar_corpus,
                "contaminated_ngram": max_overlap > threshold,
                "eval_index": i,
            }

            if max_overlap > threshold:
                contaminated.append(entry)
            else:
                clean.append(entry)

        total = len(eval_examples)
        contamination_rate = len(contaminated) / total if total > 0 else 0.0

        return {
            "contaminated": contaminated,
            "clean": clean,
            "contamination_rate": round(contamination_rate, 4),
            "n_total": total,
            "n_contaminated": len(contaminated),
            "n_clean": len(clean),
        }

    def embed_texts(self, texts: list) -> np.ndarray:
        """Compute TF-IDF embeddings for a list of texts.

        Args:
            texts: List of strings to embed

        Returns:
            Matrix of shape (n_texts, n_features)
        """
        vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        matrix = vectorizer.fit_transform(texts)
        return matrix.toarray()

    def embedding_similarity_check(
        self,
        eval_texts: list,
        training_texts: list,
        threshold: float = 0.85,
    ) -> list:
        """Check for high-similarity matches between eval and training texts.

        Args:
            eval_texts: List of eval text strings
            training_texts: List of training text strings
            threshold: Cosine similarity threshold for flagging contamination

        Returns:
            List of {eval_idx, most_similar_training_text, similarity_score}
        """
        if not eval_texts or not training_texts:
            return []

        # Embed all texts together for consistent feature space
        all_texts = eval_texts + training_texts
        all_embeddings = self.embed_texts(all_texts)

        eval_embeddings = all_embeddings[: len(eval_texts)]
        train_embeddings = all_embeddings[len(eval_texts) :]

        # Compute pairwise cosine similarities
        similarity_matrix = cosine_similarity(eval_embeddings, train_embeddings)

        flagged = []
        for eval_idx in range(len(eval_texts)):
            sims = similarity_matrix[eval_idx]
            max_sim_idx = int(np.argmax(sims))
            max_sim = float(sims[max_sim_idx])

            if max_sim > threshold:
                flagged.append(
                    {
                        "eval_idx": eval_idx,
                        "most_similar_training_text": training_texts[max_sim_idx][:300],
                        "similarity_score": round(max_sim, 4),
                        "contaminated_embedding": True,
                    }
                )

        return flagged

    def full_decontamination(
        self,
        eval_dataset: list,
        training_corpus: list,
    ) -> dict:
        """Run both n-gram and embedding contamination checks.

        Args:
            eval_dataset: List of eval example dicts
            training_corpus: List of training text strings

        Returns:
            {clean: list, contaminated: list, contamination_rate, method_breakdown}
        """
        # N-gram check
        ngram_results = self.check_ngram_contamination(eval_dataset, training_corpus)
        ngram_contaminated_ids = {
            ex.get("id", ex.get("eval_index")) for ex in ngram_results["contaminated"]
        }

        # Embedding check
        eval_texts = [ex.get("prompt", "") for ex in eval_dataset]
        embedding_flagged = self.embedding_similarity_check(eval_texts, training_corpus)
        embedding_contaminated_indices = {item["eval_idx"] for item in embedding_flagged}

        # Union of contaminated examples
        contaminated_indices = set()
        for i, ex in enumerate(eval_dataset):
            ex_id = ex.get("id", i)
            if ex_id in ngram_contaminated_ids:
                contaminated_indices.add(i)
            if i in embedding_contaminated_indices:
                contaminated_indices.add(i)

        clean = []
        contaminated = []
        for i, ex in enumerate(eval_dataset):
            if i in contaminated_indices:
                contaminated.append({**ex, "flagged_by_ngram": any(
                    c.get("eval_index") == i for c in ngram_results["contaminated"]
                ), "flagged_by_embedding": i in embedding_contaminated_indices})
            else:
                clean.append(ex)

        total = len(eval_dataset)
        contamination_rate = len(contaminated) / total if total > 0 else 0.0

        return {
            "clean": clean,
            "contaminated": contaminated,
            "contamination_rate": round(contamination_rate, 4),
            "method_breakdown": {
                "ngram": {
                    "n_contaminated": len(ngram_results["contaminated"]),
                    "contamination_rate": ngram_results["contamination_rate"],
                },
                "embedding": {
                    "n_contaminated": len(embedding_flagged),
                    "contamination_rate": round(len(embedding_flagged) / total, 4) if total > 0 else 0.0,
                },
                "combined": {
                    "n_contaminated": len(contaminated),
                    "contamination_rate": round(contamination_rate, 4),
                },
            },
        }

    def export_clean_benchmark(
        self,
        eval_dataset: list,
        training_corpus: list,
        output_path: str,
    ):
        """Run decontamination and export only clean examples to JSONL.

        Args:
            eval_dataset: List of eval example dicts
            training_corpus: List of training text strings
            output_path: Path to save clean benchmark JSONL
        """
        results = self.full_decontamination(eval_dataset, training_corpus)
        clean = results["clean"]
        contaminated = results["contaminated"]

        with open(output_path, "w", encoding="utf-8") as f:
            for example in clean:
                f.write(json.dumps(example) + "\n")

        total = len(eval_dataset)
        removed = len(contaminated)
        remaining = len(clean)

        print(f"Decontamination complete:")
        print(f"  Total examples: {total}")
        print(f"  Removed (contaminated): {removed} ({results['contamination_rate']*100:.1f}%)")
        print(f"  Remaining (clean): {remaining}")
        print(f"  Saved to: {output_path}")
