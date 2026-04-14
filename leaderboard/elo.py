"""Elo rating system for multi-model LLM comparison.
Covers: Multi-model leaderboards
"""
import random
import numpy as np
from datetime import datetime


class EloLeaderboard:
    """Elo-based leaderboard for tracking multi-model LLM comparisons."""

    def __init__(self, k_factor: int = 32, initial_rating: int = 1500):
        """Initialize the Elo leaderboard.

        Args:
            k_factor: Maximum rating change per match (default 32)
            initial_rating: Starting Elo rating for new models (default 1500)
        """
        self.k_factor = k_factor
        self.initial_rating = initial_rating
        self.ratings: dict = {}
        self.match_history: list = []
        self.win_counts: dict = {}
        self.loss_counts: dict = {}
        self.tie_counts: dict = {}

    def add_model(self, model_name: str, initial_rating: int = None):
        """Register a new model with an initial Elo rating.

        Args:
            model_name: Unique model identifier
            initial_rating: Starting rating (uses default if None)
        """
        if model_name not in self.ratings:
            self.ratings[model_name] = float(
                initial_rating if initial_rating is not None else self.initial_rating
            )
            self.win_counts[model_name] = 0
            self.loss_counts[model_name] = 0
            self.tie_counts[model_name] = 0

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Compute expected score (win probability) for player A against player B.

        Args:
            rating_a: Elo rating of player A
            rating_b: Elo rating of player B

        Returns:
            Expected score for A (probability of winning)
        """
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(self, model_a: str, model_b: str, winner: str):
        """Update Elo ratings after a match.

        Args:
            model_a: Name of model A
            model_b: Name of model B
            winner: 'a' (A wins), 'b' (B wins), or 'tie'
        """
        # Register models if not already present
        self.add_model(model_a)
        self.add_model(model_b)

        rating_a = self.ratings[model_a]
        rating_b = self.ratings[model_b]

        expected_a = self.expected_score(rating_a, rating_b)
        expected_b = 1.0 - expected_a

        # Actual scores
        winner_lower = winner.lower()
        if winner_lower == "a":
            actual_a, actual_b = 1.0, 0.0
            self.win_counts[model_a] += 1
            self.loss_counts[model_b] += 1
        elif winner_lower == "b":
            actual_a, actual_b = 0.0, 1.0
            self.win_counts[model_b] += 1
            self.loss_counts[model_a] += 1
        else:  # tie
            actual_a, actual_b = 0.5, 0.5
            self.tie_counts[model_a] += 1
            self.tie_counts[model_b] += 1

        # Update ratings
        new_rating_a = rating_a + self.k_factor * (actual_a - expected_a)
        new_rating_b = rating_b + self.k_factor * (actual_b - expected_b)

        self.ratings[model_a] = new_rating_a
        self.ratings[model_b] = new_rating_b

        # Store match in history
        self.match_history.append(
            {
                "match_id": len(self.match_history) + 1,
                "timestamp": datetime.utcnow().isoformat(),
                "model_a": model_a,
                "model_b": model_b,
                "winner": winner_lower,
                "rating_a_before": rating_a,
                "rating_b_before": rating_b,
                "rating_a_after": new_rating_a,
                "rating_b_after": new_rating_b,
                "expected_a": round(expected_a, 4),
            }
        )

    def from_pairwise_results(self, results: list):
        """Bulk update Elo ratings from a list of pairwise comparison results.

        Args:
            results: List of {model_a: str, model_b: str, preferred: 'A'|'B'|'tie'}
        """
        for result in results:
            model_a = result.get("model_a", "")
            model_b = result.get("model_b", "")
            preferred = result.get("preferred", "tie")

            if not model_a or not model_b:
                continue

            # Normalize preferred to 'a', 'b', or 'tie'
            if preferred.upper() == "A":
                winner = "a"
            elif preferred.upper() == "B":
                winner = "b"
            else:
                winner = "tie"

            self.update(model_a, model_b, winner)

    def get_leaderboard(self) -> list:
        """Return sorted leaderboard with rankings.

        Returns:
            List of {rank, model, elo, wins, losses, ties, win_rate}
        """
        if not self.ratings:
            return []

        leaderboard = []
        for model, elo in self.ratings.items():
            wins = self.win_counts.get(model, 0)
            losses = self.loss_counts.get(model, 0)
            ties = self.tie_counts.get(model, 0)
            total_games = wins + losses + ties

            win_rate = wins / total_games if total_games > 0 else 0.0

            leaderboard.append(
                {
                    "model": model,
                    "elo": round(elo, 1),
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "total_games": total_games,
                    "win_rate": round(win_rate, 4),
                }
            )

        # Sort by Elo descending
        leaderboard.sort(key=lambda x: x["elo"], reverse=True)

        # Add rank
        for i, entry in enumerate(leaderboard, start=1):
            entry["rank"] = i

        return leaderboard

    def compute_confidence_interval(
        self,
        model: str,
        n_bootstrap: int = 1000,
    ) -> tuple:
        """Compute 95% bootstrap confidence interval for a model's Elo rating.

        Args:
            model: Model name
            n_bootstrap: Number of bootstrap samples

        Returns:
            (lower_95, upper_95) confidence interval
        """
        if model not in self.ratings:
            return (self.initial_rating, self.initial_rating)

        # Get matches involving this model
        model_matches = [
            m for m in self.match_history
            if m["model_a"] == model or m["model_b"] == model
        ]

        if len(model_matches) < 2:
            # Not enough data for meaningful CI
            current_elo = self.ratings[model]
            return (round(current_elo - 50, 1), round(current_elo + 50, 1))

        # Bootstrap: resample matches and recompute Elo
        bootstrap_elos = []
        for _ in range(n_bootstrap):
            # Sample matches with replacement
            sampled_matches = random.choices(model_matches, k=len(model_matches))

            # Replay just for this model starting from initial rating
            elo = float(self.initial_rating)
            for match in sampled_matches:
                is_a = match["model_a"] == model
                opponent_elo_before = (
                    match["rating_b_before"] if is_a else match["rating_a_before"]
                )
                expected = self.expected_score(elo, opponent_elo_before)

                winner = match["winner"]
                if (is_a and winner == "a") or (not is_a and winner == "b"):
                    actual = 1.0
                elif winner == "tie":
                    actual = 0.5
                else:
                    actual = 0.0

                elo += self.k_factor * (actual - expected)

            bootstrap_elos.append(elo)

        bootstrap_elos.sort()
        lower = float(np.percentile(bootstrap_elos, 2.5))
        upper = float(np.percentile(bootstrap_elos, 97.5))

        return (round(lower, 1), round(upper, 1))

    def display(self):
        """Pretty-print leaderboard using rich library."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich import box

            console = Console()
            leaderboard = self.get_leaderboard()

            if not leaderboard:
                console.print("[yellow]No models registered in leaderboard.[/yellow]")
                return

            table = Table(
                title="EvalForge LLM Leaderboard",
                box=box.ROUNDED,
                show_header=True,
                header_style="bold cyan",
            )

            table.add_column("Rank", style="bold", justify="center", width=6)
            table.add_column("Model", style="bold white", min_width=20)
            table.add_column("Elo Rating", justify="center", width=12)
            table.add_column("95% CI", justify="center", width=16)
            table.add_column("W / L / T", justify="center", width=12)
            table.add_column("Win Rate", justify="center", width=10)

            for entry in leaderboard:
                model = entry["model"]
                elo = entry["elo"]
                ci = self.compute_confidence_interval(model, n_bootstrap=200)
                ci_str = f"[{ci[0]}, {ci[1]}]"

                wlt = f"{entry['wins']} / {entry['losses']} / {entry['ties']}"
                win_rate = f"{entry['win_rate']*100:.1f}%"

                # Color by rank
                if entry["rank"] == 1:
                    elo_style = "bold green"
                elif entry["rank"] == 2:
                    elo_style = "bold yellow"
                elif entry["rank"] == 3:
                    elo_style = "yellow"
                else:
                    elo_style = "white"

                table.add_row(
                    f"#{entry['rank']}",
                    model,
                    f"[{elo_style}]{elo}[/{elo_style}]",
                    ci_str,
                    wlt,
                    win_rate,
                )

            console.print(table)
            console.print(
                f"\n[dim]Total matches: {len(self.match_history)} | "
                f"K-factor: {self.k_factor} | "
                f"Initial rating: {self.initial_rating}[/dim]"
            )

        except ImportError:
            # Fallback: plain text display
            print("\n=== EvalForge LLM Leaderboard ===")
            print(f"{'Rank':<6} {'Model':<25} {'Elo':>8} {'W/L/T':>12} {'Win Rate':>10}")
            print("-" * 65)
            for entry in self.get_leaderboard():
                wlt = f"{entry['wins']}/{entry['losses']}/{entry['ties']}"
                print(
                    f"#{entry['rank']:<5} {entry['model']:<25} "
                    f"{entry['elo']:>8.1f} {wlt:>12} {entry['win_rate']*100:>9.1f}%"
                )

    def plot_elo_history(self, save_path: str):
        """Plot Elo rating trajectories over time for all models.

        Args:
            save_path: Path to save the PNG plot
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm
        except ImportError:
            print("matplotlib is required for plotting. Install with: pip install matplotlib")
            return

        if not self.match_history:
            print("No match history to plot.")
            return

        # Build Elo trajectories per model over match sequence
        models = list(self.ratings.keys())
        trajectories = {model: [] for model in models}
        match_numbers = {model: [] for model in models}

        for i, match in enumerate(self.match_history):
            model_a = match["model_a"]
            model_b = match["model_b"]

            # Record after-match rating at this match number
            trajectories[model_a].append(match["rating_a_after"])
            match_numbers[model_a].append(i + 1)

            trajectories[model_b].append(match["rating_b_after"])
            match_numbers[model_b].append(i + 1)

        fig, ax = plt.subplots(figsize=(12, 6))

        # Use a color cycle
        colors = cm.tab10(np.linspace(0, 1, len(models)))

        for model, color in zip(models, colors):
            xs = match_numbers[model]
            ys = trajectories[model]
            if xs:
                ax.plot(xs, ys, label=model, color=color, linewidth=2, marker="o", markersize=4)
                # Annotate final rating
                ax.annotate(
                    f"{ys[-1]:.0f}",
                    xy=(xs[-1], ys[-1]),
                    textcoords="offset points",
                    xytext=(5, 0),
                    fontsize=8,
                    color=color,
                )

        ax.axhline(y=self.initial_rating, color="gray", linestyle="--", alpha=0.5,
                   label=f"Initial rating ({self.initial_rating})")

        ax.set_xlabel("Match Number", fontsize=12)
        ax.set_ylabel("Elo Rating", fontsize=12)
        ax.set_title("EvalForge — Elo Rating History", fontsize=14, fontweight="bold")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Elo history plot saved to: {save_path}")
