"""
MLB Projection Engine — Replaces weather/forecast_ensemble.py for strikeout ladders
Uses public Steamer/ZiPS-style projections + matchup adjustments.
"""
import math
import logging
import requests
from datetime import datetime, timezone
from config import settings

logger = logging.getLogger(__name__)

class MLBProjectionEngine:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "PolyWeatherBot-MLB/1.0"})

    def get_pitcher_strikeout_projection(
        self,
        pitcher_name: str,
        opponent_team: str,
        game_date: str,  # YYYY-MM-DD
    ) -> dict:
        """Return projected Ks + uncertainty for a starting pitcher."""
        # Placeholder for real projection fetch (FanGraphs Steamer, etc.)
        # In production: scrape or use public API for Steamer/ZiPS projected K/9 + IP
        # For now: simple baseline + matchup adjustment

        base_k_per_game = 6.5  # average starter early season
        matchup_factor = 1.0   # 0.85 = tough matchup, 1.15 = favorable

        # Simple early-season logic (expand with real data later)
        projected_ks = base_k_per_game * matchup_factor
        uncertainty = 1.8  # std dev for early season

        return {
            "pitcher": pitcher_name,
            "projected_ks": projected_ks,
            "sigma": uncertainty,
            "sources": ["steamer_baseline", "matchup_adjust"],
            "game_date": game_date,
        }

    def compute_strikeout_bucket_probs(
        self,
        projected_ks: float,
        sigma: float,
        bucket_outcomes: list[str]
    ) -> dict:
        """Analytical normal CDF for K buckets — reuses your ladder style."""
        probs = {}
        total = 0.0
        for outcome in bucket_outcomes:
            # Parse "5-6", "7+", etc.
            if "-" in outcome:
                lo, hi = map(int, outcome.split("-"))
                p = self._norm_cdf(hi + 0.5, projected_ks, sigma) - self._norm_cdf(lo - 0.5, projected_ks, sigma)
            elif "+" in outcome:
                lo = int(outcome.replace("+", ""))
                p = 1.0 - self._norm_cdf(lo - 0.5, projected_ks, sigma)
            else:
                val = int(outcome)
                p = self._norm_cdf(val + 0.5, projected_ks, sigma) - self._norm_cdf(val - 0.5, projected_ks, sigma)

            probs[outcome] = max(0.001, p)
            total += p

        if total > 0:
            probs = {k: v / total for k, v in probs.items()}
        return probs

    def _norm_cdf(self, x: float, mu: float, sigma: float) -> float:
        """Pure Python CDF."""
        if sigma < 0.5:
            sigma = 0.5
        z = (x - mu) / (sigma * (2**0.5))
        return 0.5 * (1 + math.erf(z))
