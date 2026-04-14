"""
ForecastEnsemble v2 — Weighted Ensemble + Bias Correction + Dynamic Sigma
City+month+lead-time specific weighting (NWS vs Open-Meteo).
Historical bias correction (tune from resolved trades).
NWS-only fallback when Open-Meteo is unavailable.
Pure Python (no numpy/scipy).
"""
import logging
import math
from datetime import datetime, timezone, timedelta
from collections import defaultdict

from weather.nws_client import NWSClient
from weather.openmeteo_client import OpenMeteoClient
from weather.location_db import get_nws_grid, geocode_location

logger = logging.getLogger(__name__)


def pure_norm_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma < 0.5:
        sigma = 0.5
    z = (x - mu) / (sigma * math.sqrt(2))
    return 0.5 * (1 + math.erf(z))


class ForecastEnsemble:
    def __init__(self):
        self.nws = NWSClient()
        self.openmeteo = OpenMeteoClient()

        # === CITY + MONTH + LEAD-TIME WEIGHTS (tune over time) ===
        # How much to trust NWS vs Open-Meteo ensemble mean
        self.weights = defaultdict(lambda: {"nws": 0.55, "openmeteo": 0.45})
        self.weights["new york city"] = {"nws": 0.65, "openmeteo": 0.35}
        self.weights["chicago"] = {"nws": 0.70, "openmeteo": 0.30}
        self.weights["miami"] = {"nws": 0.50, "openmeteo": 0.50}
        self.weights["los angeles"] = {"nws": 0.40, "openmeteo": 0.60}
        self.weights["denver"] = {"nws": 0.60, "openmeteo": 0.40}
        self.weights["houston"] = {"nws": 0.55, "openmeteo": 0.45}
        self.weights["seattle"] = {"nws": 0.60, "openmeteo": 0.40}

        # === HISTORICAL BIAS CORRECTION (in degrees F) ===
        # Format: (city_lower, month, lead_days) -> bias
        # Positive = model under-forecasts highs, add to correct
        # Tune from resolved trade data over time
        self.bias_table = {
            ("new york city", 4, 0): +0.5,
            ("new york city", 4, 1): +0.8,
            ("new york city", 4, 2): +1.2,
            ("chicago", 4, 1): -0.6,
            ("miami", 4, 1): +1.1,
            ("denver", 4, 1): +0.3,
            ("los angeles", 4, 1): +0.7,
        }

    def _get_bias(self, city: str, month: int, days_ahead: int) -> float:
        """Look up bias correction, falling back to (city, month, *) then 0."""
        key = (city.lower() if city else "default", month, days_ahead)
        if key in self.bias_table:
            return self.bias_table[key]
        # Try without lead time specificity
        for d in range(0, 4):
            fallback = (key[0], month, d)
            if fallback in self.bias_table:
                return self.bias_table[fallback]
        return 0.0

    def get_temperature_forecast(
        self, lat: float, lon: float, target_date: str, location_name: str | None = None
    ) -> dict:
        today = datetime.now(timezone.utc).date()
        target = datetime.strptime(target_date, "%Y-%m-%d").date()
        days_ahead = max(0, (target - today).days)

        result = {
            "target_date": target_date,
            "days_ahead": days_ahead,
            "nws_high": None,
            "nws_low": None,
            "ensemble_highs": [],
            "all_members": [],
            "sources": [],
            "mu": None,
            "sigma": None,
        }

        city_key = (location_name or "default").lower()
        month = target.month
        weights = self.weights[city_key]
        bias = self._get_bias(city_key, month, days_ahead)

        nws_value = None
        om_values = []

        # === NWS ===
        try:
            nws_grid = get_nws_grid(location_name) if location_name else None
            if nws_grid:
                office, gx, gy = nws_grid
                hourly = self.nws.get_hourly_forecast(office, gx, gy)
                if hourly:
                    low, high = self.nws.extract_temperature_range(hourly, target_date)
                    if high is not None:
                        nws_value = high + bias
                        result["nws_high"] = nws_value
                        result["nws_low"] = low
                        result["sources"].append("nws")
        except Exception as e:
            logger.debug(f"NWS failed for {location_name}: {e}")

        # === Open-Meteo Ensemble ===
        try:
            om_data = self.openmeteo.get_temperature_ensemble(lat, lon, days=days_ahead + 2)
            if om_data:
                day_idx = min(days_ahead, 6)
                highs = self.openmeteo.extract_ensemble_members(om_data, "temperature_2m_max", day_idx)
                if highs:
                    om_values = [h + bias for h in highs]
                    result["ensemble_highs"] = om_values
                    result["sources"].append("open_meteo")
        except Exception as e:
            logger.debug(f"Open-Meteo failed: {e}")

        # === Weighted ensemble merge ===
        # Correct approach: compute weighted mean from source means,
        # but keep all members at TRUE temperature scale for CDF
        if nws_value is not None and om_values:
            # Both sources: weighted mean + all ensemble members for spread
            om_mean = sum(om_values) / len(om_values)
            weighted_mu = weights["nws"] * nws_value + weights["openmeteo"] * om_mean
            # All members at real scale for sigma computation
            result["all_members"] = [nws_value] + om_values
            result["mu"] = weighted_mu
            # Sigma from ensemble spread + dynamic lead-time scaling
            variance = sum((x - weighted_mu) ** 2 for x in result["all_members"]) / len(result["all_members"])
            sigma = math.sqrt(max(variance, 0.25))
            sigma *= (1.0 + 0.10 * days_ahead)  # widen for longer lead times
            result["sigma"] = sigma
        elif om_values:
            # Open-Meteo only (international cities)
            result["all_members"] = om_values
            mu = sum(om_values) / len(om_values)
            variance = sum((x - mu) ** 2 for x in om_values) / len(om_values)
            sigma = math.sqrt(max(variance, 0.25))
            sigma *= (1.0 + 0.10 * days_ahead)
            result["mu"] = mu
            result["sigma"] = sigma
        elif nws_value is not None:
            # NWS only (Open-Meteo down or international)
            result["all_members"] = [nws_value]
            result["mu"] = nws_value
            result["sigma"] = 3.0 * (1.0 + 0.10 * days_ahead)  # NWS typical error
        # else: no data, mu/sigma stay None

        return result

    def get_precipitation_forecast(
        self, lat: float, lon: float, target_date: str, location_name: str | None = None
    ) -> dict:
        """Precipitation forecast — kept for compatibility."""
        today = datetime.now(timezone.utc).date()
        target = datetime.strptime(target_date, "%Y-%m-%d").date()
        days_ahead = max(0, (target - today).days)

        result = {
            "target_date": target_date,
            "days_ahead": days_ahead,
            "nws_precip": None,
            "ensemble_precip": [],
            "ensemble_snow": [],
            "all_precip_members": [],
            "sources": [],
        }

        try:
            nws_grid = get_nws_grid(location_name) if location_name else None
            if nws_grid:
                office, gx, gy = nws_grid
                grid_data = self.nws.get_gridpoint_data(office, gx, gy)
                result["sources"].append("nws")
        except Exception:
            pass

        try:
            om_data = self.openmeteo.get_precipitation_ensemble(lat, lon, days=days_ahead + 2)
            if om_data:
                day_idx = min(days_ahead, 6)
                precip = self.openmeteo.extract_ensemble_members(om_data, "precipitation_sum", day_idx)
                if precip:
                    result["ensemble_precip"] = precip
                    result["all_precip_members"].extend(precip)
                    result["sources"].append("open_meteo")
        except Exception:
            pass

        return result

    def compute_exceedance_probability(
        self, members: list[float], threshold: float, above: bool = True
    ) -> tuple[float, float]:
        """Works with 1+ members. NWS-only uses sigma=3.0."""
        if not members:
            return 0.5, 0.20

        mu = sum(members) / len(members)

        if len(members) >= 8:
            variance = sum((x - mu) ** 2 for x in members) / len(members)
            sigma = math.sqrt(max(variance, 0.25))
            base_confidence = 0.50
        elif len(members) >= 3:
            variance = sum((x - mu) ** 2 for x in members) / len(members)
            sigma = math.sqrt(max(variance, 1.0))
            base_confidence = 0.40
        else:
            sigma = 3.0
            base_confidence = 0.30

        if above:
            prob = 1.0 - pure_norm_cdf(threshold, mu, sigma)
        else:
            prob = pure_norm_cdf(threshold, mu, sigma)

        dist = abs(mu - threshold)
        confidence = min(0.95, max(base_confidence, base_confidence + (dist / sigma) * 0.18))
        return float(prob), confidence

    def compute_range_probability(
        self, members: list[float], low: float, high: float
    ) -> tuple[float, float]:
        """Works with 1+ members. Used for 'between X-Y' and 'be exactly X' markets."""
        if not members:
            return 0.5, 0.20

        mu = sum(members) / len(members)

        if len(members) >= 8:
            variance = sum((x - mu) ** 2 for x in members) / len(members)
            sigma = math.sqrt(max(variance, 0.25))
            base_confidence = 0.35
        elif len(members) >= 3:
            variance = sum((x - mu) ** 2 for x in members) / len(members)
            sigma = math.sqrt(max(variance, 1.0))
            base_confidence = 0.30
        else:
            sigma = 3.0
            base_confidence = 0.25

        prob = pure_norm_cdf(high, mu, sigma) - pure_norm_cdf(low, mu, sigma)
        confidence = min(0.90, max(base_confidence, base_confidence + ((high - low) / sigma) * 0.12))

        return float(prob), confidence
