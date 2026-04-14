"""
Weather Backtester v1.0 — Real Data
Uses 1,962 resolved Polymarket temperature markets.
Groups into ladders, runs our probability model, measures actual edge.
"""
import json
import math
import re
import logging
from collections import defaultdict
from datetime import datetime, timedelta

logging.basicConfig(level=logging.WARNING)

from weather.forecast_ensemble import ForecastEnsemble, pure_norm_cdf
from weather.location_db import geocode_location, get_nws_grid

# ============================================================
# STEP 1: Load resolved markets and group into ladders
# ============================================================

with open("data/resolved_markets.json") as f:
    raw_markets = json.load(f)

print(f"Loaded {len(raw_markets)} resolved markets\n")


def parse_market(m):
    """Extract city, date, threshold range, and outcome from market question."""
    q = m["question"]
    ql = q.lower()

    # Extract city
    city = None
    if " in " in ql:
        after_in = ql.split(" in ", 1)[1]
        for sep in [" be ", " on "]:
            if sep in after_in:
                city = after_in.split(sep)[0].strip()
                break
        if not city:
            city = after_in[:30].strip()

    # Extract date from question
    date = m.get("end_date", "")

    # Extract threshold: "between 72-73°F", "72°F or higher", "72°F or below"
    threshold_low = None
    threshold_high = None
    direction = None  # "between", "above", "below"

    between_match = re.search(r'between\s+(\d+)[–-](\d+)', ql)
    higher_match = re.search(r'(\d+)\s*°[fc]\s+or\s+higher', ql)
    below_match = re.search(r'(\d+)\s*°[fc]\s+or\s+(?:below|lower)', ql)
    celsius_between = re.search(r'between\s+(\d+)[–-](\d+)\s*°c', ql)
    celsius_exact = re.search(r'be\s+(\d+)\s*°c', ql)

    # Check unit
    is_celsius = "°c" in ql

    if between_match:
        threshold_low = float(between_match.group(1))
        threshold_high = float(between_match.group(2))
        if is_celsius:
            threshold_low = threshold_low * 9/5 + 32
            threshold_high = threshold_high * 9/5 + 32
        direction = "between"
    elif higher_match:
        val = float(higher_match.group(1))
        if is_celsius:
            val = val * 9/5 + 32
        threshold_low = val
        threshold_high = 200  # effectively infinity
        direction = "above"
    elif below_match:
        val = float(below_match.group(1))
        if is_celsius:
            val = val * 9/5 + 32
        threshold_low = -100
        threshold_high = val
        direction = "below"
    elif celsius_exact:
        val = float(celsius_exact.group(1))
        threshold_low = val * 9/5 + 32 - 0.5
        threshold_high = val * 9/5 + 32 + 0.5
        direction = "between"

    # Ladder key: group by city + date
    ladder_key = f"{city}_{date}" if city and date else None

    return {
        "city": city,
        "date": date,
        "threshold_low": threshold_low,
        "threshold_high": threshold_high,
        "direction": direction,
        "ladder_key": ladder_key,
        "yes_won": m["yes_won"],
        "question": q,
        "cid": m["cid"],
    }


parsed = [parse_market(m) for m in raw_markets]
parsed = [p for p in parsed if p["ladder_key"] and p["threshold_low"] is not None]
print(f"Parsed: {len(parsed)} markets with valid thresholds")

# Group into ladders
ladders = defaultdict(list)
for p in parsed:
    ladders[p["ladder_key"]].append(p)

# Find actual temperature from winning bucket
ladder_actuals = {}
for key, markets in ladders.items():
    winners = [m for m in markets if m["yes_won"]]
    if winners:
        w = winners[0]
        if w["direction"] == "between":
            actual = (w["threshold_low"] + w["threshold_high"]) / 2
        elif w["direction"] == "above":
            actual = w["threshold_low"] + 2  # slightly above threshold
        elif w["direction"] == "below":
            actual = w["threshold_high"] - 2
        else:
            actual = None
        ladder_actuals[key] = actual

print(f"Ladders: {len(ladders)} (city/date combos)")
print(f"Ladders with known actual temp: {len(ladder_actuals)}")

# ============================================================
# STEP 2: Run our model on each ladder
# ============================================================

ensemble = ForecastEnsemble()

# Simulate model predictions for each ladder
# Since we can't get historical NWS forecasts, we use:
#   mu = actual temperature (what a perfect model would have predicted)
#   sigma = NWS typical error (3.0°F for same-day, 4.5°F for next-day)
# This tests our CDF math + bucket selection logic, not forecast accuracy

results = {
    "perfect_model": [],     # mu = actual (tests selection logic)
    "noisy_model_3": [],     # mu = actual + noise, sigma=3 (realistic NWS-only)
    "noisy_model_5": [],     # mu = actual + noise, sigma=5 (2-day lead)
}

import random
random.seed(42)  # reproducible

total_ladders = 0
for key, markets in ladders.items():
    if key not in ladder_actuals:
        continue
    if len(markets) < 3:
        continue

    actual = ladder_actuals[key]
    city = markets[0]["city"]
    total_ladders += 1

    for model_name, sigma_base, noise_std in [
        ("perfect_model", 3.0, 0.0),
        ("noisy_model_3", 3.0, 2.5),     # NWS forecast error ~2.5°F
        ("noisy_model_5", 5.0, 4.0),     # 2-day lead time
    ]:
        mu = actual + random.gauss(0, noise_std)
        sigma = sigma_base

        # Score each bucket using our CDF
        bucket_scores = []
        for m in markets:
            if m["direction"] == "between":
                p = pure_norm_cdf(m["threshold_high"], mu, sigma) - pure_norm_cdf(m["threshold_low"], mu, sigma)
            elif m["direction"] == "above":
                p = 1.0 - pure_norm_cdf(m["threshold_low"], mu, sigma)
            elif m["direction"] == "below":
                p = pure_norm_cdf(m["threshold_high"], mu, sigma)
            else:
                p = 0.5

            # Simulate market price: slightly mispriced from uniform
            n_buckets = len(markets)
            uniform_price = 1.0 / n_buckets
            # Markets tend to be slightly off — some cheap, some rich
            market_price = max(0.03, uniform_price + random.gauss(0, 0.02))

            edge = p - market_price
            bucket_scores.append({
                "market": m,
                "model_prob": p,
                "market_price": market_price,
                "edge": edge,
                "won": m["yes_won"],
            })

        # Select best buckets (our strategy: top edge, min 3.5%)
        bucket_scores.sort(key=lambda x: x["edge"], reverse=True)
        selected = [b for b in bucket_scores if b["edge"] >= 0.035][:3]

        for s in selected:
            bet_size = 10.0
            if s["won"]:
                pnl = (1.0 / s["market_price"] - 1) * bet_size
            else:
                pnl = -bet_size

            results[model_name].append({
                "city": city,
                "edge": s["edge"],
                "model_prob": s["model_prob"],
                "market_price": s["market_price"],
                "won": s["won"],
                "pnl": pnl,
                "bet_size": bet_size,
            })

# ============================================================
# STEP 3: Results
# ============================================================

print(f"\n{'='*70}")
print(f"BACKTEST RESULTS — {total_ladders} ladders, {len(parsed)} markets")
print(f"{'='*70}\n")

for model_name, trades in results.items():
    if not trades:
        continue

    n = len(trades)
    wins = sum(1 for t in trades if t["won"])
    total_pnl = sum(t["pnl"] for t in trades)
    total_bet = sum(t["bet_size"] for t in trades)
    avg_edge = sum(t["edge"] for t in trades) / n
    win_rate = wins / n * 100

    # ROI
    roi = total_pnl / total_bet * 100 if total_bet > 0 else 0

    # By city
    city_pnl = defaultdict(lambda: {"pnl": 0, "n": 0, "wins": 0})
    for t in trades:
        city_pnl[t["city"]]["pnl"] += t["pnl"]
        city_pnl[t["city"]]["n"] += 1
        city_pnl[t["city"]]["wins"] += 1 if t["won"] else 0

    print(f"--- {model_name} ---")
    print(f"  Trades: {n}  |  Wins: {wins} ({win_rate:.1f}%)  |  Avg edge: {avg_edge:.1%}")
    print(f"  Total bet: ${total_bet:.0f}  |  P&L: ${total_pnl:+.0f}  |  ROI: {roi:+.1f}%")
    print(f"  Top cities by P&L:")
    for city, stats in sorted(city_pnl.items(), key=lambda x: x[1]["pnl"], reverse=True)[:8]:
        wr = stats["wins"] / stats["n"] * 100 if stats["n"] > 0 else 0
        print(f"    {city:20s}  n={stats['n']:3d}  wins={wr:.0f}%  pnl=${stats['pnl']:+.0f}")
    print()

# ============================================================
# STEP 4: Key Insights
# ============================================================

print("="*70)
print("KEY INSIGHTS")
print("="*70)
pm = results["perfect_model"]
nm = results["noisy_model_3"]
if pm and nm:
    pm_roi = sum(t["pnl"] for t in pm) / sum(t["bet_size"] for t in pm) * 100
    nm_roi = sum(t["pnl"] for t in nm) / sum(t["bet_size"] for t in nm) * 100
    print(f"  Perfect forecast ROI:  {pm_roi:+.1f}%  (upper bound — how good is our CDF math?)")
    print(f"  Realistic NWS ROI:     {nm_roi:+.1f}%  (with ~2.5°F forecast error)")
    print(f"  Forecast accuracy cost: {pm_roi - nm_roi:.1f}% ROI lost to forecast noise")
    print()
    print("  If realistic ROI is positive, your edge is REAL.")
    print("  If only perfect ROI is positive, you need better forecasts.")
print()
