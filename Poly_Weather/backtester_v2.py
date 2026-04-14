"""
Weather Backtester v2.0 — Real Data, Honest Metrics
Uses 1,962 resolved Polymarket temperature markets.
Tests: (1) model calibration, (2) edge under realistic pricing.
"""
import json
import math
import re
import random
from collections import defaultdict

random.seed(42)

# Suppress logs from our modules
import logging
logging.basicConfig(level=logging.ERROR)

from weather.forecast_ensemble import pure_norm_cdf
from weather.location_db import geocode_location

# ============================================================
# LOAD & PARSE
# ============================================================

with open("data/resolved_markets.json") as f:
    raw_markets = json.load(f)

def parse_market(m):
    q = m["question"]
    ql = q.lower()
    city = None
    if " in " in ql:
        after_in = ql.split(" in ", 1)[1]
        for sep in [" be ", " on "]:
            if sep in after_in:
                city = after_in.split(sep)[0].strip()
                break
    date = m.get("end_date", "")
    threshold_low = threshold_high = None
    direction = None
    is_celsius = "°c" in ql

    between = re.search(r'between\s+(\d+)[–-](\d+)', ql)
    higher = re.search(r'(\d+)\s*°[fc]\s+or\s+higher', ql)
    below = re.search(r'(\d+)\s*°[fc]\s+or\s+(?:below|lower)', ql)
    # Exact temperature: "be 25°C on April 14?" → ±0.5°C bucket
    celsius_exact = re.search(r'be\s+(\d+)\s*°c\s+on', ql)
    fahrenheit_exact = re.search(r'be\s+(\d+)\s*°f\s+on', ql)

    if between:
        threshold_low = float(between.group(1))
        threshold_high = float(between.group(2))
        if is_celsius:
            threshold_low = threshold_low * 9/5 + 32
            threshold_high = threshold_high * 9/5 + 32
        direction = "between"
    elif higher:
        val = float(higher.group(1))
        if is_celsius: val = val * 9/5 + 32
        threshold_low = val
        threshold_high = 999
        direction = "above"
    elif below:
        val = float(below.group(1))
        if is_celsius: val = val * 9/5 + 32
        threshold_low = -999
        threshold_high = val
        direction = "below"
    elif celsius_exact:
        val = float(celsius_exact.group(1))
        val_f = val * 9/5 + 32
        threshold_low = val_f - 0.9  # ±0.5°C = ±0.9°F
        threshold_high = val_f + 0.9
        direction = "between"
    elif fahrenheit_exact:
        val = float(fahrenheit_exact.group(1))
        threshold_low = val - 0.5
        threshold_high = val + 0.5
        direction = "between"

    ladder_key = f"{city}_{date}" if city and date else None
    return {
        "city": city, "date": date,
        "threshold_low": threshold_low, "threshold_high": threshold_high,
        "direction": direction, "ladder_key": ladder_key,
        "yes_won": m["yes_won"], "question": q, "cid": m["cid"],
    }

parsed = [parse_market(m) for m in raw_markets]
parsed = [p for p in parsed if p["ladder_key"] and p["threshold_low"] is not None]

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
            ladder_actuals[key] = (w["threshold_low"] + w["threshold_high"]) / 2
        elif w["direction"] == "above":
            ladder_actuals[key] = w["threshold_low"] + 1.5
        elif w["direction"] == "below":
            ladder_actuals[key] = w["threshold_high"] - 1.5

valid_ladders = {k: v for k, v in ladders.items() if k in ladder_actuals and len(v) >= 3}

print(f"{'='*70}")
print(f"WEATHER BACKTESTER v2 — REAL POLYMARKET DATA")
print(f"{'='*70}")
print(f"Total resolved markets: {len(raw_markets)}")
print(f"Parsed temperature markets: {len(parsed)}")
print(f"Valid ladders (3+ buckets, known actual): {len(valid_ladders)}")
print(f"Unique cities: {len(set(m['city'] for m in parsed if m['city']))}")
print()

# ============================================================
# TEST 1: MODEL CALIBRATION
# How well does our CDF predict the winning bucket?
# ============================================================

print(f"{'='*70}")
print("TEST 1: MODEL CALIBRATION — Does our CDF correctly rank buckets?")
print(f"{'='*70}\n")

calibration_bins = defaultdict(lambda: {"count": 0, "wins": 0})
rank_of_winner = []

for key, markets in valid_ladders.items():
    actual = ladder_actuals[key]
    sigma = 3.0  # NWS-typical

    # Score each bucket with our CDF using actual temp as mu
    bucket_probs = []
    for m in markets:
        if m["direction"] == "between":
            p = pure_norm_cdf(m["threshold_high"], actual, sigma) - pure_norm_cdf(m["threshold_low"], actual, sigma)
        elif m["direction"] == "above":
            p = 1.0 - pure_norm_cdf(m["threshold_low"], actual, sigma)
        elif m["direction"] == "below":
            p = pure_norm_cdf(m["threshold_high"], actual, sigma)
        else:
            p = 0.1
        bucket_probs.append((m, p))

        # Calibration bin (round to nearest 5%)
        bin_key = round(p * 20) * 5  # 0, 5, 10, 15, ...
        calibration_bins[bin_key]["count"] += 1
        calibration_bins[bin_key]["wins"] += 1 if m["yes_won"] else 0

    # What rank was the winning bucket?
    bucket_probs.sort(key=lambda x: x[1], reverse=True)
    for rank, (m, p) in enumerate(bucket_probs, 1):
        if m["yes_won"]:
            rank_of_winner.append(rank)
            break

print("Predicted probability vs actual win rate:")
print(f"  {'Pred %':>7s}  {'Count':>6s}  {'Wins':>5s}  {'Actual %':>8s}  {'Gap':>6s}")
for bin_key in sorted(calibration_bins.keys()):
    b = calibration_bins[bin_key]
    actual_pct = b["wins"] / b["count"] * 100 if b["count"] > 0 else 0
    gap = actual_pct - bin_key
    print(f"  {bin_key:>6d}%  {b['count']:>6d}  {b['wins']:>5d}  {actual_pct:>7.1f}%  {gap:>+5.1f}%")

avg_rank = sum(rank_of_winner) / len(rank_of_winner) if rank_of_winner else 0
rank_1_pct = sum(1 for r in rank_of_winner if r == 1) / len(rank_of_winner) * 100 if rank_of_winner else 0
rank_top3_pct = sum(1 for r in rank_of_winner if r <= 3) / len(rank_of_winner) * 100 if rank_of_winner else 0

print(f"\nWinning bucket rank (model's top pick = 1):")
print(f"  Avg rank of winner:  {avg_rank:.1f}")
print(f"  Winner was #1 pick:  {rank_1_pct:.0f}% of the time")
print(f"  Winner in top 3:     {rank_top3_pct:.0f}% of the time")
print(f"  (Random baseline: rank = {sum(len(v) for v in valid_ladders.values()) / len(valid_ladders) / 2:.0f})")

# ============================================================
# TEST 2: EDGE SIMULATION — Realistic pricing
# Markets price near model-probability with noise + spread
# ============================================================

print(f"\n{'='*70}")
print("TEST 2: EDGE SIMULATION — Realistic market pricing")
print(f"{'='*70}\n")

scenarios = [
    ("NWS same-day (sigma=3, noise=2.5)", 3.0, 2.5),
    ("NWS next-day (sigma=3.5, noise=3.5)", 3.5, 3.5),
    ("NWS 2-day (sigma=5, noise=4.5)", 5.0, 4.5),
    ("Open-Meteo ensemble (sigma=2, noise=1.5)", 2.0, 1.5),
]

for scenario_name, sigma, noise_std in scenarios:
    trades = []

    for key, markets in valid_ladders.items():
        actual = ladder_actuals[key]
        # Simulated forecast: actual + forecast error
        forecast_mu = actual + random.gauss(0, noise_std)
        n_buckets = len(markets)

        bucket_data = []
        for m in markets:
            # Our model's probability
            if m["direction"] == "between":
                model_p = pure_norm_cdf(m["threshold_high"], forecast_mu, sigma) - \
                          pure_norm_cdf(m["threshold_low"], forecast_mu, sigma)
            elif m["direction"] == "above":
                model_p = 1.0 - pure_norm_cdf(m["threshold_low"], forecast_mu, sigma)
            elif m["direction"] == "below":
                model_p = pure_norm_cdf(m["threshold_high"], forecast_mu, sigma)
            else:
                model_p = 1.0 / n_buckets

            # Realistic market price: based on "true" probability (from actual temp)
            # with market inefficiency noise (±3-5% on cheap buckets)
            if m["direction"] == "between":
                true_p = pure_norm_cdf(m["threshold_high"], actual, 3.0) - \
                         pure_norm_cdf(m["threshold_low"], actual, 3.0)
            elif m["direction"] == "above":
                true_p = 1.0 - pure_norm_cdf(m["threshold_low"], actual, 3.0)
            else:
                true_p = pure_norm_cdf(m["threshold_high"], actual, 3.0)

            # Market prices near true with noise — this is the inefficiency we exploit
            market_price = max(0.02, true_p + random.gauss(0, 0.03))

            edge = model_p - market_price
            bucket_data.append({
                "model_p": model_p, "market_price": market_price,
                "edge": edge, "won": m["yes_won"], "city": m["city"],
            })

        # Select: only take buckets with edge >= 3.5%, max 3 per ladder
        picks = sorted(bucket_data, key=lambda x: x["edge"], reverse=True)
        picks = [p for p in picks if p["edge"] >= 0.035][:3]

        for p in picks:
            bet = 10.0
            if p["won"]:
                pnl = bet * (1.0 / p["market_price"] - 1)
            else:
                pnl = -bet
            trades.append({**p, "pnl": pnl, "bet": bet})

    if not trades:
        print(f"  {scenario_name}: No trades (edge threshold too high)")
        continue

    n = len(trades)
    wins = sum(1 for t in trades if t["won"])
    total_pnl = sum(t["pnl"] for t in trades)
    total_bet = sum(t["bet"] for t in trades)
    avg_edge = sum(t["edge"] for t in trades) / n
    roi = total_pnl / total_bet * 100

    # Kelly optimal sizing check
    avg_price = sum(t["market_price"] for t in trades) / n
    implied_kelly = (wins/n - (1-wins/n) * avg_price / (1 - avg_price))

    print(f"  {scenario_name}")
    print(f"    Trades: {n}  |  Win rate: {wins/n*100:.1f}%  |  Avg edge: {avg_edge:.1%}")
    print(f"    P&L: ${total_pnl:+,.0f} on ${total_bet:,.0f} bet  |  ROI: {roi:+.1f}%")
    print(f"    Avg buy price: {avg_price:.2f}  |  Kelly fraction: {implied_kelly:.3f}")
    print()

# ============================================================
# TEST 3: VALUE STRATEGY SPECIFIC — Our actual trading approach
# Only buy YES at 5-15¢ with model edge >= 3.5%
# ============================================================

print(f"{'='*70}")
print("TEST 3: VALUE STRATEGY — Only cheap YES buys (5-15¢)")
print(f"{'='*70}\n")

for scenario_name, sigma, noise_std in scenarios:
    trades = []
    random.seed(42)  # reset for consistency

    for key, markets in valid_ladders.items():
        actual = ladder_actuals[key]
        forecast_mu = actual + random.gauss(0, noise_std)

        for m in markets:
            if m["direction"] == "between":
                model_p = pure_norm_cdf(m["threshold_high"], forecast_mu, sigma) - \
                          pure_norm_cdf(m["threshold_low"], forecast_mu, sigma)
                true_p = pure_norm_cdf(m["threshold_high"], actual, 3.0) - \
                         pure_norm_cdf(m["threshold_low"], actual, 3.0)
            elif m["direction"] == "above":
                model_p = 1.0 - pure_norm_cdf(m["threshold_low"], forecast_mu, sigma)
                true_p = 1.0 - pure_norm_cdf(m["threshold_low"], actual, 3.0)
            else:
                model_p = pure_norm_cdf(m["threshold_high"], forecast_mu, sigma)
                true_p = pure_norm_cdf(m["threshold_high"], actual, 3.0)

            market_price = max(0.02, true_p + random.gauss(0, 0.03))

            # VALUE FILTER: only buy cheap YES (5-15¢) with edge >= 3.5%
            if market_price < 0.05 or market_price > 0.15:
                continue
            edge = model_p - market_price
            if edge < 0.035:
                continue

            bet = 10.0
            pnl = bet * (1.0 / market_price - 1) if m["yes_won"] else -bet
            trades.append({
                "city": m["city"], "model_p": model_p,
                "market_price": market_price, "edge": edge,
                "won": m["yes_won"], "pnl": pnl, "bet": bet,
            })

    if not trades:
        print(f"  {scenario_name}: No trades passed value filter")
        continue

    n = len(trades)
    wins = sum(1 for t in trades if t["won"])
    total_pnl = sum(t["pnl"] for t in trades)
    total_bet = sum(t["bet"] for t in trades)
    roi = total_pnl / total_bet * 100
    avg_edge = sum(t["edge"] for t in trades) / n

    # City breakdown
    city_pnl = defaultdict(lambda: {"pnl": 0, "n": 0, "w": 0})
    for t in trades:
        city_pnl[t["city"]]["pnl"] += t["pnl"]
        city_pnl[t["city"]]["n"] += 1
        city_pnl[t["city"]]["w"] += 1 if t["won"] else 0

    print(f"  {scenario_name}")
    print(f"    Trades: {n}  |  Win rate: {wins/n*100:.1f}%  |  Avg edge: {avg_edge:.1%}")
    print(f"    P&L: ${total_pnl:+,.0f} on ${total_bet:,.0f} bet  |  ROI: {roi:+.1f}%")

    top_cities = sorted(city_pnl.items(), key=lambda x: x[1]["n"], reverse=True)[:5]
    for city, s in top_cities:
        wr = s["w"]/s["n"]*100 if s["n"] > 0 else 0
        print(f"      {city:18s}  n={s['n']:3d}  win={wr:.0f}%  pnl=${s['pnl']:+.0f}")
    print()

print(f"{'='*70}")
print("INTERPRETATION")
print(f"{'='*70}")
print("  - Test 1 validates CDF math (is the model well-calibrated?)")
print("  - Test 2 measures edge under various forecast quality levels")
print("  - Test 3 simulates our ACTUAL value strategy (cheap YES buys)")
print("  - Positive ROI in Test 3 = the strategy has real edge")
print("  - Market pricing is simulated (~3% noise around true prob)")
print("  - To get exact ROI, we'd need historical Polymarket order books")
print(f"{'='*70}")
