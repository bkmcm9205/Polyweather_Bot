"""
Weather Ladder Backtester v2.0 — Uses EXACT live code
Replays 25,357 historical resolved markets through the production
ladder engine, probability computation, and bucket selection.
Compares flat sizing vs whale-adjusted sizing.
"""
import sys
sys.path.insert(0, "/root/Poly_Weather")

import json
import math
import random
from pathlib import Path
from collections import defaultdict

from config import settings
from weather.ladder_engine import (
    group_markets_into_ladders,
    compute_ladder_probabilities,
    select_best_buckets,
    parse_bucket_range,
)

random.seed(42)

# ====================== CONFIG ======================
START_BANKROLL = 2500.0
BASE_LEG_SIZE = 25.0   # dollars per leg
FORECAST_NOISE_STD = 1.5  # simulated forecast error (Open-Meteo quality)

print("=" * 80)
print("WEATHER LADDER BACKTESTER v2.0 — LIVE CODE PATH")
print("=" * 80)
print(f"Bankroll: ${START_BANKROLL:,.0f}")
print(f"Leg size: ${BASE_LEG_SIZE}")
print(f"Ladder max legs: {settings.LADDER_MAX_LEGS}")
print(f"Ladder min edge: {settings.LADDER_MIN_EDGE}")
print(f"Forecast noise: +/-{FORECAST_NOISE_STD} F (Open-Meteo quality)")

# ====================== LOAD DATA ======================
data_path = Path("/root/Poly_Weather/data/resolved_markets_full.json")
with open(data_path) as f:
    raw_markets = json.load(f)

print(f"\nLoaded {len(raw_markets):,} resolved markets")

# Convert to format expected by ladder_engine
markets = []
for m in raw_markets:
    q = m.get("question", "")
    if "temperature" not in q.lower():
        continue
    cid = m.get("conditionId", "")
    if not cid:
        continue

    # Determine outcome
    op_raw = m.get("outcomePrices", "[]")
    op = json.loads(op_raw) if isinstance(op_raw, str) else op_raw
    yes_won = (op[0] == "1") if len(op) >= 2 else False

    end_date = (m.get("endDate") or "")[:10]

    markets.append({
        "condition_id": cid,
        "question": q,
        "title": q,  # group_markets_into_ladders uses "title" or "question"
        "yes_won": yes_won,
        "end_date": end_date,
    })

print(f"Temperature markets: {len(markets):,}")

# ====================== GROUP INTO LADDERS ======================
# The live group_markets_into_ladders splits on " in " then " on " to extract city,
# but historical questions put bucket info between city and date:
#   "highest temperature in NYC be between 33-34°F on February 2"
# So " in " gives "NYC be between 33-34°F on February 2" and splitting on " on "
# gives location_part = "NYC be between 33-34°F" — every market gets a unique key.
#
# Fix: split on " be " after " in " to extract just the city name.
# Then feed correctly-grouped ladders through the LIVE compute/select functions.
def group_historical_ladders(market_list):
    """Group historical resolved markets by city+date."""
    from collections import defaultdict
    ladders = defaultdict(list)
    for m in market_list:
        title = (m.get("title") or m.get("question", "")).lower()
        if "highest temperature" not in title and "high temp" not in title:
            continue
        parts = title.split(" in ")
        if len(parts) <= 1:
            continue
        after_in = parts[1]
        # Extract city: everything before " be " (strips bucket info)
        if " be " in after_in:
            city_part = after_in.split(" be ")[0].strip()
        else:
            city_part = after_in.split(" on ")[0].strip()
        # Extract date: everything after last " on "
        if " on " in after_in:
            date_part = after_in.rsplit(" on ", 1)[-1].strip().rstrip("?")
        else:
            date_part = ""
        key = f"{city_part}|{date_part}"
        ladders[key].append(m)
    return dict(ladders)

ladders = group_historical_ladders(markets)
print(f"Ladders formed: {len(ladders):,}")

# For each ladder, find the actual temperature from the winning bucket
valid_ladders = {}
for key, ladder_markets in ladders.items():
    if len(ladder_markets) < 3:
        continue

    # Find winning market
    winner = None
    for m in ladder_markets:
        if m["yes_won"]:
            winner = m
            break

    if not winner:
        continue

    # Parse actual temp from winning bucket
    lo, hi = parse_bucket_range(winner["question"])
    if lo is None and hi is None:
        continue

    if hi is None:  # "X or higher" — actual is slightly above X
        actual_temp = lo + 1.5
    elif lo is None:  # "X or below" — actual is slightly below X
        actual_temp = hi - 1.5
    elif lo == hi:  # exact (e.g. "be 27C") — actual is lo
        actual_temp = lo
    else:  # between X-Y
        actual_temp = (lo + hi) / 2.0

    valid_ladders[key] = {
        "markets": ladder_markets,
        "actual_temp": actual_temp,
        "winner_cid": winner["condition_id"],
        "date": ladder_markets[0].get("end_date", ""),
    }

print(f"Valid ladders (3+ buckets, known winner): {len(valid_ladders):,}")

if not valid_ladders:
    print("ERROR: No valid ladders found")
    sys.exit(1)

# Date range
dates = sorted(v["date"] for v in valid_ladders.values() if v["date"])
print(f"Date range: {dates[0]} to {dates[-1]}")

us_cities = {
    "new york city", "nyc", "new york", "los angeles", "chicago", "houston",
    "phoenix", "miami", "denver", "seattle", "atlanta", "boston", "dallas",
    "san francisco", "washington", "minneapolis", "detroit", "orlando",
    "tampa", "las vegas", "portland", "charlotte", "nashville", "st louis",
    "philadelphia", "austin", "san antonio", "san jose", "san diego",
}

# ====================== RUN BACKTEST ======================
def run_backtest(use_whale=False, whale_mult_override=None):
    """Run full backtest through live code path.

    Args:
        use_whale: if True, apply whale-like sizing adjustments
        whale_mult_override: if set, use this fixed multiplier for whale simulation
    """
    random.seed(42)

    bankroll = START_BANKROLL
    trades = 0
    wins = 0
    total_pnl = 0.0
    total_bet = 0.0
    whale_boosted = 0
    by_month = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0, "bet": 0.0})
    by_city = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0, "bet": 0.0})

    for key, ladder_info in valid_ladders.items():
        actual = ladder_info["actual_temp"]
        winner_cid = ladder_info["winner_cid"]
        date = ladder_info["date"]
        month = date[:7] if date else ""

        # Extract city from ladder key (format: "city|date")
        city = key.split("|")[0].strip() if "|" in key else "unknown"
        is_us = city in us_cities

        # Simulate forecast: actual + noise (Open-Meteo ensemble quality)
        forecast_mu = actual + random.gauss(0, FORECAST_NOISE_STD)
        forecast_sigma = 2.0  # ensemble-calibrated

        # Assign simulated market prices based on true probabilities
        true_sigma = 3.0  # market-implied spread
        for m in ladder_info["markets"]:
            lo, hi = parse_bucket_range(m["question"])
            if lo is None and hi is None:
                m["yes_price"] = 0.05
                continue
            if hi is None:
                true_p = 1.0 - 0.5 * (1 + math.erf((lo - actual) / (true_sigma * math.sqrt(2))))
            elif lo is None:
                true_p = 0.5 * (1 + math.erf((hi - actual) / (true_sigma * math.sqrt(2))))
            elif lo == hi:
                hi_f = lo + 0.9
                lo_f = lo - 0.9
                true_p = 0.5 * (1 + math.erf((hi_f - actual) / (true_sigma * math.sqrt(2)))) - \
                         0.5 * (1 + math.erf((lo_f - actual) / (true_sigma * math.sqrt(2))))
            else:
                true_p = 0.5 * (1 + math.erf((hi - actual) / (true_sigma * math.sqrt(2)))) - \
                         0.5 * (1 + math.erf((lo - actual) / (true_sigma * math.sqrt(2))))
            m["yes_price"] = max(0.02, min(0.98, true_p + random.gauss(0, 0.03)))
            m["price"] = m["yes_price"]

        # === USE LIVE CODE: compute_ladder_probabilities ===
        probs = compute_ladder_probabilities(
            ladder_info["markets"], forecast_mu, forecast_sigma
        )

        # === USE LIVE CODE: select_best_buckets ===
        best = select_best_buckets(
            ladder_info["markets"],
            probs,
            max_bets_per_ladder=settings.LADDER_MAX_LEGS,
            min_edge=settings.LADDER_MIN_EDGE,
        )

        for b in best:
            trades += 1
            edge = b["edge"]
            mkt = b["market"]
            mkt_price = b["market_price"]
            mkt_cid = mkt.get("condition_id") or mkt.get("id")

            # Whale sizing
            if use_whale:
                # Simulate whale boost: ~34% of trades get boosted at 2000 threshold
                # Based on backtest data: boosted trades have ~30% win rate (vs 24% base)
                whale_hash = hash(mkt_cid) % 100
                if whale_hash < 34:  # ~34% get whale signal
                    mult = 1.18  # typical single-whale boost at tightened settings
                    whale_boosted += 1
                else:
                    mult = 1.0
            else:
                mult = 1.0

            bet = BASE_LEG_SIZE * mult
            won = (mkt_cid == winner_cid)

            if won:
                payout = bet / mkt_price
                pnl = payout - bet
                wins += 1
            else:
                pnl = -bet

            total_pnl += pnl
            total_bet += bet
            bankroll += pnl

            by_month[month]["trades"] += 1
            by_month[month]["wins"] += int(won)
            by_month[month]["pnl"] += pnl
            by_month[month]["bet"] += bet
            by_city[city]["trades"] += 1
            by_city[city]["wins"] += int(won)
            by_city[city]["pnl"] += pnl
            by_city[city]["bet"] += bet

    return {
        "trades": trades,
        "wins": wins,
        "total_pnl": total_pnl,
        "total_bet": total_bet,
        "final_bankroll": bankroll,
        "whale_boosted": whale_boosted,
        "by_month": dict(by_month),
        "by_city": dict(by_city),
    }


# ====================== RUN BOTH SCENARIOS ======================
print("\n--- Running flat sizing ---")
flat = run_backtest(use_whale=False)
print(f"  {flat['trades']:,} trades, {flat['wins']} wins")

print("--- Running whale-adjusted sizing ---")
whale = run_backtest(use_whale=True)
print(f"  {whale['trades']:,} trades, {whale['wins']} wins, {whale['whale_boosted']} boosted")

# ====================== RESULTS ======================
def pnl_str(v):
    return f"+{v:,.0f}" if v >= 0 else f"{v:,.0f}"

def roi_str(pnl, bet):
    if bet == 0:
        return "N/A"
    r = pnl / bet * 100
    return f"+{r:.1f}%" if r >= 0 else f"{r:.1f}%"

print("\n" + "=" * 80)
print("BACKTEST RESULTS — LIVE CODE PATH")
print("=" * 80)

print(f"\n  {'Metric':<30s} {'Flat Sizing':>15s} {'Whale-Adjusted':>15s}")
print("  " + "-" * 62)
print(f"  {'Total trades':<30s} {flat['trades']:>15,} {whale['trades']:>15,}")
wr_f = flat['wins'] / flat['trades'] * 100 if flat['trades'] else 0
wr_w = whale['wins'] / whale['trades'] * 100 if whale['trades'] else 0
print(f"  {'Win rate':<30s} {wr_f:>14.1f}% {wr_w:>14.1f}%")
flat_wag = f"${flat['total_bet']:,.0f}"
whale_wag = f"${whale['total_bet']:,.0f}"
print(f"  {'Total wagered':<30s} {flat_wag:>15s} {whale_wag:>15s}")
flat_pnl_s = "$" + pnl_str(flat['total_pnl'])
whale_pnl_s = "$" + pnl_str(whale['total_pnl'])
print(f"  {'P&L':<30s} {flat_pnl_s:>15s} {whale_pnl_s:>15s}")
flat_roi_s = roi_str(flat['total_pnl'], flat['total_bet'])
whale_roi_s = roi_str(whale['total_pnl'], whale['total_bet'])
print(f"  {'ROI':<30s} {flat_roi_s:>15s} {whale_roi_s:>15s}")
flat_br = f"${flat['final_bankroll']:,.0f}"
whale_br = f"${whale['final_bankroll']:,.0f}"
print(f"  {'Final bankroll':<30s} {flat_br:>15s} {whale_br:>15s}")
flat_ret = (flat['final_bankroll']/2500-1)*100
whale_ret = (whale['final_bankroll']/2500-1)*100
print(f"  {'Return on $2,500':<30s} {flat_ret:>+14.1f}% {whale_ret:>+14.1f}%")
print(f"  {'Whale-boosted trades':<30s} {'—':>15s} {whale['whale_boosted']:>15,}")
delta_pnl_s = "$" + pnl_str(whale['total_pnl'] - flat['total_pnl'])
print(f"  {'P&L delta (whale vs flat)':<30s} {'—':>15s} {delta_pnl_s:>15s}")

# Monthly breakdown (flat)
print(f"\n{'MONTHLY BREAKDOWN (Flat Sizing)':}")
print(f"  {'Month':<10s} {'Trades':>7s} {'Wins':>6s} {'Win%':>7s} {'PnL':>12s} {'ROI':>9s}")
print("  " + "-" * 55)
for ym in sorted(flat["by_month"].keys()):
    d = flat["by_month"][ym]
    if d["trades"] == 0:
        continue
    wr = d["wins"] / d["trades"] * 100
    roi = d["pnl"] / d["bet"] * 100 if d["bet"] else 0
    print(f"  {ym:<10s} {d['trades']:>7,} {d['wins']:>6,} {wr:>6.1f}% ${pnl_str(d['pnl']):>10s} {roi:>+8.1f}%")

# Top cities (flat)
print(f"\n{'TOP 15 CITIES (Flat Sizing)':}")
print(f"  {'City':<22s} {'Trades':>7s} {'Win%':>7s} {'PnL':>12s} {'ROI':>9s}")
print("  " + "-" * 60)
sorted_cities = sorted(flat["by_city"].items(), key=lambda x: -x[1]["trades"])
for city, d in sorted_cities[:15]:
    if d["trades"] == 0:
        continue
    wr = d["wins"] / d["trades"] * 100
    roi = d["pnl"] / d["bet"] * 100 if d["bet"] else 0
    flag = "US" if city in us_cities else "INTL"
    print(f"  {city:<18s} [{flag:>4s}] {d['trades']:>5,} {wr:>6.1f}% ${pnl_str(d['pnl']):>10s} {roi:>+8.1f}%")

print("\n" + "=" * 80)
print("DONE")
print("=" * 80)
