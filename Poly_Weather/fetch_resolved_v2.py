"""Fetch resolved daily temperature markets — recent first."""
import requests
import json
from collections import Counter

all_markets = []
# Try multiple approaches to get more data
for offset in range(0, 2000, 100):
    r = requests.get("https://gamma-api.polymarket.com/markets", params={
        "tag_id": 84,
        "closed": "true",
        "limit": 100,
        "offset": offset,
        "order": "endDate",
        "ascending": "false",  # newest first
    }, timeout=15)
    batch = r.json()
    if not batch:
        break
    all_markets.extend(batch)
    # Show progress
    if offset % 500 == 0:
        print(f"Fetched {len(all_markets)} markets...")

print(f"\nTotal closed weather markets: {len(all_markets)}")

# Filter to daily city temperature markets
temp_markets = []
for m in all_markets:
    q = m.get("question", "")
    ql = q.lower()
    if "highest temperature" not in ql and "high temperature" not in ql:
        continue
    prices = m.get("outcomePrices", "[]")
    if isinstance(prices, str):
        prices = json.loads(prices)
    yes_won = float(prices[0]) > 0.5 if prices else None
    temp_markets.append({
        "cid": m.get("conditionId", ""),
        "question": q,
        "yes_won": yes_won,
        "volume": float(m.get("volume", 0)),
        "end_date": m.get("endDateIso", ""),
    })

print(f"Daily temperature markets: {len(temp_markets)}")
if temp_markets:
    dates = sorted([m["end_date"] for m in temp_markets if m["end_date"]])
    print(f"Date range: {dates[0]} to {dates[-1]}")

# Better city parsing
def extract_city(question):
    q = question.lower()
    if " in " not in q:
        return None
    after_in = q.split(" in ", 1)[1]
    # City name ends at "be", "on", or a temperature pattern
    for sep in [" be ", " on "]:
        if sep in after_in:
            return after_in.split(sep)[0].strip().title()
    return after_in[:30].strip().title()

cities = [extract_city(m["question"]) for m in temp_markets]
cities = [c for c in cities if c]
city_counts = Counter(cities)

print(f"\nCities: {len(city_counts)}")
for city, n in city_counts.most_common(25):
    # Win rate per city
    city_markets = [m for m in temp_markets if extract_city(m["question"]) == city]
    yes_rate = sum(1 for m in city_markets if m["yes_won"]) / len(city_markets) * 100
    print(f"  {city:25s} {n:4d} markets  YES wins {yes_rate:.0f}%")

yes_wins = sum(1 for m in temp_markets if m["yes_won"])
no_wins = sum(1 for m in temp_markets if not m["yes_won"])
print(f"\nOverall: YES won {yes_wins} ({yes_wins/(yes_wins+no_wins)*100:.0f}%), NO won {no_wins}")

# By month
from collections import defaultdict
monthly = defaultdict(int)
for m in temp_markets:
    if m["end_date"]:
        month = m["end_date"][:7]
        monthly[month] += 1
print("\nBy month:")
for month in sorted(monthly.keys()):
    print(f"  {month}: {monthly[month]} markets")

with open("/root/Poly_Weather/data/resolved_markets.json", "w") as f:
    json.dump(temp_markets, f, indent=2)
print(f"\nSaved {len(temp_markets)} markets")
