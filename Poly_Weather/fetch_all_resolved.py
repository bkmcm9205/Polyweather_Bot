#!/usr/bin/env python3
"""
Comprehensive fetcher for ALL resolved Polymarket weather markets.
Paginates through the full dataset (~25,000+ markets) via tag_id=84.
Uses multiple passes with different orderings to catch edge cases.
Deduplicates by conditionId.
"""

import requests
import json
import time
import os
import sys
from datetime import datetime
from collections import defaultdict

API_URL = "https://gamma-api.polymarket.com/markets"
TAG_ID = 84
BATCH_SIZE = 100
OUTPUT_FILE = "/root/Poly_Weather/data/resolved_markets_full.json"
MAX_RETRIES = 5
RETRY_DELAY = 2.0  # seconds
RATE_LIMIT_DELAY = 0.3  # seconds between requests

def fetch_page(params, retries=MAX_RETRIES):
    """Fetch a single page with retry logic."""
    for attempt in range(retries):
        try:
            r = requests.get(API_URL, params=params, timeout=30)
            if r.status_code == 429:
                wait = RETRY_DELAY * (2 ** attempt)
                print(f"  Rate limited, waiting {wait:.1f}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            if attempt < retries - 1:
                wait = RETRY_DELAY * (2 ** attempt)
                print(f"  Error: {e}, retrying in {wait:.1f}s...")
                time.sleep(wait)
            else:
                print(f"  FAILED after {retries} attempts: {e}")
                return []
    return []

def fetch_pass(order_field, ascending, label):
    """Fetch all markets with given ordering."""
    markets = {}
    offset = 0
    empty_count = 0
    
    print(f"\n{'='*60}")
    print(f"Pass: {label} (order={order_field}, asc={ascending})")
    print(f"{'='*60}")
    
    while True:
        params = {
            "tag_id": TAG_ID,
            "closed": "true",
            "limit": BATCH_SIZE,
            "offset": offset,
        }
        if order_field:
            params["order"] = order_field
            params["ascending"] = ascending
        
        data = fetch_page(params)
        
        if not data:
            empty_count += 1
            if empty_count >= 3:
                # Three consecutive empty pages, we're done
                break
            offset += BATCH_SIZE
            continue
        
        empty_count = 0
        new_count = 0
        for m in data:
            cid = m.get("conditionId", "")
            if cid and cid not in markets:
                markets[cid] = m
                new_count += 1
        
        if offset % 2000 == 0 or len(data) < BATCH_SIZE:
            print(f"  offset={offset}: got {len(data)}, new={new_count}, total unique={len(markets)}")
        
        if len(data) < BATCH_SIZE:
            print(f"  End of data at offset={offset} (partial page: {len(data)})")
            break
        
        offset += BATCH_SIZE
        time.sleep(RATE_LIMIT_DELAY)
    
    print(f"  Pass complete: {len(markets)} unique markets")
    return markets

def analyze_markets(markets):
    """Analyze the fetched markets."""
    print(f"\n{'='*60}")
    print("ANALYSIS")
    print(f"{'='*60}")
    
    print(f"\nTotal unique markets: {len(markets)}")
    
    # Date range
    dates = []
    for m in markets.values():
        end_date = m.get("endDate", "")
        if end_date:
            try:
                dt = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
                dates.append(dt)
            except:
                pass
    
    if dates:
        dates.sort()
        print(f"Date range: {dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')}")
        
        # Distribution by month
        month_counts = defaultdict(int)
        for dt in dates:
            month_counts[dt.strftime("%Y-%m")] += 1
        print(f"\nMarkets by month:")
        for month in sorted(month_counts.keys()):
            bar = "#" * (month_counts[month] // 50)
            print(f"  {month}: {month_counts[month]:>5} {bar}")
    
    no_date_count = sum(1 for m in markets.values() if not m.get("endDate"))
    if no_date_count:
        print(f"\nMarkets with no endDate: {no_date_count}")
    
    # Extract cities from questions
    cities = set()
    city_counts = defaultdict(int)
    temp_markets = 0
    hurricane_markets = 0
    other_markets = 0
    
    for m in markets.values():
        q = m.get("question", "")
        if "temperature" in q.lower() or "highest temp" in q.lower():
            temp_markets += 1
            # Extract city name: "Will the highest temperature in X be..."
            if " in " in q:
                after_in = q.split(" in ", 1)[1]
                # City is between "in" and "be"
                if " be " in after_in:
                    city = after_in.split(" be ")[0].strip()
                    cities.add(city)
                    city_counts[city] += 1
        elif "hurricane" in q.lower() or "storm" in q.lower():
            hurricane_markets += 1
        else:
            other_markets += 1
    
    print(f"\nMarket types:")
    print(f"  Temperature: {temp_markets}")
    print(f"  Hurricane/Storm: {hurricane_markets}")
    print(f"  Other: {other_markets}")
    
    print(f"\nUnique cities: {len(cities)}")
    print(f"\nTop 20 cities by market count:")
    for city, count in sorted(city_counts.items(), key=lambda x: -x[1])[:20]:
        print(f"  {city}: {count}")
    
    print(f"\nAll cities:")
    for city in sorted(cities):
        print(f"  {city}")
    
    # Volume stats
    volumes = []
    for m in markets.values():
        v = m.get("volumeNum", m.get("volume", 0))
        try:
            volumes.append(float(v))
        except:
            pass
    
    if volumes:
        volumes.sort(reverse=True)
        total_vol = sum(volumes)
        print(f"\nVolume stats:")
        print(f"  Total volume: ${total_vol:,.2f}")
        print(f"  Avg volume: ${total_vol/len(volumes):,.2f}")
        print(f"  Median volume: ${volumes[len(volumes)//2]:,.2f}")
        print(f"  Top 10 volume: ${sum(volumes[:10]):,.2f}")

def main():
    all_markets = {}
    
    print(f"Starting comprehensive weather market fetch at {datetime.now()}")
    print(f"API: {API_URL}")
    print(f"Tag ID: {TAG_ID}")
    
    # Pass 1: Default ordering (most common)
    pass1 = fetch_pass("", "true", "Default ordering")
    all_markets.update(pass1)
    print(f"\nCumulative unique: {len(all_markets)}")
    
    # Pass 2: Order by endDate ascending (catches oldest first)
    pass2 = fetch_pass("endDate", "true", "endDate ascending")
    new_from_pass2 = sum(1 for cid in pass2 if cid not in all_markets)
    all_markets.update(pass2)
    print(f"New from pass 2: {new_from_pass2}")
    print(f"Cumulative unique: {len(all_markets)}")
    
    # Pass 3: Order by startDate ascending
    pass3 = fetch_pass("startDate", "true", "startDate ascending")
    new_from_pass3 = sum(1 for cid in pass3 if cid not in all_markets)
    all_markets.update(pass3)
    print(f"New from pass 3: {new_from_pass3}")
    print(f"Cumulative unique: {len(all_markets)}")
    
    # Pass 4: Order by id ascending (database order)
    pass4 = fetch_pass("id", "true", "ID ascending")
    new_from_pass4 = sum(1 for cid in pass4 if cid not in all_markets)
    all_markets.update(pass4)
    print(f"New from pass 4: {new_from_pass4}")
    print(f"Cumulative unique: {len(all_markets)}")
    
    # Analyze
    analyze_markets(all_markets)
    
    # Save
    markets_list = list(all_markets.values())
    
    # Sort by endDate for easy browsing
    def sort_key(m):
        ed = m.get("endDate", "")
        return ed if ed else "9999"
    markets_list.sort(key=sort_key)
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(markets_list, f, indent=2)
    
    file_size = os.path.getsize(OUTPUT_FILE)
    print(f"\nSaved {len(markets_list)} markets to {OUTPUT_FILE}")
    print(f"File size: {file_size / (1024*1024):.1f} MB")
    print(f"\nCompleted at {datetime.now()}")

if __name__ == "__main__":
    main()
