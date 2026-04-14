"""Quick whale scan test on open positions."""
from strategy.whale_tracker import WhaleTracker
from data.trade_log import get_open_trades

wt = WhaleTracker()
trades = get_open_trades()
print(f"{len(trades)} open positions\n")

cids = list({t["condition_id"] for t in trades})
for cid in cids:
    analysis = wt.analyze_whale_activity(cid)
    q = [t["question"] for t in trades if t["condition_id"] == cid][0][:60]
    wc = analysis["whale_count"]
    wd = analysis["whale_direction"]
    wv = analysis["whale_volume"]
    cb = analysis["confidence_boost"]
    print(f"{q}")
    print(f"  whales={wc}  dir={wd:+.2f}  vol={wv:.0f}  boost={cb:+.003f}")
    for w in analysis["top_whales"][:3]:
        print(f"    {w['wallet']}  vol={w['total_volume']:.0f}  net={w['net_direction']:+.0f}")
    print()

print(f"Discovered {len(wt.whale_wallets)} whale wallets total")
wt._save_whale_wallets()
print("Saved to whale_wallets.json")
