"""
MLB Ladder Engine — Strikeout buckets (reuses your weather ladder logic)
"""

def select_best_k_buckets(ladder_markets: list[dict], ladder_probs: dict, max_legs: int = 3, min_edge: float = 0.035):
    candidates = []
    for m in ladder_markets:
        outcome = m.get("outcome") or m.get("name", "")
        cid = m.get("condition_id")
        model_p = ladder_probs.get(cid, 0.0)
        price = m.get("yes_price", 0.0)

        if not (0.05 <= price <= 0.25):
            continue
        edge = model_p - price
        if edge < min_edge:
            continue

        candidates.append({
            "market": m,
            "model_prob": model_p,
            "market_price": price,
            "edge": edge,
        })

    candidates.sort(key=lambda x: x["edge"], reverse=True)
    return candidates[:max_legs]
