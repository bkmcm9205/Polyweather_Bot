"""
Calibration Tracker — Records forecast vs. actual on every resolved trade.
Feeds bias correction table and city weights over time.

On each resolution:
  1. Records what the model forecasted (NWS high, ensemble mean, sigma)
  2. Records the actual outcome (from resolution source)
  3. Computes forecast error (actual - forecast)
  4. Aggregates by (city, month, lead_days) for bias table tuning
  5. Tracks NWS vs Open-Meteo accuracy per city for weight tuning
"""
import json
import os
import logging
import sqlite3
from datetime import datetime, timezone
from collections import defaultdict

logger = logging.getLogger(__name__)

CALIBRATION_DB = "/root/Poly_Weather/data/calibration.db"


def init_calibration_db():
    """Create calibration tables if they don't exist."""
    conn = sqlite3.connect(CALIBRATION_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS forecast_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER,
            condition_id TEXT,
            city TEXT,
            target_date TEXT,
            lead_days INTEGER,
            month INTEGER,
            nws_high REAL,
            ensemble_mean REAL,
            ensemble_sigma REAL,
            ensemble_count INTEGER,
            weighted_mu REAL,
            threshold REAL,
            direction TEXT,
            model_probability REAL,
            market_price REAL,
            actual_value REAL,
            outcome TEXT,
            forecast_error REAL,
            nws_error REAL,
            ensemble_error REAL,
            pnl REAL,
            resolved_at TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS city_accuracy (
            city TEXT,
            month INTEGER,
            source TEXT,
            n_samples INTEGER DEFAULT 0,
            mean_error REAL DEFAULT 0,
            mean_abs_error REAL DEFAULT 0,
            rmse REAL DEFAULT 0,
            updated_at TEXT,
            PRIMARY KEY (city, month, source)
        )
    """)
    conn.commit()
    conn.close()


def record_resolution(trade: dict, forecast_details: dict, actual_value: float, pnl: float):
    """Record a resolved trade with forecast vs. actual data.

    Args:
        trade: trade dict from DB (id, condition_id, question, price, etc.)
        forecast_details: the 'details' JSON from the signal (has nws_high, ensemble_mean, etc.)
        actual_value: the actual temperature/measurement from resolution source
        pnl: profit/loss on this trade
    """
    try:
        init_calibration_db()
        conn = sqlite3.connect(CALIBRATION_DB)

        city = forecast_details.get("location", "")
        target_date = forecast_details.get("target_date", "")
        lead_days = forecast_details.get("days_to_resolution", 0)
        month = int(target_date.split("-")[1]) if target_date and "-" in target_date else 0
        nws_high = forecast_details.get("nws_high")
        ensemble_mean = forecast_details.get("ensemble_mean")
        ensemble_sigma = forecast_details.get("ensemble_std", 0)
        ensemble_count = forecast_details.get("ensemble_count", 0)
        weighted_mu = ensemble_mean  # best estimate at time of trade
        threshold = forecast_details.get("threshold", 0)
        direction = trade.get("direction", "YES")
        model_prob = trade.get("model_probability", 0)
        market_price = trade.get("price", 0)

        # Compute errors
        forecast_error = None
        nws_error = None
        ensemble_error = None

        if actual_value is not None:
            if weighted_mu is not None:
                forecast_error = actual_value - weighted_mu
            if nws_high is not None:
                nws_error = actual_value - nws_high
            if ensemble_mean is not None:
                ensemble_error = actual_value - ensemble_mean

        # Did the trade outcome match prediction?
        above = forecast_details.get("above", True)
        if actual_value is not None and threshold:
            if above:
                outcome = "WIN" if (actual_value > threshold and direction == "YES") or \
                                   (actual_value <= threshold and direction == "NO") else "LOSS"
            else:
                outcome = "WIN" if (actual_value < threshold and direction == "YES") or \
                                   (actual_value >= threshold and direction == "NO") else "LOSS"
        else:
            outcome = "WIN" if pnl > 0 else "LOSS"

        conn.execute("""
            INSERT INTO forecast_records
            (trade_id, condition_id, city, target_date, lead_days, month,
             nws_high, ensemble_mean, ensemble_sigma, ensemble_count, weighted_mu,
             threshold, direction, model_probability, market_price,
             actual_value, outcome, forecast_error, nws_error, ensemble_error,
             pnl, resolved_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            trade.get("id"), trade.get("condition_id"), city, target_date, lead_days, month,
            nws_high, ensemble_mean, ensemble_sigma, ensemble_count, weighted_mu,
            threshold, direction, model_prob, market_price,
            actual_value, outcome, forecast_error, nws_error, ensemble_error,
            pnl, datetime.now(timezone.utc).isoformat(),
        ))
        conn.commit()

        # Update city accuracy aggregates
        if city and month:
            _update_city_accuracy(conn, city, month, nws_error, ensemble_error)

        conn.close()

        logger.info(
            f"Calibration: {city} {target_date} lead={lead_days}d "
            f"forecast={weighted_mu:.1f} actual={actual_value:.1f} "
            f"err={forecast_error:+.1f} {outcome} pnl=${pnl:+.2f}"
        )

    except Exception as e:
        logger.error(f"Calibration record failed: {e}")


def _update_city_accuracy(conn, city: str, month: int, nws_error: float, ensemble_error: float):
    """Update rolling accuracy stats for NWS and Open-Meteo per city."""
    now = datetime.now(timezone.utc).isoformat()

    for source, error in [("nws", nws_error), ("openmeteo", ensemble_error)]:
        if error is None:
            continue
        row = conn.execute(
            "SELECT n_samples, mean_error, mean_abs_error, rmse FROM city_accuracy WHERE city=? AND month=? AND source=?",
            (city.lower(), month, source)
        ).fetchone()

        if row:
            n, me, mae, rmse = row
            n_new = n + 1
            # Running averages
            me_new = me + (error - me) / n_new
            mae_new = mae + (abs(error) - mae) / n_new
            rmse_new = ((rmse**2 * n + error**2) / n_new) ** 0.5
            conn.execute(
                "UPDATE city_accuracy SET n_samples=?, mean_error=?, mean_abs_error=?, rmse=?, updated_at=? WHERE city=? AND month=? AND source=?",
                (n_new, me_new, mae_new, rmse_new, now, city.lower(), month, source)
            )
        else:
            conn.execute(
                "INSERT INTO city_accuracy (city, month, source, n_samples, mean_error, mean_abs_error, rmse, updated_at) VALUES (?, ?, ?, 1, ?, ?, ?, ?)",
                (city.lower(), month, source, error, abs(error), abs(error), now)
            )
    conn.commit()


def get_bias_recommendations() -> dict:
    """Analyze accumulated data and suggest bias corrections.

    Returns dict of {(city, month, lead_days): recommended_bias}
    """
    try:
        conn = sqlite3.connect(CALIBRATION_DB)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT city, month, lead_days,
                   COUNT(*) as n,
                   AVG(forecast_error) as mean_error,
                   AVG(ABS(forecast_error)) as mae,
                   AVG(nws_error) as nws_bias,
                   AVG(ensemble_error) as ensemble_bias
            FROM forecast_records
            WHERE forecast_error IS NOT NULL
            GROUP BY city, month, lead_days
            HAVING COUNT(*) >= 5
            ORDER BY ABS(AVG(forecast_error)) DESC
        """).fetchall()
        conn.close()

        recommendations = {}
        for r in rows:
            key = (r["city"], r["month"], r["lead_days"])
            recommendations[key] = {
                "n_samples": r["n"],
                "mean_error": round(r["mean_error"], 2),
                "mae": round(r["mae"], 2),
                "recommended_bias": round(r["mean_error"], 1),
                "nws_bias": round(r["nws_bias"], 2) if r["nws_bias"] else None,
                "ensemble_bias": round(r["ensemble_bias"], 2) if r["ensemble_bias"] else None,
            }
        return recommendations

    except Exception:
        return {}


def get_weight_recommendations() -> dict:
    """Suggest NWS vs Open-Meteo weights per city based on accuracy data.

    Returns dict of {city: {"nws": weight, "openmeteo": weight}}
    """
    try:
        conn = sqlite3.connect(CALIBRATION_DB)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT city, source, AVG(mean_abs_error) as avg_mae, SUM(n_samples) as total_n
            FROM city_accuracy
            WHERE n_samples >= 3
            GROUP BY city, source
        """).fetchall()
        conn.close()

        city_data = defaultdict(dict)
        for r in rows:
            city_data[r["city"]][r["source"]] = {
                "mae": r["avg_mae"],
                "n": r["total_n"],
            }

        recommendations = {}
        for city, sources in city_data.items():
            if "nws" in sources and "openmeteo" in sources:
                nws_mae = sources["nws"]["mae"]
                om_mae = sources["openmeteo"]["mae"]
                total_mae = nws_mae + om_mae
                if total_mae > 0:
                    # Inverse MAE weighting: lower error = higher weight
                    nws_w = om_mae / total_mae
                    om_w = nws_mae / total_mae
                    recommendations[city] = {
                        "nws": round(nws_w, 2),
                        "openmeteo": round(om_w, 2),
                        "nws_mae": round(nws_mae, 2),
                        "om_mae": round(om_mae, 2),
                    }
        return recommendations

    except Exception:
        return {}


def get_calibration_summary() -> str:
    """Human-readable summary of calibration data."""
    try:
        conn = sqlite3.connect(CALIBRATION_DB)
        conn.row_factory = sqlite3.Row

        total = conn.execute("SELECT COUNT(*) as n FROM forecast_records").fetchone()["n"]
        if total == 0:
            conn.close()
            return "No calibration data yet. Trades need to resolve first."

        stats = conn.execute("""
            SELECT
                COUNT(*) as n,
                SUM(CASE WHEN outcome='WIN' THEN 1 ELSE 0 END) as wins,
                AVG(forecast_error) as avg_error,
                AVG(ABS(forecast_error)) as mae,
                SUM(pnl) as total_pnl
            FROM forecast_records
        """).fetchone()

        city_stats = conn.execute("""
            SELECT city, COUNT(*) as n,
                   AVG(forecast_error) as bias,
                   AVG(ABS(forecast_error)) as mae
            FROM forecast_records
            WHERE forecast_error IS NOT NULL
            GROUP BY city
            ORDER BY COUNT(*) DESC
            LIMIT 10
        """).fetchall()

        conn.close()

        lines = [
            f"=== Calibration Summary ({total} resolved trades) ===",
            f"Win rate: {stats['wins']}/{stats['n']} ({stats['wins']/stats['n']*100:.0f}%)",
            f"Avg forecast error: {stats['avg_error']:+.1f}°F",
            f"Mean absolute error: {stats['mae']:.1f}°F",
            f"Total P&L: ${stats['total_pnl']:+.2f}",
            "",
            "Top cities:",
        ]
        for c in city_stats:
            lines.append(f"  {c['city']:15s}  n={c['n']:3d}  bias={c['bias']:+.1f}  MAE={c['mae']:.1f}")

        return "\n".join(lines)

    except Exception as e:
        return f"Calibration error: {e}"
