"""
OpenMeteoClient v3 — Production 24/7 Optimized
Disk-persisted daily counter, stale cache fallback, progressive 429 backoff.
"""
import time
import json
import os
import logging
import requests
from datetime import date
from threading import Lock
from config import settings

logger = logging.getLogger(__name__)


class OpenMeteoClient:
    _cache: dict = {}
    _CACHE_TTL: float = settings.OPEN_METEO_CACHE_TTL_SECONDS
    _last_request_time: float = 0
    _daily_request_count: int = 0
    _counter_date: str = ""
    _rate_limited_until: float = 0
    _429_count_today: int = 0
    _counter_loaded: bool = False
    _lock = Lock()

    _DISK_CACHE_DIR = "/root/Poly_Weather/cache"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "PolyWeatherBot/3.0 (+https://github.com/bkmcm9205)",
            "Accept": "application/json",
        })

    def _load_daily_counter(self):
        """Load daily request counter from disk (survives restarts)."""
        counter_path = os.path.join(self._DISK_CACHE_DIR, ".daily_count")
        try:
            os.makedirs(self._DISK_CACHE_DIR, exist_ok=True)
            if os.path.exists(counter_path):
                with open(counter_path, "r") as f:
                    data = json.load(f)
                if data.get("date") == date.today().isoformat():
                    return data.get("count", 0), data.get("n429", 0), data.get("backoff_until", 0)
        except Exception:
            pass
        return 0, 0, 0

    def _save_daily_counter(self):
        """Persist daily counter to disk."""
        counter_path = os.path.join(self._DISK_CACHE_DIR, ".daily_count")
        try:
            os.makedirs(self._DISK_CACHE_DIR, exist_ok=True)
            with open(counter_path, "w") as f:
                json.dump({
                    "date": OpenMeteoClient._counter_date,
                    "count": OpenMeteoClient._daily_request_count,
                    "n429": OpenMeteoClient._429_count_today,
                    "backoff_until": OpenMeteoClient._rate_limited_until,
                }, f)
        except Exception:
            pass

    def _rate_limit(self) -> bool:
        """Thread-safe rate limiting with disk-persisted daily counter."""
        sleep_time = 0.0
        with self._lock:
            now = time.time()
            today = date.today().isoformat()

            # STEP 1: On first call after process start, load state from disk
            if not OpenMeteoClient._counter_loaded:
                count, n429, backoff_until = self._load_daily_counter()
                OpenMeteoClient._daily_request_count = count
                OpenMeteoClient._429_count_today = n429
                OpenMeteoClient._counter_date = today
                OpenMeteoClient._counter_loaded = True
                # Restore backoff timer so restarts don't hammer the API
                if backoff_until > now:
                    OpenMeteoClient._rate_limited_until = backoff_until
                    remaining = int(backoff_until - now)
                    logger.info(f"Restored 429 backoff from disk: {remaining}s remaining ({n429} 429s today)")
                elif count > 0:
                    logger.info(f"Restored daily counter from disk: {count} requests, {n429} 429s")
            elif today != OpenMeteoClient._counter_date:
                # New day while running — reset everything
                OpenMeteoClient._daily_request_count = 0
                OpenMeteoClient._429_count_today = 0
                OpenMeteoClient._rate_limited_until = 0
                OpenMeteoClient._counter_date = today

            # STEP 2: Check backoff (AFTER loading from disk)
            if now < OpenMeteoClient._rate_limited_until:
                return False

            if OpenMeteoClient._daily_request_count >= settings.OPEN_METEO_DAILY_LIMIT:
                logger.warning("Open-Meteo daily limit reached — skipping")
                return False

            elapsed = now - OpenMeteoClient._last_request_time
            if elapsed < settings.OPEN_METEO_RATE_LIMIT_SECONDS:
                sleep_time = settings.OPEN_METEO_RATE_LIMIT_SECONDS - elapsed

            OpenMeteoClient._last_request_time = now + sleep_time
            OpenMeteoClient._daily_request_count += 1

        if sleep_time > 0:
            time.sleep(sleep_time)

        self._save_daily_counter()
        return True

    def _handle_429(self):
        """Progressive backoff: 5min, then 30min, then 2hr."""
        with self._lock:
            OpenMeteoClient._429_count_today += 1
            n = OpenMeteoClient._429_count_today
            if n <= 2:
                wait = 300    # 5 minutes
            elif n <= 5:
                wait = 1800   # 30 minutes
            else:
                wait = 7200   # 2 hours
            OpenMeteoClient._rate_limited_until = time.time() + wait
            logger.warning(f"Open-Meteo 429 #{n} today — backing off {wait // 60} minutes")
        self._save_daily_counter()

    def _check_cache(self, key: str, allow_stale: bool = False) -> dict | None:
        stale_ttl = getattr(settings, "OPEN_METEO_STALE_TTL_SECONDS", 86400)
        # Memory cache first
        if key in OpenMeteoClient._cache:
            cached_time, data = OpenMeteoClient._cache[key]
            if time.time() - cached_time < self._CACHE_TTL:
                return data
            # Stale in memory — check if caller allows
            if allow_stale and time.time() - cached_time < stale_ttl:
                logger.info(f"Using stale memory cache for {key}")
                return data
        # Disk cache fallback
        try:
            os.makedirs(self._DISK_CACHE_DIR, exist_ok=True)
            fpath = os.path.join(self._DISK_CACHE_DIR, key + ".json")
            if os.path.exists(fpath):
                mtime = os.path.getmtime(fpath)
                age = time.time() - mtime
                if age < self._CACHE_TTL:
                    with open(fpath, "r") as f:
                        data = json.load(f)
                    OpenMeteoClient._cache[key] = (mtime, data)
                    return data
                elif age < stale_ttl and allow_stale:
                    with open(fpath, "r") as f:
                        data = json.load(f)
                    logger.info(f"Using stale disk cache for {key} (age {age / 3600:.1f}h)")
                    return data
                elif age >= stale_ttl:
                    os.remove(fpath)
        except Exception:
            pass
        return None

    def _set_cache(self, key: str, data: dict):
        OpenMeteoClient._cache[key] = (time.time(), data)
        try:
            os.makedirs(self._DISK_CACHE_DIR, exist_ok=True)
            fpath = os.path.join(self._DISK_CACHE_DIR, key + ".json")
            with open(fpath, "w") as f:
                json.dump(data, f)
        except Exception:
            pass

    def get_temperature_ensemble(self, lat: float, lon: float, days: int = 7) -> dict:
        cache_key = f"temp_ens_{lat:.4f}_{lon:.4f}"
        if (cached := self._check_cache(cache_key)) is not None:
            return cached

        if not self._rate_limit():
            # Try stale cache before giving up
            stale = self._check_cache(cache_key, allow_stale=True)
            return stale if stale else {}

        try:
            resp = self.session.get(
                "https://ensemble-api.open-meteo.com/v1/ensemble",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "temperature_2m_max,temperature_2m_min",
                    "temperature_unit": "fahrenheit",
                    "forecast_days": min(days, 7),
                    "models": "icon_seamless,gfs_seamless,ecmwf_ifs025",
                },
                timeout=15,
            )

            if resp.status_code == 429:
                self._handle_429()
                stale = self._check_cache(cache_key, allow_stale=True)
                return stale if stale else {}
            resp.raise_for_status()
            data = resp.json()
            self._set_cache(cache_key, data)
            return data

        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                self._handle_429()
            else:
                logger.error(f"Open-Meteo HTTP error: {e}")
            stale = self._check_cache(cache_key, allow_stale=True)
            return stale if stale else {}
        except Exception as e:
            logger.error(f"Open-Meteo temp ensemble error: {e}")
            stale = self._check_cache(cache_key, allow_stale=True)
            return stale if stale else {}

    def get_precipitation_ensemble(self, lat: float, lon: float, days: int = 7) -> dict:
        cache_key = f"precip_ens_{lat:.4f}_{lon:.4f}"
        if (cached := self._check_cache(cache_key)) is not None:
            return cached

        if not self._rate_limit():
            stale = self._check_cache(cache_key, allow_stale=True)
            return stale if stale else {}

        try:
            resp = self.session.get(
                "https://ensemble-api.open-meteo.com/v1/ensemble",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "precipitation_sum,snowfall_sum",
                    "precipitation_unit": "inch",
                    "forecast_days": min(days, 7),
                    "models": "icon_seamless,gfs_seamless,ecmwf_ifs025",
                },
                timeout=15,
            )

            if resp.status_code == 429:
                self._handle_429()
                stale = self._check_cache(cache_key, allow_stale=True)
                return stale if stale else {}
            resp.raise_for_status()
            data = resp.json()
            self._set_cache(cache_key, data)
            return data

        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                self._handle_429()
            else:
                logger.error(f"Open-Meteo precip HTTP error: {e}")
            stale = self._check_cache(cache_key, allow_stale=True)
            return stale if stale else {}
        except Exception as e:
            logger.error(f"Open-Meteo precip ensemble error: {e}")
            stale = self._check_cache(cache_key, allow_stale=True)
            return stale if stale else {}

    def extract_ensemble_members(self, data: dict, variable: str, day_index: int = 0) -> list[float]:
        """Robust extraction for real Open-Meteo ensemble format."""
        daily = data.get("daily", {})
        if not daily:
            return []

        members = []
        for key, values in daily.items():
            if not key.startswith(variable) or "member" not in key:
                continue
            if isinstance(values, list) and day_index < len(values):
                val = values[day_index]
                if val is not None:
                    members.append(float(val))

        # Fallback to mean if no members found
        if not members:
            for key, values in daily.items():
                if key.startswith(variable) and isinstance(values, list) and day_index < len(values):
                    val = values[day_index]
                    if val is not None:
                        members.append(float(val))

        return members
