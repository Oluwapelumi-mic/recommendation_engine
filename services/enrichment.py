# services/enrichment.py
import json
import time
import os
from geopy.geocoders import Nominatim
from typing import List, Dict, Optional
from pathlib import Path

class TransactionEnricher:
    def __init__(self, cache_path: str = "data/poi_cache.json", user_agent: str = "banking_insight_ai", use_geopy: bool = True, sleep_sec: float = 1.0):
        self.cache_path = Path(cache_path)
        self.cache = {}
        self.use_geopy = use_geopy
        self.sleep_sec = sleep_sec

        # ensure cache folder
        if not self.cache_path.parent.exists():
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text())
            except Exception:
                self.cache = {}

        # geocoder (Nominatim). For production, replace with paid POI provider or offline db.
        if use_geopy:
            self.geolocator = Nominatim(user_agent=user_agent)
        else:
            self.geolocator = None

    def _cache_key(self, lat: float, lon: float, precision: int = 5) -> str:
        # round to reduce distinct keys (avoids caching near-duplicates)
        return f"{round(lat, precision)}_{round(lon, precision)}"

    def _save_cache(self):
        try:
            self.cache_path.write_text(json.dumps(self.cache))
        except Exception:
            pass

    def reverse_geocode(self, lat: float, lon: float) -> Dict[str, Optional[str]]:
        key = self._cache_key(lat, lon)
        if key in self.cache:
            return self.cache[key]

        result = {"address": None, "city": None, "poi_category": None}
        if not self.use_geopy or not self.geolocator:
            self.cache[key] = result
            self._save_cache()
            return result

        try:
            location = self.geolocator.reverse((lat, lon), exactly_one=True, language="en")
            if location and hasattr(location, "raw"):
                raw = location.raw.get("address", {})
                city = raw.get("city") or raw.get("town") or raw.get("village")
                poi_category = raw.get("amenity") or raw.get("shop") or raw.get("building") or raw.get("road")
                result = {
                    "address": location.address,
                    "city": city,
                    "poi_category": poi_category,
                }
        except Exception as e:
            # gracefully degrade
            result = {"address": None, "city": None, "poi_category": None}
        # respect rate-limits (Nominatim: 1 req/sec)
        time.sleep(self.sleep_sec)
        self.cache[key] = result
        self._save_cache()
        return result

    @staticmethod
    def infer_poi_from_merchant(merchant: str) -> Optional[str]:
        if not merchant:
            return None
        m = merchant.lower()
        # simple keyword mapping — expand as you find more merchants
        keywords = {
            "fuel_station": ["shell", "esso", "dino", "mobil", "filling station", "fuel", "gas"],
            "supermarket": ["shoprite", "sainsbury", "supermarket", "market", "store", "tesco"],
            "atm": ["atm", "withdrawal"],
            "housing": ["landlord", "rent", "estate"],
            "restaurant": ["restaurant", "grill", "cafe", "starbucks"],
            "transport": ["uber", "bolt", "taxi", "bus"],
        }
        for k, kw_list in keywords.items():
            for kw in kw_list:
                if kw in m:
                    return k
        return None

    def enrich_transactions(self, transactions: List[Dict]) -> List[Dict]:
        """
        Accepts a list of transaction dicts (each with 'transaction' nested).
        Returns same list with added fields inside transaction: address, city, poi_type.
        """
        enriched = []
        for tx in transactions:
            txn = tx.get("transaction", {})
            lat = None
            lon = None
            coords = txn.get("coordinates") or {}
            lat = coords.get("latitude")
            lon = coords.get("longitude")
            poi_type = None

            # 1) try merchant inference first (fast, no external call)
            merchant = txn.get("merchant", "") or txn.get("description", "")
            inferred = self.infer_poi_from_merchant(merchant)
            if inferred:
                poi_type = inferred

            # 2) if coordinates present, resolve via reverse geocode (cached)
            if lat is not None and lon is not None:
                geo_info = self.reverse_geocode(lat, lon)
                txn["address"] = geo_info.get("address")
                txn["city"] = geo_info.get("city")
                # prefer reverse-geocode category if available, otherwise merchant inference
                txn["poi_type"] = geo_info.get("poi_category") or poi_type
            else:
                # fallback: merchant-inferred only
                txn["address"] = None
                txn["city"] = None
                txn["poi_type"] = poi_type

            enriched.append(tx)
        return enriched
