# enrich_transactions.py
import json
import time
from geopy.geocoders import Nominatim

# --------------------------
# Load transactions
# --------------------------
with open("mock_transactions.json", "r") as f:
    transactions = json.load(f)

# --------------------------
# Setup geocoder
# --------------------------
geolocator = Nominatim(user_agent="banking_insight_ai")

def reverse_geocode(lat, lon):
    """
    Use Nominatim to get human-readable location.
    Returns: dict with address, city, poi_category
    """
    try:
        location = geolocator.reverse((lat, lon), exactly_one=True, language="en")
        if location is None:
            return {"address": None, "city": None, "poi_category": None}

        raw = location.raw.get("address", {})
        # City or town
        city = raw.get("city") or raw.get("town") or raw.get("village")
        # Street / POI
        poi_category = (
            raw.get("amenity")
            or raw.get("shop")
            or raw.get("building")
            or raw.get("road")
        )
        return {
            "address": location.address,
            "city": city,
            "poi_category": poi_category,
        }
    except Exception as e:
        print(f"⚠️ Error geocoding {lat}, {lon}: {e}")
        return {"address": None, "city": None, "poi_category": None}


# --------------------------
# Enrich each transaction
# --------------------------
for tx in transactions:
    coords = tx["transaction"].get("coordinates")
    if coords and coords.get("latitude") and coords.get("longitude"):
        lat, lon = coords["latitude"], coords["longitude"]
        geo_info = reverse_geocode(lat, lon)

        # Attach enriched info
        tx["transaction"]["address"] = geo_info["address"]
        tx["transaction"]["city"] = geo_info["city"]
        tx["transaction"]["poi_category"] = geo_info["poi_category"]

        print(f"✅ Enriched tx {tx['transaction']['transaction_id']} with {geo_info['poi_category']}")
        time.sleep(1)  # respect Nominatim rate limit (1 req/sec)

# --------------------------
# Save enriched transactions
# --------------------------
with open("transactions_enriched.json", "w") as f:
    json.dump(transactions, f, indent=4)

print("🎉 Enrichment complete. Saved to transactions_enriched.json")

