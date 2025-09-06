import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests


DEFAULT_CITY = "Dumaguete City, Philippines"
GOOGLE_PLACES_BASE = "https://maps.googleapis.com/maps/api/place"
NOMINATIM_SEARCH = "https://nominatim.openstreetmap.org/search"
OVERPASS_API = "https://overpass-api.de/api/interpreter"


def log(msg: str) -> None:
    print(msg, file=sys.stderr)


def backoff_sleep(attempt: int) -> None:
    time.sleep(min(60, (2 ** attempt)))


def chunked(iterable: List[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(iterable), size):
        yield iterable[i : i + size]


def ensure_output_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def write_outputs(df: pd.DataFrame, out_dir: str, base_name: str, formats: List[str]) -> List[str]:
    ensure_output_dir(out_dir)
    materialized_paths: List[str] = []
    if "csv" in formats:
        csv_path = os.path.join(out_dir, f"{base_name}.csv")
        df.to_csv(csv_path, index=False, quoting=csv.QUOTE_MINIMAL)
        materialized_paths.append(csv_path)
    if "parquet" in formats:
        pq_path = os.path.join(out_dir, f"{base_name}.parquet")
        # Use pyarrow if available, otherwise pandas fallback
        df.to_parquet(pq_path, index=False)
        materialized_paths.append(pq_path)
    return materialized_paths


# -----------------------------
# Google provider
# -----------------------------


def geocode_viewport_google(api_key: str, city: str) -> Optional[Dict[str, Any]]:
    url = f"{GOOGLE_PLACES_BASE}/textsearch/json"
    params = {"query": city, "key": api_key}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    if not data.get("results"):
        return None
    # Use geometry viewport if available, else bounds around first result
    geom = data["results"][0].get("geometry", {})
    viewport = geom.get("viewport")
    if viewport:
        return viewport
    loc = geom.get("location")
    if loc:
        lat = loc["lat"]
        lng = loc["lng"]
        delta = 0.05
        return {
            "northeast": {"lat": lat + delta, "lng": lng + delta},
            "southwest": {"lat": lat - delta, "lng": lng - delta},
        }
    return None


def grid_viewport(viewport: Dict[str, Any], splits: int = 3) -> List[Tuple[float, float]]:
    ne = viewport["northeast"]
    sw = viewport["southwest"]
    lat_min, lat_max = sw["lat"], ne["lat"]
    lng_min, lng_max = sw["lng"], ne["lng"]
    points: List[Tuple[float, float]] = []
    for i in range(splits):
        for j in range(splits):
            lat = lat_min + (i + 0.5) * (lat_max - lat_min) / splits
            lng = lng_min + (j + 0.5) * (lng_max - lng_min) / splits
            points.append((lat, lng))
    return points


def google_text_search_nearby(api_key: str, keyword: str, location: Tuple[float, float], radius_m: int = 1500) -> List[Dict[str, Any]]:
    url = f"{GOOGLE_PLACES_BASE}/nearbysearch/json"
    lat, lng = location
    params = {
        "keyword": keyword,
        "location": f"{lat},{lng}",
        "radius": radius_m,
        "type": "cafe",
        "key": api_key,
    }
    results: List[Dict[str, Any]] = []
    token: Optional[str] = None
    attempt = 0
    while True:
        if token:
            params["pagetoken"] = token
            # Per Google spec, wait a bit for token to become valid
            time.sleep(2)
        r = requests.get(url, params=params, timeout=20)
        if r.status_code >= 500:
            attempt += 1
            backoff_sleep(attempt)
            continue
        r.raise_for_status()
        data = r.json()
        status = data.get("status")
        if status in {"OVER_QUERY_LIMIT", "RESOURCE_EXHAUSTED"}:
            attempt += 1
            backoff_sleep(attempt)
            continue
        if status not in {"OK", "ZERO_RESULTS"}:
            log(f"Google nearbysearch status: {status}")
        results.extend(data.get("results", []))
        token = data.get("next_page_token")
        if not token:
            break
    return results


def google_place_details_batch(api_key: str, place_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    details_url = f"{GOOGLE_PLACES_BASE}/details/json"
    fields = (
        "place_id,name,formatted_address,geometry/location,types,price_level,rating,user_ratings_total,"
        "opening_hours/weekday_text,opening_hours/open_now,website,formatted_phone_number,"
        "delivery,takeout,dine_in"
    )
    result: Dict[str, Dict[str, Any]] = {}
    attempt = 0
    for pid in place_ids:
        params = {"place_id": pid, "fields": fields, "key": api_key}
        while True:
            r = requests.get(details_url, params=params, timeout=20)
            if r.status_code >= 500:
                attempt += 1
                backoff_sleep(attempt)
                continue
            r.raise_for_status()
            data = r.json()
            status = data.get("status")
            if status in {"OVER_QUERY_LIMIT", "RESOURCE_EXHAUSTED"}:
                attempt += 1
                backoff_sleep(attempt)
                continue
            if status == "OK":
                result[pid] = data.get("result", {})
            else:
                log(f"Details fetch status for {pid}: {status}")
            break
    return result


def normalize_google_results(details_map: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for pid, d in details_map.items():
        location = (d.get("geometry") or {}).get("location") or {}
        opening_text = (d.get("opening_hours") or {}).get("weekday_text") or []
        # Normalize weekday_text into per-day columns if possible
        day_map: Dict[str, str] = {}
        for line in opening_text:
            # Example: "Monday: 8:00 AM – 5:00 PM"
            if ":" in line:
                day, hours = line.split(":", 1)
                key = day.strip().lower()[:3]  # mon, tue, ...
                day_map[key] = hours.strip()
        rows.append(
            {
                "provider": "google",
                "place_id": pid,
                "name": d.get("name"),
                "formatted_address": d.get("formatted_address"),
                "latitude": location.get("lat"),
                "longitude": location.get("lng"),
                "types": ",".join(d.get("types", []) or []),
                "price_level": d.get("price_level"),
                "rating": d.get("rating"),
                "user_ratings_total": d.get("user_ratings_total"),
                "website": d.get("website"),
                "phone": d.get("formatted_phone_number"),
                "opening_hours_text": " | ".join(opening_text),
                "mon_hours": day_map.get("mon"),
                "tue_hours": day_map.get("tue"),
                "wed_hours": day_map.get("wed"),
                "thu_hours": day_map.get("thu"),
                "fri_hours": day_map.get("fri"),
                "sat_hours": day_map.get("sat"),
                "sun_hours": day_map.get("sun"),
                "delivery": d.get("delivery"),
                "takeout": d.get("takeout"),
                "dine_in": d.get("dine_in"),
            }
        )
    df = pd.DataFrame(rows)
    return df


def build_google_dataset(api_key: str, city: str, grid_splits: int = 3) -> pd.DataFrame:
    viewport = geocode_viewport_google(api_key, city)
    if not viewport:
        raise RuntimeError("Failed to get viewport for city from Google.")
    points = grid_viewport(viewport, splits=grid_splits)
    all_results: List[Dict[str, Any]] = []
    seen_place_ids: set = set()
    for lat, lng in points:
        results = google_text_search_nearby(api_key, keyword="cafe", location=(lat, lng), radius_m=1500)
        for r in results:
            pid = r.get("place_id")
            if pid and pid not in seen_place_ids:
                seen_place_ids.add(pid)
                all_results.append(r)
        log(f"Accumulated {len(seen_place_ids)} places so far...")
    place_ids = [r["place_id"] for r in all_results if r.get("place_id")]
    details_map = google_place_details_batch(api_key, place_ids)
    df = normalize_google_results(details_map)
    return df


# -----------------------------
# OSM provider
# -----------------------------


def nominatim_bbox(city: str) -> Optional[Tuple[float, float, float, float]]:
    params = {
        "q": city,
        "format": "jsonv2",
        "limit": 1,
        "addressdetails": 0,
    }
    headers = {"User-Agent": "cafe-dataset-builder/1.0 (contact: example@example.com)"}
    r = requests.get(NOMINATIM_SEARCH, params=params, headers=headers, timeout=20)
    r.raise_for_status()
    data = r.json()
    if not data:
        return None
    bbox = data[0].get("boundingbox")
    if not bbox or len(bbox) != 4:
        return None
    south, north, west, east = map(float, bbox)
    return west, south, east, north


def overpass_fetch_cafes(bbox: Tuple[float, float, float, float]) -> List[Dict[str, Any]]:
    west, south, east, north = bbox
    query = f"""
    [out:json][timeout:60];
    (
      node["amenity"="cafe"]({south},{west},{north},{east});
      way["amenity"="cafe"]({south},{west},{north},{east});
      relation["amenity"="cafe"]({south},{west},{north},{east});
    );
    out center tags;
    """.strip()
    headers = {"User-Agent": "cafe-dataset-builder/1.0 (contact: example@example.com)"}
    r = requests.post(OVERPASS_API, data={"data": query}, headers=headers, timeout=90)
    r.raise_for_status()
    data = r.json()
    return data.get("elements", [])


def normalize_osm_results(elements: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name")
        lat = el.get("lat")
        lon = el.get("lon")
        if not lat or not lon:
            center = el.get("center") or {}
            lat = center.get("lat")
            lon = center.get("lon")
        # OSM IDs are not globally unique across node/way/relation unless prefixed
        osm_id = f"{el.get('type')}:{el.get('id')}"
        opening_hours = tags.get("opening_hours")
        website = tags.get("website") or tags.get("contact:website")
        phone = tags.get("phone") or tags.get("contact:phone")
        addr_parts = []
        for key in [
            "addr:housenumber",
            "addr:street",
            "addr:neighbourhood",
            "addr:suburb",
            "addr:city",
        ]:
            val = tags.get(key)
            if val:
                addr_parts.append(str(val))
        formatted_address = ", ".join(addr_parts) if addr_parts else None
        cuisine = tags.get("cuisine")
        rows.append(
            {
                "provider": "osm",
                "place_id": osm_id,
                "name": name,
                "formatted_address": formatted_address,
                "latitude": lat,
                "longitude": lon,
                "types": tags.get("amenity"),
                "price_level": None,
                "rating": None,
                "user_ratings_total": None,
                "website": website,
                "phone": phone,
                "opening_hours_text": opening_hours,
                "mon_hours": None,
                "tue_hours": None,
                "wed_hours": None,
                "thu_hours": None,
                "fri_hours": None,
                "sat_hours": None,
                "sun_hours": None,
                "delivery": None,
                "takeout": None,
                "dine_in": None,
                "cuisine_tags": cuisine,
            }
        )
    df = pd.DataFrame(rows)
    return df


def build_osm_dataset(city: str) -> pd.DataFrame:
    bbox = nominatim_bbox(city)
    if not bbox:
        raise RuntimeError("Failed to get OSM bbox for city.")
    elements = overpass_fetch_cafes(bbox)
    df = normalize_osm_results(elements)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cafe dataset for a city")
    parser.add_argument("--city", default=DEFAULT_CITY, help="City name to search")
    parser.add_argument(
        "--provider",
        choices=["google", "osm"],
        default="google",
        help="Data provider",
    )
    parser.add_argument(
        "--google-api-key",
        default=os.environ.get("GOOGLE_MAPS_API_KEY"),
        help="Google Maps API key or set GOOGLE_MAPS_API_KEY",
    )
    parser.add_argument(
        "--grid-splits",
        type=int,
        default=3,
        help="Grid splits across viewport for Google nearby search",
    )
    parser.add_argument(
        "--format",
        nargs="+",
        default=["csv"],
        choices=["csv", "parquet"],
        help="Output formats",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"),
        help="Output directory",
    )

    args = parser.parse_args()

    if args.provider == "google" and not args.google_api_key:
        log("No Google API key found; falling back to OSM. Use --provider osm to silence this.")
        args.provider = "osm"

    if args.provider == "google":
        log(f"Building Google dataset for {args.city}...")
        df = build_google_dataset(args.google_api_key, args.city, grid_splits=args.grid_splits)
    else:
        log(f"Building OSM dataset for {args.city}...")
        df = build_osm_dataset(args.city)

    df = df.drop_duplicates(subset=["provider", "place_id"]).reset_index(drop=True)

    # Basic cleanliness: ensure column order
    preferred_cols = [
        "provider",
        "place_id",
        "name",
        "formatted_address",
        "latitude",
        "longitude",
        "types",
        "price_level",
        "rating",
        "user_ratings_total",
        "website",
        "phone",
        "opening_hours_text",
        "mon_hours",
        "tue_hours",
        "wed_hours",
        "thu_hours",
        "fri_hours",
        "sat_hours",
        "sun_hours",
        "delivery",
        "takeout",
        "dine_in",
        "cuisine_tags",
    ]
    for col in preferred_cols:
        if col not in df.columns:
            df[col] = None
    df = df[preferred_cols]

    provider_tag = args.provider
    base = f"cafes_{provider_tag}_dumaguete"
    paths = write_outputs(df, args.out_dir, base, args.format)
    for p in paths:
        log(f"Wrote {p}")


if __name__ == "__main__":
    main()



