#!/usr/bin/env python3
"""
Dumaguete City Cafe Dataset Builder

A focused, streamlined script for building cafe datasets specifically for
Dumaguete City and nearby towns in Negros Oriental, Philippines.

Designed for simplicity and effectiveness in collecting cafe data for
machine learning model training.

Usage:
    python scripts/dumaguete_cafe_builder.py --google-api-key YOUR_KEY
    python scripts/dumaguete_cafe_builder.py --provider osm
"""

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.panel import Panel

console = Console()

# Dumaguete and nearby towns configuration
DUMAGUETE_LOCATIONS = {
    "Dumaguete City": {
        "center": (9.3068, 123.3054),
        "radius_km": 2.0,
        "search_terms": ["cafe", "coffee shop", "coffee house"]
    },
    "Valencia": {
        "center": (9.2871, 123.2404),
        "radius_km": 1.5,
        "search_terms": ["cafe", "coffee"]
    },
    "Bacong": {
        "center": (9.2167, 123.3167),
        "radius_km": 1.0,
        "search_terms": ["cafe", "coffee"]
    },
    "Sibulan": {
        "center": (9.3333, 123.2833),
        "radius_km": 1.0,
        "search_terms": ["cafe", "coffee"]
    }
}

@dataclass
class CafeRecord:
    """Enhanced cafe data record for ML training dataset."""
    place_id: str
    name: str
    address: str
    latitude: float
    longitude: float
    
    # Core business information
    rating: Optional[float] = None
    price_level: Optional[int] = None
    user_ratings_total: Optional[int] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    
    # Operating hours
    opening_hours: Optional[str] = None
    mon_hours: Optional[str] = None
    tue_hours: Optional[str] = None
    wed_hours: Optional[str] = None
    thu_hours: Optional[str] = None
    fri_hours: Optional[str] = None
    sat_hours: Optional[str] = None
    sun_hours: Optional[str] = None
    
    # Service offerings
    delivery: Optional[bool] = None
    takeout: Optional[bool] = None
    dine_in: Optional[bool] = None
    wifi: Optional[bool] = None
    parking: Optional[bool] = None
    outdoor_seating: Optional[bool] = None
    
    # Classification data
    types: str = ""
    cuisine_type: Optional[str] = None
    atmosphere: Optional[str] = None  # casual, upscale, etc.
    
    # Technical fields
    provider: str = "unknown"
    data_collection_date: str = ""
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for CSV export with ML features."""
        base_data = {
            # Core identification
            "place_id": self.place_id,
            "name": self.name,
            "formatted_address": self.address,
            "latitude": self.latitude,
            "longitude": self.longitude,
            
            # Business metrics
            "rating": self.rating,
            "price_level": self.price_level,
            "user_ratings_total": self.user_ratings_total,
            "phone": self.phone,
            "website": self.website,
            
            # Operating schedule
            "opening_hours_text": self.opening_hours,
            "mon_hours": self.mon_hours,
            "tue_hours": self.tue_hours,
            "wed_hours": self.wed_hours,
            "thu_hours": self.thu_hours,
            "fri_hours": self.fri_hours,
            "sat_hours": self.sat_hours,
            "sun_hours": self.sun_hours,
            
            # Service features
            "delivery": self.delivery,
            "takeout": self.takeout,
            "dine_in": self.dine_in,
            "wifi": self.wifi,
            "parking": self.parking,
            "outdoor_seating": self.outdoor_seating,
            
            # Classification
            "types": self.types,
            "cuisine_type": self.cuisine_type,
            "atmosphere": self.atmosphere,
            
            # Data source
            "provider": self.provider,
            "data_collection_date": self.data_collection_date,
        }
        
        # Add ML-specific features
        ml_features = self._generate_ml_features()
        base_data.update(ml_features)
        
        return base_data
    
    def _generate_ml_features(self) -> Dict:
        """Generate machine learning specific features."""
        from datetime import datetime
        
        features = {
            # Data quality metrics
            "data_quality_score": self._calculate_quality(),
            "completeness_score": self._calculate_completeness(),
            
            # Location features
            "is_in_dumaguete_center": self._is_in_dumaguete_center(),
            "distance_to_university": self._distance_to_silliman(),
            "distance_to_downtown": self._distance_to_downtown(),
            
            # Business features
            "has_reviews": bool(self.user_ratings_total and self.user_ratings_total > 0),
            "review_count_category": self._categorize_review_count(),
            "rating_category": self._categorize_rating(),
            "price_category": self._categorize_price(),
            
            # Service features
            "service_variety_score": self._calculate_service_variety(),
            "digital_presence_score": self._calculate_digital_presence(),
            
            # Time features
            "operates_weekends": self._operates_weekends(),
            "operates_late": self._operates_late(),
            "total_operating_hours": self._calculate_total_hours(),
            
            # Name analysis
            "name_length": len(self.name) if self.name else 0,
            "is_chain": self._is_likely_chain(),
            "has_coffee_in_name": "coffee" in self.name.lower() if self.name else False,
            "has_cafe_in_name": "cafe" in self.name.lower() if self.name else False,
        }
        
        return features
    
    def _calculate_quality(self) -> float:
        """Calculate data quality score (0-1)."""
        score = 0.0
        max_score = 10.0
        
        # Core required fields (40%)
        if self.name and self.name.strip(): score += 2.0
        if self.latitude and self.longitude: score += 2.0
        
        # Address and contact (20%)
        if self.address and self.address.strip(): score += 1.0
        if self.phone or self.website: score += 1.0
        
        # Business information (20%)
        if self.rating is not None: score += 1.0
        if self.price_level is not None: score += 1.0
        
        # Operating hours (10%)
        if self.opening_hours: score += 0.5
        if any([self.mon_hours, self.tue_hours, self.wed_hours, self.thu_hours, 
                self.fri_hours, self.sat_hours, self.sun_hours]): score += 0.5
        
        # Service information (10%)
        service_fields = [self.delivery, self.takeout, self.dine_in, self.wifi, self.parking]
        if any(field is not None for field in service_fields): score += 1.0
        
        return round(score / max_score, 3)
    
    def _calculate_completeness(self) -> float:
        """Calculate data completeness percentage."""
        total_fields = 22  # Total relevant fields
        filled_fields = 0
        
        # Count non-empty fields
        if self.name: filled_fields += 1
        if self.address: filled_fields += 1
        if self.latitude and self.longitude: filled_fields += 1
        if self.rating is not None: filled_fields += 1
        if self.price_level is not None: filled_fields += 1
        if self.user_ratings_total is not None: filled_fields += 1
        if self.phone: filled_fields += 1
        if self.website: filled_fields += 1
        if self.opening_hours: filled_fields += 1
        
        # Individual day hours
        day_hours = [self.mon_hours, self.tue_hours, self.wed_hours, self.thu_hours,
                    self.fri_hours, self.sat_hours, self.sun_hours]
        filled_fields += sum(1 for hours in day_hours if hours)
        
        # Service features
        service_features = [self.delivery, self.takeout, self.dine_in, self.wifi, self.parking]
        filled_fields += sum(1 for feature in service_features if feature is not None)
        
        return round(filled_fields / total_fields, 3)
    
    def _is_in_dumaguete_center(self) -> bool:
        """Check if cafe is in Dumaguete city center."""
        # Dumaguete city center coordinates
        center_lat, center_lng = 9.3068, 123.3054
        if not self.latitude or not self.longitude:
            return False
        
        # Within ~2km of city center
        distance = calculate_distance((self.latitude, self.longitude), (center_lat, center_lng))
        return distance <= 2.0
    
    def _distance_to_silliman(self) -> Optional[float]:
        """Calculate distance to Silliman University."""
        silliman_lat, silliman_lng = 9.3104, 123.3071  # Approximate location
        if not self.latitude or not self.longitude:
            return None
        return round(calculate_distance((self.latitude, self.longitude), (silliman_lat, silliman_lng)), 3)
    
    def _distance_to_downtown(self) -> Optional[float]:
        """Calculate distance to downtown Dumaguete."""
        downtown_lat, downtown_lng = 9.3068, 123.3054  # Rizal Boulevard area
        if not self.latitude or not self.longitude:
            return None
        return round(calculate_distance((self.latitude, self.longitude), (downtown_lat, downtown_lng)), 3)
    
    def _categorize_review_count(self) -> str:
        """Categorize review count."""
        if not self.user_ratings_total:
            return "no_reviews"
        elif self.user_ratings_total < 10:
            return "few_reviews"
        elif self.user_ratings_total < 50:
            return "moderate_reviews"
        elif self.user_ratings_total < 200:
            return "many_reviews"
        else:
            return "very_popular"
    
    def _categorize_rating(self) -> str:
        """Categorize rating."""
        if not self.rating:
            return "no_rating"
        elif self.rating < 3.0:
            return "poor"
        elif self.rating < 3.5:
            return "below_average"
        elif self.rating < 4.0:
            return "average"
        elif self.rating < 4.5:
            return "good"
        else:
            return "excellent"
    
    def _categorize_price(self) -> str:
        """Categorize price level."""
        if not self.price_level:
            return "unknown"
        price_map = {
            1: "budget",
            2: "moderate", 
            3: "expensive",
            4: "very_expensive"
        }
        return price_map.get(self.price_level, "unknown")
    
    def _calculate_service_variety(self) -> float:
        """Calculate service variety score."""
        services = [self.delivery, self.takeout, self.dine_in, self.wifi, self.parking, self.outdoor_seating]
        available_services = sum(1 for service in services if service is True)
        total_services = len(services)
        return round(available_services / total_services, 3)
    
    def _calculate_digital_presence(self) -> float:
        """Calculate digital presence score."""
        score = 0.0
        if self.website: score += 0.5
        if self.phone: score += 0.3
        if self.user_ratings_total and self.user_ratings_total > 0: score += 0.2
        return round(score, 3)
    
    def _operates_weekends(self) -> bool:
        """Check if cafe operates on weekends."""
        weekend_hours = [self.sat_hours, self.sun_hours]
        return any(hours and hours.lower() not in ['closed', 'off'] for hours in weekend_hours)
    
    def _operates_late(self) -> bool:
        """Check if cafe operates late (past 8 PM)."""
        if not self.opening_hours:
            return False
        # Simple check for late hours indicators
        late_indicators = ['21:', '22:', '23:', '9 PM', '10 PM', '11 PM']
        return any(indicator in self.opening_hours for indicator in late_indicators)
    
    def _calculate_total_hours(self) -> int:
        """Estimate total operating hours per week."""
        # This is a simplified calculation
        # In a real implementation, you'd parse the actual hours
        if not self.opening_hours:
            return 0
        
        # Simple heuristic based on opening hours text
        if 'closed' in self.opening_hours.lower():
            return 0
        elif '24' in self.opening_hours or '24:00' in self.opening_hours:
            return 168  # 24/7
        else:
            # Assume average 10 hours per day, 7 days
            return 70
    
    def _is_likely_chain(self) -> bool:
        """Check if name suggests a chain restaurant."""
        if not self.name:
            return False
        
        chain_indicators = [
            'starbucks', 'bo\'s coffee', 'tim hortons', 'dunkin', 'costa coffee',
            'coffee bean', 'jollibee', 'mcdonald', 'kfc', 'pizza hut'
        ]
        name_lower = self.name.lower()
        return any(chain in name_lower for chain in chain_indicators)


class GooglePlacesCollector:
    """Simplified Google Places API collector for Dumaguete area."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://maps.googleapis.com/maps/api/place"
        self.client = httpx.AsyncClient(timeout=30.0)
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()
    
    async def search_area(self, center: Tuple[float, float], radius_km: float, search_terms: List[str]) -> List[CafeRecord]:
        """Search for cafes in a specific area using multiple strategies."""
        all_cafes = []
        seen_ids = set()
        
        # Strategy 1: Nearby search with different terms
        for term in search_terms:
            cafes = await self._nearby_search(center, radius_km * 1000, term)
            for cafe in cafes:
                if cafe.place_id not in seen_ids:
                    seen_ids.add(cafe.place_id)
                    all_cafes.append(cafe)
        
        # Strategy 2: Text search for broader coverage
        text_cafes = await self._text_search(center, radius_km)
        for cafe in text_cafes:
            if cafe.place_id not in seen_ids:
                seen_ids.add(cafe.place_id)
                all_cafes.append(cafe)
        
        # Strategy 3: Nearby search without type restriction but with cafe-related keywords
        broader_cafes = await self._broad_search(center, radius_km * 1000)
        for cafe in broader_cafes:
            if cafe.place_id not in seen_ids:
                seen_ids.add(cafe.place_id)
                all_cafes.append(cafe)
        
        console.print(f"[blue]Found {len(all_cafes)} unique cafes before details lookup[/blue]")
        
        # Get detailed information
        detailed_cafes = []
        for cafe in all_cafes:
            detailed = await self._get_place_details(cafe.place_id)
            if detailed:
                detailed_cafes.append(detailed)
        
        return detailed_cafes
    
    async def _nearby_search(self, center: Tuple[float, float], radius_m: int, keyword: str) -> List[CafeRecord]:
        """Search nearby cafes using keyword with enhanced error handling."""
        url = f"{self.base_url}/nearbysearch/json"
        lat, lng = center
        
        params = {
            "location": f"{lat},{lng}",
            "radius": min(radius_m, 50000),  # Google limit is 50km
            "keyword": keyword,
            "type": "cafe",
            "key": self.api_key
        }
        
        try:
            response = await self.client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            # Enhanced status checking
            status = data.get("status")
            console.print(f"[dim]Nearby search '{keyword}' at ({lat:.4f}, {lng:.4f}): {status}, {len(data.get('results', []))} results[/dim]")
            
            if status == "OVER_QUERY_LIMIT":
                console.print(f"[yellow]API quota exceeded for {keyword}[/yellow]")
                await asyncio.sleep(2)  # Wait before next request
                return []
            elif status == "REQUEST_DENIED":
                console.print(f"[red]API request denied for {keyword}: {data.get('error_message', 'Unknown error')}[/red]")
                return []
            elif status == "INVALID_REQUEST":
                console.print(f"[red]Invalid request for {keyword}: {data.get('error_message', 'Unknown error')}[/red]")
                return []
            elif status not in ["OK", "ZERO_RESULTS"]:
                console.print(f"[yellow]Unexpected status for {keyword}: {status}[/yellow]")
                return []
            
            cafes = []
            results = data.get("results", [])
            
            for result in results:
                try:
                    # Validate required fields
                    if not result.get("place_id") or not result.get("name"):
                        continue
                    
                    geometry = result.get("geometry", {})
                    location = geometry.get("location", {})
                    
                    if not location.get("lat") or not location.get("lng"):
                        continue
                    
                    cafe = CafeRecord(
                        place_id=result.get("place_id", ""),
                        name=result.get("name", ""),
                        address=result.get("vicinity", ""),
                        latitude=location["lat"],
                        longitude=location["lng"],
                        rating=result.get("rating"),
                        price_level=result.get("price_level"),
                        types=",".join(result.get("types", [])),
                        provider="google",
                        data_collection_date=datetime.now().strftime("%Y-%m-%d")
                    )
                    cafes.append(cafe)
                    
                except Exception as parse_error:
                    console.print(f"[yellow]Error parsing result: {str(parse_error)}[/yellow]")
                    continue
            
            return cafes
            
        except httpx.TimeoutException:
            console.print(f"[yellow]Timeout searching {keyword}[/yellow]")
            return []
        except httpx.HTTPStatusError as e:
            console.print(f"[red]HTTP error {e.response.status_code} searching {keyword}[/red]")
            return []
        except Exception as e:
            console.print(f"[red]Unexpected error searching {keyword}: {str(e)}[/red]")
            return []
    
    async def _get_place_details(self, place_id: str) -> Optional[CafeRecord]:
        """Get detailed information for a place with enhanced error handling."""
        url = f"{self.base_url}/details/json"
        
        # Use basic fields that are most likely to be available
        # Removed some fields that might cause issues or aren't widely supported
        fields = (
            "place_id,name,formatted_address,geometry,rating,price_level,"
            "user_ratings_total,formatted_phone_number,website,opening_hours,types"
        )
        
        params = {
            "place_id": place_id,
            "fields": fields,
            "key": self.api_key
        }
        
        try:
            response = await self.client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            status = data.get("status")
            if status == "REQUEST_DENIED":
                console.print(f"[red]Details request denied for {place_id}: {data.get('error_message', 'Unknown error')}[/red]")
                return None
            elif status == "NOT_FOUND":
                console.print(f"[yellow]Place {place_id} not found[/yellow]")
                return None
            elif status == "OVER_QUERY_LIMIT":
                console.print(f"[yellow]Query limit exceeded for details[/yellow]")
                await asyncio.sleep(1)
                return None
            elif status != "OK":
                console.print(f"[yellow]Details status for {place_id}: {status}[/yellow]")
                return None
            
            result = data.get("result", {})
            if not result:
                console.print(f"[yellow]No result data for {place_id}[/yellow]")
                return None
            
            # Validate essential fields
            if not result.get("place_id") or not result.get("name"):
                console.print(f"[yellow]Missing essential fields for {place_id}[/yellow]")
                return None
            
            geometry = result.get("geometry", {})
            location = geometry.get("location", {})
            
            if not location.get("lat") or not location.get("lng"):
                console.print(f"[yellow]Missing location for {place_id}[/yellow]")
                return None
            
            # Parse opening hours safely
            opening_hours = result.get("opening_hours", {})
            hours_text = " | ".join(opening_hours.get("weekday_text", []))
            
            # Parse individual day hours
            day_hours = {}
            for day_text in opening_hours.get("weekday_text", []):
                try:
                    if ":" in day_text:
                        day, hours = day_text.split(":", 1)
                        day_short = day.strip().lower()[:3]  # mon, tue, etc.
                        day_hours[f"{day_short}_hours"] = hours.strip()
                except:
                    continue
            
            # Determine cuisine type and atmosphere from types
            types_list = result.get("types", [])
            cuisine_type = self._extract_cuisine_type(types_list)
            atmosphere = self._extract_atmosphere(types_list)
            
            cafe = CafeRecord(
                place_id=result.get("place_id", ""),
                name=result.get("name", ""),
                address=result.get("formatted_address", ""),
                latitude=location["lat"],
                longitude=location["lng"],
                rating=result.get("rating"),
                price_level=result.get("price_level"),
                user_ratings_total=result.get("user_ratings_total"),
                phone=result.get("formatted_phone_number"),
                website=result.get("website"),
                opening_hours=hours_text if hours_text else None,
                mon_hours=day_hours.get("mon_hours"),
                tue_hours=day_hours.get("tue_hours"),
                wed_hours=day_hours.get("wed_hours"),
                thu_hours=day_hours.get("thu_hours"),
                fri_hours=day_hours.get("fri_hours"),
                sat_hours=day_hours.get("sat_hours"),
                sun_hours=day_hours.get("sun_hours"),
                delivery=None,  # These fields might not be available for all places
                takeout=None,
                dine_in=None,
                wifi=None,
                parking=None,
                outdoor_seating=None,
                types=",".join(types_list),
                cuisine_type=cuisine_type,
                atmosphere=atmosphere,
                provider="google",
                data_collection_date=datetime.now().strftime("%Y-%m-%d")
            )
            
            console.print(f"[dim green]✓ Got details for: {cafe.name}[/dim green]")
            return cafe
            
        except httpx.TimeoutException:
            console.print(f"[yellow]Timeout getting details for {place_id}[/yellow]")
            return None
        except httpx.HTTPStatusError as e:
            console.print(f"[red]HTTP error {e.response.status_code} getting details for {place_id}[/red]")
            return None
        except Exception as e:
            console.print(f"[yellow]Error getting details for {place_id}: {str(e)}[/yellow]")
            return None
    
    def _extract_cuisine_type(self, types: List[str]) -> Optional[str]:
        """Extract cuisine type from Google Places types."""
        cuisine_map = {
            "restaurant": "restaurant",
            "cafe": "cafe",
            "bakery": "bakery",
            "meal_takeaway": "takeaway",
            "food": "food_establishment"
        }
        
        for place_type in types:
            if place_type in cuisine_map:
                return cuisine_map[place_type]
        return "cafe"  # Default for our dataset
    
    def _extract_atmosphere(self, types: List[str]) -> Optional[str]:
        """Extract atmosphere from Google Places types."""
        if "tourist_attraction" in types:
            return "tourist_oriented"
        elif "establishment" in types and "point_of_interest" in types:
            return "popular_destination"
        else:
            return "casual"
    
    async def _text_search(self, center: Tuple[float, float], radius_km: float) -> List[CafeRecord]:
        """Text search for cafes in the area."""
        url = f"{self.base_url}/textsearch/json"
        lat, lng = center
        
        # Create location-specific queries
        queries = [
            f"cafe near {lat},{lng}",
            f"coffee shop dumaguete",
            f"cafe dumaguete city",
            f"coffee house negros oriental"
        ]
        
        all_cafes = []
        
        for query in queries:
            params = {
                "query": query,
                "radius": min(radius_km * 1000, 50000),
                "location": f"{lat},{lng}",
                "key": self.api_key
            }
            
            try:
                response = await self.client.get(url, params=params)
                response.raise_for_status()
                data = response.json()
                
                status = data.get("status")
                console.print(f"[dim]Text search '{query}': {status}, {len(data.get('results', []))} results[/dim]")
                
                if status == "OK":
                    results = data.get("results", [])
                    for result in results:
                        try:
                            if not result.get("place_id") or not result.get("name"):
                                continue
                            
                            geometry = result.get("geometry", {})
                            location = geometry.get("location", {})
                            
                            if not location.get("lat") or not location.get("lng"):
                                continue
                            
                            # Filter by distance to ensure relevance
                            result_lat, result_lng = location["lat"], location["lng"]
                            distance = calculate_distance((lat, lng), (result_lat, result_lng))
                            
                            if distance <= radius_km * 2:  # Allow slightly broader radius for text search
                                cafe = CafeRecord(
                                    place_id=result.get("place_id", ""),
                                    name=result.get("name", ""),
                                    address=result.get("formatted_address", ""),
                                    latitude=result_lat,
                                    longitude=result_lng,
                                    rating=result.get("rating"),
                                    price_level=result.get("price_level"),
                                    types=",".join(result.get("types", [])),
                                    provider="google",
                                    data_collection_date=datetime.now().strftime("%Y-%m-%d")
                                )
                                all_cafes.append(cafe)
                                
                        except Exception as parse_error:
                            console.print(f"[yellow]Error parsing text search result: {str(parse_error)}[/yellow]")
                            continue
                
                # Add delay to respect rate limits
                await asyncio.sleep(0.5)
                
            except Exception as e:
                console.print(f"[yellow]Text search error for '{query}': {str(e)}[/yellow]")
                continue
        
        return all_cafes
    
    async def _broad_search(self, center: Tuple[float, float], radius_m: int) -> List[CafeRecord]:
        """Broader search without type restriction to catch missed cafes."""
        url = f"{self.base_url}/nearbysearch/json"
        lat, lng = center
        
        # Search for broader categories that might include cafes
        keywords = ["coffee", "espresso", "latte", "cappuccino", "bistro"]
        
        all_cafes = []
        
        for keyword in keywords:
            params = {
                "location": f"{lat},{lng}",
                "radius": min(radius_m, 50000),
                "keyword": keyword,
                # Note: Removed "type": "cafe" to catch restaurants that serve coffee
                "key": self.api_key
            }
            
            try:
                response = await self.client.get(url, params=params)
                response.raise_for_status()
                data = response.json()
                
                status = data.get("status")
                console.print(f"[dim]Broad search '{keyword}': {status}, {len(data.get('results', []))} results[/dim]")
                
                if status == "OK":
                    results = data.get("results", [])
                    for result in results:
                        try:
                            if not result.get("place_id") or not result.get("name"):
                                continue
                            
                            # Filter by types to include cafe-like establishments
                            types = result.get("types", [])
                            cafe_types = ["cafe", "restaurant", "bakery", "food", "establishment"]
                            
                            if any(cafe_type in types for cafe_type in cafe_types):
                                geometry = result.get("geometry", {})
                                location = geometry.get("location", {})
                                
                                if location.get("lat") and location.get("lng"):
                                    cafe = CafeRecord(
                                        place_id=result.get("place_id", ""),
                                        name=result.get("name", ""),
                                        address=result.get("vicinity", ""),
                                        latitude=location["lat"],
                                        longitude=location["lng"],
                                        rating=result.get("rating"),
                                        price_level=result.get("price_level"),
                                        types=",".join(types),
                                        provider="google",
                                        data_collection_date=datetime.now().strftime("%Y-%m-%d")
                                    )
                                    all_cafes.append(cafe)
                                    
                        except Exception as parse_error:
                            console.print(f"[yellow]Error parsing broad search result: {str(parse_error)}[/yellow]")
                            continue
                
                # Add delay to respect rate limits
                await asyncio.sleep(0.3)
                
            except Exception as e:
                console.print(f"[yellow]Broad search error for '{keyword}': {str(e)}[/yellow]")
                continue
        
        return all_cafes


class OSMCollector:
    """Simplified OpenStreetMap collector for Dumaguete area."""
    
    def __init__(self):
        self.client = httpx.AsyncClient(
            timeout=60.0,
            headers={"User-Agent": "DumagueteCafeBuilder/1.0"}
        )
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()
    
    async def search_area(self, center: Tuple[float, float], radius_km: float, search_terms: List[str]) -> List[CafeRecord]:
        """Search for cafes in OSM data."""
        lat, lng = center
        # Create bounding box around center point
        delta = radius_km / 111  # Rough conversion km to degrees
        
        bbox = (
            lng - delta,  # west
            lat - delta,  # south
            lng + delta,  # east
            lat + delta   # north
        )
        
        query = f"""
        [out:json][timeout:30];
        (
          node["amenity"="cafe"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
          way["amenity"="cafe"]({bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]});
        );
        out center tags;
        """
        
        try:
            response = await self.client.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query}
            )
            response.raise_for_status()
            data = response.json()
            
            cafes = []
            for element in data.get("elements", []):
                cafe = self._parse_osm_element(element)
                if cafe:
                    cafes.append(cafe)
            
            return cafes
            
        except Exception as e:
            console.print(f"[red]Error querying OSM: {str(e)}[/red]")
            return []
    
    def _parse_osm_element(self, element: Dict) -> Optional[CafeRecord]:
        """Parse OSM element into CafeRecord with enhanced data."""
        tags = element.get("tags", {})
        name = tags.get("name")
        
        if not name:
            return None
        
        # Get coordinates
        lat = element.get("lat")
        lng = element.get("lon")
        
        if not lat or not lng:
            center = element.get("center", {})
            lat = center.get("lat")
            lng = center.get("lon")
        
        if not lat or not lng:
            return None
        
        # Build comprehensive address
        addr_parts = []
        for key in ["addr:housenumber", "addr:street", "addr:neighbourhood", "addr:city"]:
            if key in tags:
                addr_parts.append(tags[key])
        address = ", ".join(addr_parts) if addr_parts else "Dumaguete Area"
        
        # Parse opening hours into individual days
        opening_hours_text = tags.get("opening_hours")
        day_hours = self._parse_osm_opening_hours(opening_hours_text)
        
        # Extract service information from tags
        delivery = self._parse_bool_tag(tags.get("delivery"))
        takeout = self._parse_bool_tag(tags.get("takeout"))
        dine_in = self._parse_bool_tag(tags.get("dine_in"))
        wifi = self._parse_bool_tag(tags.get("internet_access")) or self._parse_bool_tag(tags.get("wifi"))
        parking = self._parse_bool_tag(tags.get("parking"))
        outdoor_seating = self._parse_bool_tag(tags.get("outdoor_seating"))
        
        # Determine cuisine and atmosphere
        cuisine_type = tags.get("cuisine") or "cafe"
        atmosphere = self._determine_osm_atmosphere(tags)
        
        cafe = CafeRecord(
            place_id=f"osm_{element.get('type', 'node')}_{element.get('id', '')}",
            name=name,
            address=address,
            latitude=lat,
            longitude=lng,
            rating=None,  # OSM doesn't have ratings
            price_level=None,  # OSM doesn't have standardized price levels
            user_ratings_total=None,
            phone=tags.get("phone") or tags.get("contact:phone"),
            website=tags.get("website") or tags.get("contact:website"),
            opening_hours=opening_hours_text,
            mon_hours=day_hours.get("monday"),
            tue_hours=day_hours.get("tuesday"),
            wed_hours=day_hours.get("wednesday"),
            thu_hours=day_hours.get("thursday"),
            fri_hours=day_hours.get("friday"),
            sat_hours=day_hours.get("saturday"),
            sun_hours=day_hours.get("sunday"),
            delivery=delivery,
            takeout=takeout,
            dine_in=dine_in,
            wifi=wifi,
            parking=parking,
            outdoor_seating=outdoor_seating,
            types=tags.get("amenity", "cafe"),
            cuisine_type=cuisine_type,
            atmosphere=atmosphere,
            provider="osm",
            data_collection_date=datetime.now().strftime("%Y-%m-%d")
        )
        
        return cafe
    
    def _parse_osm_opening_hours(self, opening_hours: Optional[str]) -> Dict[str, str]:
        """Parse OSM opening hours format into individual days."""
        day_hours = {}
        if not opening_hours:
            return day_hours
        
        # Simple parsing for common formats like "Mo-Fr 08:00-17:00; Sa 09:00-15:00"
        # This is a basic implementation - OSM opening hours can be very complex
        try:
            parts = opening_hours.split(';')
            for part in parts:
                part = part.strip()
                if '-' in part and ':' in part:
                    # Try to extract day range and hours
                    if 'Mo-Fr' in part or 'Mo-Su' in part:
                        # Weekday pattern
                        hours = part.split(' ', 1)[-1] if ' ' in part else part
                        for day in ['monday', 'tuesday', 'wednesday', 'thursday', 'friday']:
                            day_hours[day] = hours
                        if 'Mo-Su' in part:
                            day_hours['saturday'] = hours
                            day_hours['sunday'] = hours
                    elif any(day_abbr in part for day_abbr in ['Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su']):
                        # Individual day
                        day_map = {
                            'Mo': 'monday', 'Tu': 'tuesday', 'We': 'wednesday', 'Th': 'thursday',
                            'Fr': 'friday', 'Sa': 'saturday', 'Su': 'sunday'
                        }
                        for abbr, full_day in day_map.items():
                            if abbr in part:
                                hours = part.split(' ', 1)[-1] if ' ' in part else part
                                day_hours[full_day] = hours.replace(abbr, '').strip()
        except:
            # If parsing fails, just return empty dict
            pass
        
        return day_hours
    
    def _parse_bool_tag(self, value: Optional[str]) -> Optional[bool]:
        """Parse OSM boolean tags."""
        if not value:
            return None
        value_lower = value.lower()
        if value_lower in ['yes', 'true', '1']:
            return True
        elif value_lower in ['no', 'false', '0']:
            return False
        return None
    
    def _determine_osm_atmosphere(self, tags: Dict[str, str]) -> str:
        """Determine atmosphere from OSM tags."""
        if tags.get("tourism"):
            return "tourist_oriented"
        elif tags.get("brand"):
            return "chain"
        elif "coffee" in tags.get("name", "").lower():
            return "coffee_focused"
        else:
            return "casual"


def remove_duplicates(cafes: List[CafeRecord]) -> List[CafeRecord]:
    """Remove duplicate cafes based on location and name similarity."""
    if not cafes:
        return []
    
    unique_cafes = []
    for cafe in cafes:
        is_duplicate = False
        
        for existing in unique_cafes:
            # Check distance (50m threshold)
            distance = calculate_distance(
                (cafe.latitude, cafe.longitude),
                (existing.latitude, existing.longitude)
            )
            
            # Check name similarity
            name_similar = calculate_name_similarity(cafe.name, existing.name) > 0.8
            
            if distance < 0.05 and name_similar:  # 50m and similar names
                is_duplicate = True
                # Keep the one with better quality
                if cafe._calculate_quality() > existing._calculate_quality():
                    unique_cafes.remove(existing)
                    unique_cafes.append(cafe)
                break
        
        if not is_duplicate:
            unique_cafes.append(cafe)
    
    return unique_cafes


def calculate_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """Calculate distance between two points in kilometers."""
    from math import radians, sin, cos, sqrt, atan2
    
    lat1, lon1 = map(radians, point1)
    lat2, lon2 = map(radians, point2)
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    
    return 6371 * c  # Earth radius in km


def calculate_name_similarity(name1: str, name2: str) -> float:
    """Calculate name similarity using Jaccard similarity."""
    words1 = set(name1.lower().split())
    words2 = set(name2.lower().split())
    
    if not words1 and not words2:
        return 1.0
    if not words1 or not words2:
        return 0.0
    
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))
    
    return intersection / union if union > 0 else 0.0


def export_to_csv(cafes: List[CafeRecord], output_file: Path) -> None:
    """Export cafes to enhanced CSV file with ML features and validation."""
    if not cafes:
        console.print("[yellow]No cafes to export[/yellow]")
        return
    
    # Convert to dictionaries with all ML features
    data = [cafe.to_dict() for cafe in cafes]
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Define column order for better CSV structure
    column_order = [
        # Core identification
        "place_id", "name", "formatted_address", "latitude", "longitude",
        
        # Business metrics
        "rating", "price_level", "user_ratings_total", "phone", "website",
        
        # Operating schedule
        "opening_hours_text", "mon_hours", "tue_hours", "wed_hours", 
        "thu_hours", "fri_hours", "sat_hours", "sun_hours",
        
        # Service features
        "delivery", "takeout", "dine_in", "wifi", "parking", "outdoor_seating",
        
        # Classification
        "types", "cuisine_type", "atmosphere",
        
        # Data source
        "provider", "data_collection_date",
        
        # ML Features - Quality metrics
        "data_quality_score", "completeness_score",
        
        # ML Features - Location
        "is_in_dumaguete_center", "distance_to_university", "distance_to_downtown",
        
        # ML Features - Business
        "has_reviews", "review_count_category", "rating_category", "price_category",
        
        # ML Features - Services
        "service_variety_score", "digital_presence_score",
        
        # ML Features - Temporal
        "operates_weekends", "operates_late", "total_operating_hours",
        
        # ML Features - Text analysis
        "name_length", "is_chain", "has_coffee_in_name", "has_cafe_in_name"
    ]
    
    # Reorder columns (keep any extra columns at the end)
    existing_columns = df.columns.tolist()
    ordered_columns = [col for col in column_order if col in existing_columns]
    extra_columns = [col for col in existing_columns if col not in column_order]
    final_columns = ordered_columns + extra_columns
    
    df = df.reindex(columns=final_columns)
    
    # Data validation and cleaning
    df = validate_and_clean_dataframe(df)
    
    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Export to CSV with proper formatting
    df.to_csv(output_file, index=False, encoding='utf-8', float_format='%.6f')
    
    # Generate dataset metadata
    metadata = generate_dataset_metadata(cafes, df)
    metadata_file = output_file.with_suffix('.metadata.json')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    console.print(f"[green]✅ Exported {len(cafes)} cafes to {output_file}[/green]")
    console.print(f"[green]✅ Generated metadata file: {metadata_file}[/green]")
    console.print(f"[blue]📊 Dataset contains {len(df.columns)} features for ML training[/blue]")


def validate_and_clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the dataset for ML usage."""
    
    # Ensure required columns have valid data
    required_columns = ['place_id', 'name', 'latitude', 'longitude']
    for col in required_columns:
        if col in df.columns:
            df = df.dropna(subset=[col])
    
    # Clean and standardize data types
    numeric_columns = [
        'latitude', 'longitude', 'rating', 'price_level', 'user_ratings_total',
        'data_quality_score', 'completeness_score', 'distance_to_university',
        'distance_to_downtown', 'service_variety_score', 'digital_presence_score',
        'total_operating_hours', 'name_length'
    ]
    
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Standardize boolean columns
    boolean_columns = [
        'delivery', 'takeout', 'dine_in', 'wifi', 'parking', 'outdoor_seating',
        'is_in_dumaguete_center', 'has_reviews', 'operates_weekends', 
        'operates_late', 'is_chain', 'has_coffee_in_name', 'has_cafe_in_name'
    ]
    
    for col in boolean_columns:
        if col in df.columns:
            df[col] = df[col].astype('boolean')
    
    # Clean text columns
    text_columns = ['name', 'formatted_address', 'phone', 'website', 'types', 'cuisine_type']
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].astype(str).replace('nan', '').replace('None', '')
    
    return df


def generate_dataset_metadata(cafes: List[CafeRecord], df: pd.DataFrame) -> Dict:
    """Generate comprehensive metadata for the dataset."""
    
    metadata = {
        "dataset_info": {
            "name": "Dumaguete City Cafe Dataset",
            "description": "Enhanced cafe dataset for machine learning model training",
            "version": "2.0",
            "created_date": datetime.now().isoformat(),
            "total_records": len(df),
            "total_features": len(df.columns),
            "geographic_scope": "Dumaguete City and nearby towns (Valencia, Bacong, Sibulan)",
            "intended_use": "Machine learning model training for cafe recommendation systems"
        },
        
        "data_sources": {
            "providers": df['provider'].value_counts().to_dict() if 'provider' in df.columns else {},
            "collection_methods": ["Google Places API", "OpenStreetMap Overpass API"]
        },
        
        "quality_metrics": {
            "average_quality_score": float(df['data_quality_score'].mean()) if 'data_quality_score' in df.columns else 0,
            "average_completeness": float(df['completeness_score'].mean()) if 'completeness_score' in df.columns else 0,
            "records_with_ratings": int(df['rating'].notna().sum()) if 'rating' in df.columns else 0,
            "records_with_contact": int((df['phone'].notna() | df['website'].notna()).sum()) if all(col in df.columns for col in ['phone', 'website']) else 0
        },
        
        "geographic_distribution": {
            "in_city_center": int(df['is_in_dumaguete_center'].sum()) if 'is_in_dumaguete_center' in df.columns else 0,
            "latitude_range": [float(df['latitude'].min()), float(df['latitude'].max())] if 'latitude' in df.columns else [],
            "longitude_range": [float(df['longitude'].min()), float(df['longitude'].max())] if 'longitude' in df.columns else []
        },
        
        "feature_categories": {
            "identification": ["place_id", "name", "formatted_address", "latitude", "longitude"],
            "business_metrics": ["rating", "price_level", "user_ratings_total", "phone", "website"],
            "temporal": ["opening_hours_text", "mon_hours", "tue_hours", "wed_hours", "thu_hours", "fri_hours", "sat_hours", "sun_hours"],
            "services": ["delivery", "takeout", "dine_in", "wifi", "parking", "outdoor_seating"],
            "classification": ["types", "cuisine_type", "atmosphere"],
            "ml_location": ["is_in_dumaguete_center", "distance_to_university", "distance_to_downtown"],
            "ml_business": ["has_reviews", "review_count_category", "rating_category", "price_category"],
            "ml_services": ["service_variety_score", "digital_presence_score"],
            "ml_temporal": ["operates_weekends", "operates_late", "total_operating_hours"],
            "ml_text": ["name_length", "is_chain", "has_coffee_in_name", "has_cafe_in_name"],
            "ml_quality": ["data_quality_score", "completeness_score"]
        },
        
        "column_descriptions": {
            "place_id": "Unique identifier from data provider",
            "name": "Business name of the cafe",
            "formatted_address": "Complete address string",
            "latitude": "Latitude coordinate (decimal degrees)",
            "longitude": "Longitude coordinate (decimal degrees)",
            "rating": "Average customer rating (1-5 scale)",
            "price_level": "Price level indicator (1-4 scale)",
            "user_ratings_total": "Total number of customer reviews",
            "data_quality_score": "Computed quality score (0-1 scale)",
            "completeness_score": "Data completeness ratio (0-1 scale)",
            "is_in_dumaguete_center": "Boolean: within 2km of city center",
            "distance_to_university": "Distance to Silliman University (km)",
            "distance_to_downtown": "Distance to downtown area (km)",
            "service_variety_score": "Ratio of available services (0-1 scale)",
            "digital_presence_score": "Online presence indicator (0-1 scale)"
        }
    }
    
    return metadata


def export_to_json(cafes: List[CafeRecord], output_file: Path) -> None:
    """Export cafes to JSON file."""
    if not cafes:
        return
    
    # Convert to dictionaries
    data = {
        "metadata": {
            "total_cafes": len(cafes),
            "export_date": datetime.now().isoformat(),
            "locations": list(DUMAGUETE_LOCATIONS.keys()),
            "provider_counts": {}
        },
        "cafes": [cafe.to_dict() for cafe in cafes]
    }
    
    # Count providers
    for cafe in cafes:
        provider = cafe.provider
        data["metadata"]["provider_counts"][provider] = \
            data["metadata"]["provider_counts"].get(provider, 0) + 1
    
    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Export to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    console.print(f"[green]✅ Exported metadata and data to {output_file}[/green]")


async def collect_dumaguete_cafes(provider: str, api_key: Optional[str] = None) -> List[CafeRecord]:
    """Collect cafes from all Dumaguete area locations."""
    all_cafes = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console
    ) as progress:
        
        if provider == "google":
            if not api_key:
                console.print("[red]Google API key is required for Google provider[/red]")
                return []
            
            async with GooglePlacesCollector(api_key) as collector:
                for location_name, config in DUMAGUETE_LOCATIONS.items():
                    task = progress.add_task(f"Searching {location_name}...", total=None)
                    
                    cafes = await collector.search_area(
                        config["center"],
                        config["radius_km"],
                        config["search_terms"]
                    )
                    
                    all_cafes.extend(cafes)
                    progress.update(task, completed=True)
                    console.print(f"Found {len(cafes)} cafes in {location_name}")
        
        elif provider == "osm":
            async with OSMCollector() as collector:
                for location_name, config in DUMAGUETE_LOCATIONS.items():
                    task = progress.add_task(f"Searching {location_name} (OSM)...", total=None)
                    
                    cafes = await collector.search_area(
                        config["center"],
                        config["radius_km"],
                        config["search_terms"]
                    )
                    
                    all_cafes.extend(cafes)
                    progress.update(task, completed=True)
                    console.print(f"Found {len(cafes)} cafes in {location_name}")
    
    return all_cafes


def display_summary(cafes: List[CafeRecord]) -> None:
    """Display enhanced summary statistics for ML dataset."""
    if not cafes:
        console.print("[yellow]No cafes found[/yellow]")
        return
    
    # Create main summary table
    table = Table(title="🏪 Dumaguete Cafe Dataset Summary (ML-Enhanced)")
    table.add_column("Metric", style="cyan", width=30)
    table.add_column("Value", style="green", width=20)
    table.add_column("Details", style="yellow", width=40)
    
    # Basic stats
    table.add_row("Total Cafes", str(len(cafes)), "Complete dataset size")
    
    # Provider breakdown
    providers = {}
    for cafe in cafes:
        providers[cafe.provider] = providers.get(cafe.provider, 0) + 1
    
    for provider, count in providers.items():
        table.add_row(f"{provider.title()} Provider", str(count), f"{count/len(cafes)*100:.1f}% of dataset")
    
    # Quality and completeness metrics
    qualities = [cafe._calculate_quality() for cafe in cafes]
    completeness_scores = [cafe._calculate_completeness() for cafe in cafes]
    avg_quality = sum(qualities) / len(qualities) if qualities else 0
    avg_completeness = sum(completeness_scores) / len(completeness_scores) if completeness_scores else 0
    
    table.add_row("Avg Quality Score", f"{avg_quality:.3f}", "0-1 scale, higher is better")
    table.add_row("Avg Completeness", f"{avg_completeness:.3f}", "Field completeness ratio")
    
    # Location analysis
    in_center = sum(1 for cafe in cafes if cafe._is_in_dumaguete_center())
    table.add_row("In City Center", f"{in_center} ({in_center/len(cafes)*100:.1f}%)", "Within 2km of downtown")
    
    # Business information completeness
    with_rating = sum(1 for cafe in cafes if cafe.rating)
    with_phone = sum(1 for cafe in cafes if cafe.phone)
    with_website = sum(1 for cafe in cafes if cafe.website)
    with_hours = sum(1 for cafe in cafes if cafe.opening_hours)
    
    table.add_row("Have Ratings", f"{with_rating} ({with_rating/len(cafes)*100:.1f}%)", "Customer rating data")
    table.add_row("Have Phone", f"{with_phone} ({with_phone/len(cafes)*100:.1f}%)", "Contact information")
    table.add_row("Have Website", f"{with_website} ({with_website/len(cafes)*100:.1f}%)", "Online presence")
    table.add_row("Have Hours", f"{with_hours} ({with_hours/len(cafes)*100:.1f}%)", "Operating schedule")
    
    # Service features
    service_data = []
    service_fields = ['delivery', 'takeout', 'dine_in', 'wifi', 'parking', 'outdoor_seating']
    for field in service_fields:
        count = sum(1 for cafe in cafes if getattr(cafe, field) is True)
        if count > 0:
            service_data.append(f"{field.replace('_', ' ').title()}: {count}")
    
    if service_data:
        table.add_row("Service Features", str(len([s for s in service_data if s])), "; ".join(service_data[:3]))
    
    console.print(table)
    
    # ML Features Summary
    ml_table = Table(title="🤖 Machine Learning Features")
    ml_table.add_column("Feature Category", style="magenta")
    ml_table.add_column("Available Features", style="cyan")
    
    ml_table.add_row("Location Features", "Distance to university, downtown, city center classification")
    ml_table.add_row("Business Features", "Rating categories, review count tiers, price levels")
    ml_table.add_row("Service Features", "Service variety score, digital presence score")
    ml_table.add_row("Temporal Features", "Weekend/late operation, total operating hours")
    ml_table.add_row("Text Features", "Name analysis, chain detection, cuisine keywords")
    ml_table.add_row("Quality Metrics", "Data completeness, quality scores, validation flags")
    
    console.print("\n")
    console.print(ml_table)
    
    # Show top rated cafes if available
    if any(cafe.rating for cafe in cafes):
        console.print(f"\n[bold green]⭐ Top Rated Cafes:[/bold green]")
        rated_cafes = [cafe for cafe in cafes if cafe.rating]
        rated_cafes.sort(key=lambda x: x.rating, reverse=True)
        
        for i, cafe in enumerate(rated_cafes[:5], 1):
            distance_to_center = cafe._distance_to_downtown() or 0
            quality_score = cafe._calculate_quality()
            console.print(
                f"{i}. [bold]{cafe.name}[/bold] - {cafe.rating}⭐ "
                f"(Quality: {quality_score:.2f}, Distance: {distance_to_center:.1f}km)"
            )
            console.print(f"   📍 {cafe.address[:60]}...")
    
    # Dataset quality insights
    console.print(f"\n[bold blue]📊 Dataset Quality Insights:[/bold blue]")
    
    high_quality = sum(1 for cafe in cafes if cafe._calculate_quality() >= 0.7)
    console.print(f"• {high_quality} cafes ({high_quality/len(cafes)*100:.1f}%) have high quality scores (≥0.7)")
    
    chains = sum(1 for cafe in cafes if cafe._is_likely_chain())
    if chains > 0:
        console.print(f"• {chains} likely chain establishments identified")
    
    weekend_ops = sum(1 for cafe in cafes if cafe._operates_weekends())
    if weekend_ops > 0:
        console.print(f"• {weekend_ops} cafes operate on weekends")
    
    coffee_focused = sum(1 for cafe in cafes if cafe.atmosphere == "coffee_focused")
    if coffee_focused > 0:
        console.print(f"• {coffee_focused} coffee-focused establishments")


async def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Build cafe dataset for Dumaguete City and nearby towns",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using Google Places API
  python scripts/dumaguete_cafe_builder.py --provider google --google-api-key YOUR_KEY
  
  # Using OpenStreetMap (free)
  python scripts/dumaguete_cafe_builder.py --provider osm
  
  # Custom output
  python scripts/dumaguete_cafe_builder.py --provider osm --output data/my_cafes.csv
        """
    )
    
    parser.add_argument(
        "--provider",
        choices=["google", "osm"],
        default="osm",
        help="Data provider (default: osm)"
    )
    
    parser.add_argument(
        "--google-api-key",
        help="Google Places API key (required for Google provider)"
    )
    
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dumaguete_cafes.csv"),
        help="Output CSV file path"
    )
    
    parser.add_argument(
        "--include-json",
        action="store_true",
        help="Also export JSON file with metadata"
    )
    
    parser.add_argument(
        "--min-quality",
        type=float,
        default=0.3,
        help="Minimum quality score (0.0-1.0)"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.provider == "google" and not args.google_api_key:
        console.print("[red]Error: Google API key is required for Google provider[/red]")
        console.print("Use: --google-api-key YOUR_KEY")
        sys.exit(1)
    
    console.print(Panel.fit(
        f"[bold blue]Dumaguete Cafe Dataset Builder[/bold blue]\n"
        f"Provider: {args.provider}\n"
        f"Target areas: {', '.join(DUMAGUETE_LOCATIONS.keys())}\n"
        f"Output: {args.output}",
        title="Starting Collection"
    ))
    
    try:
        # Collect cafes
        console.print("\n[bold]Step 1: Collecting cafe data...[/bold]")
        cafes = await collect_dumaguete_cafes(args.provider, args.google_api_key)
        
        if not cafes:
            console.print("[red]No cafes found. Please check your settings and try again.[/red]")
            sys.exit(1)
        
        console.print(f"[green]Collected {len(cafes)} cafes[/green]")
        
        # Remove duplicates
        console.print("\n[bold]Step 2: Removing duplicates...[/bold]")
        unique_cafes = remove_duplicates(cafes)
        console.print(f"[green]Removed {len(cafes) - len(unique_cafes)} duplicates[/green]")
        
        # Filter by quality
        console.print("\n[bold]Step 3: Filtering by quality...[/bold]")
        quality_cafes = [cafe for cafe in unique_cafes if cafe._calculate_quality() >= args.min_quality]
        console.print(f"[green]Kept {len(quality_cafes)} cafes above quality threshold[/green]")
        
        # Export data
        console.print("\n[bold]Step 4: Exporting data...[/bold]")
        export_to_csv(quality_cafes, args.output)
        
        if args.include_json:
            json_output = args.output.with_suffix('.json')
            export_to_json(quality_cafes, json_output)
        
        # Display summary
        console.print("\n")
        display_summary(quality_cafes)
        
        console.print(f"\n[bold green]✨ Successfully built Dumaguete cafe dataset![/bold green]")
        console.print(f"📄 Dataset saved to: {args.output}")
        console.print(f"📊 Total cafes: {len(quality_cafes)}")
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Build cancelled by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[red]Error: {str(e)}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
