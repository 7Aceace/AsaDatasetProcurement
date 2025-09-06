#!/usr/bin/env python3
"""
Debug script to test Google Places API calls and identify issues.
"""

import asyncio
import json
import httpx
from rich.console import Console

console = Console()

async def test_google_places_api(api_key: str):
    """Test Google Places API with various parameters to identify issues."""
    
    # Test coordinates - Dumaguete City center
    lat, lng = 9.3068, 123.3054
    
    console.print(f"[blue]Testing Google Places API for Dumaguete City[/blue]")
    console.print(f"Coordinates: {lat}, {lng}")
    console.print(f"API Key: {api_key[:10]}...{api_key[-4:]}")
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        
        # Test 1: Basic nearby search
        console.print(f"\n[yellow]Test 1: Basic nearby search[/yellow]")
        url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
        params = {
            "location": f"{lat},{lng}",
            "radius": 2000,  # 2km
            "type": "cafe",
            "key": api_key
        }
        
        try:
            response = await client.get(url, params=params)
            console.print(f"Status Code: {response.status_code}")
            
            data = response.json()
            console.print(f"Response Status: {data.get('status')}")
            console.print(f"Results Count: {len(data.get('results', []))}")
            
            if data.get('error_message'):
                console.print(f"[red]Error Message: {data['error_message']}[/red]")
                
            # Show first few results
            results = data.get('results', [])
            if results:
                console.print(f"\n[green]Sample Results:[/green]")
                for i, result in enumerate(results[:3]):
                    console.print(f"  {i+1}. {result.get('name')} - {result.get('vicinity')}")
            else:
                console.print("[red]No results found[/red]")
                
        except Exception as e:
            console.print(f"[red]Request Error: {str(e)}[/red]")
        
        # Test 2: Text search
        console.print(f"\n[yellow]Test 2: Text search for 'cafe dumaguete'[/yellow]")
        url = "https://maps.googleapis.com/maps/api/place/textsearch/json"
        params = {
            "query": "cafe dumaguete",
            "key": api_key
        }
        
        try:
            response = await client.get(url, params=params)
            data = response.json()
            console.print(f"Status Code: {response.status_code}")
            console.print(f"Response Status: {data.get('status')}")
            console.print(f"Results Count: {len(data.get('results', []))}")
            
            results = data.get('results', [])
            if results:
                console.print(f"\n[green]Sample Text Search Results:[/green]")
                for i, result in enumerate(results[:5]):
                    console.print(f"  {i+1}. {result.get('name')} - {result.get('formatted_address')}")
            
        except Exception as e:
            console.print(f"[red]Text Search Error: {str(e)}[/red]")
            
        # Test 3: Nearby search with keyword
        console.print(f"\n[yellow]Test 3: Nearby search with keyword 'coffee'[/yellow]")
        url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
        params = {
            "location": f"{lat},{lng}",
            "radius": 5000,  # Larger radius
            "keyword": "coffee",
            "key": api_key
        }
        
        try:
            response = await client.get(url, params=params)
            data = response.json()
            console.print(f"Status Code: {response.status_code}")
            console.print(f"Response Status: {data.get('status')}")
            console.print(f"Results Count: {len(data.get('results', []))}")
            
            if data.get('results'):
                console.print(f"\n[green]Coffee Search Results:[/green]")
                for i, result in enumerate(data['results'][:3]):
                    console.print(f"  {i+1}. {result.get('name')} - Types: {result.get('types')}")
            
        except Exception as e:
            console.print(f"[red]Keyword Search Error: {str(e)}[/red]")
            
        # Test 4: Different location - try broader search
        console.print(f"\n[yellow]Test 4: Broader search around Philippines[/yellow]")
        ph_lat, ph_lng = 14.5995, 120.9842  # Manila for comparison
        params = {
            "location": f"{ph_lat},{ph_lng}",
            "radius": 5000,
            "type": "cafe",
            "key": api_key
        }
        
        try:
            response = await client.get(url, params=params)
            data = response.json()
            console.print(f"Manila Results Count: {len(data.get('results', []))}")
            console.print(f"This confirms if API key works in general")
            
        except Exception as e:
            console.print(f"[red]Manila Test Error: {str(e)}[/red]")

async def main():
    """Main debug function."""
    import sys
    
    if len(sys.argv) != 2:
        console.print("[red]Usage: python debug_google_api.py YOUR_API_KEY[/red]")
        sys.exit(1)
    
    api_key = sys.argv[1]
    await test_google_places_api(api_key)

if __name__ == "__main__":
    asyncio.run(main())
