#!/usr/bin/env python3
"""
Simple Google Places API test for Dumaguete
"""

import asyncio
import httpx
from rich.console import Console

console = Console()

async def test_simple_google_api():
    """Simple test of Google Places API"""
    
    api_key = "AIzaSyDEgv0ID-jpMUwYebOZmEucNAwve3moBB0"
    
    # Dumaguete coordinates
    lat, lng = 9.3068, 123.3054
    
    console.print(f"[blue]Testing Google Places API[/blue]")
    console.print(f"Location: Dumaguete City ({lat}, {lng})")
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        
        # Test 1: Simple nearby search
        url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
        params = {
            "location": f"{lat},{lng}",
            "radius": 5000,  # 5km radius
            "type": "cafe",
            "key": api_key
        }
        
        try:
            console.print(f"[yellow]Making API request...[/yellow]")
            response = await client.get(url, params=params)
            
            console.print(f"Status Code: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                console.print(f"API Status: {data.get('status')}")
                console.print(f"Error Message: {data.get('error_message', 'None')}")
                console.print(f"Results: {len(data.get('results', []))}")
                
                # Show some results
                results = data.get('results', [])
                if results:
                    console.print(f"\n[green]Found cafes:[/green]")
                    for i, result in enumerate(results[:5]):
                        name = result.get('name', 'Unknown')
                        vicinity = result.get('vicinity', 'Unknown location')
                        console.print(f"  {i+1}. {name} - {vicinity}")
                else:
                    console.print(f"[red]No cafes found in results[/red]")
                    
            else:
                console.print(f"[red]HTTP Error: {response.status_code}[/red]")
                console.print(f"Response: {response.text}")
                
        except Exception as e:
            console.print(f"[red]Request failed: {str(e)}[/red]")

if __name__ == "__main__":
    asyncio.run(test_simple_google_api())
