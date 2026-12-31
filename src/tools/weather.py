"""Current weather from Open-Meteo, with GeoNames locations."""
import asyncio
import math

import httpx

# Everyday names that differ from the GeoNames country or ISO code.
ALIASES = {"usa": "us", "u.s.": "us", "u.s.a.": "us", "america": "us", "united states of america": "us",
           "uk": "gb", "u.k.": "gb", "great britain": "gb", "britain": "gb", "uae": "ae",
           "south korea": "kr", "turkey": "tr", "czech republic": "cz", "holland": "nl"}


async def _get(client, url, params) -> dict:
    """Retry once on a fresh connection. A single dropped request is common on Wi-Fi."""
    try:
        response = await client.get(url, params=params, timeout=4)
        if response.status_code < 500:
            response.raise_for_status()
            return response.json()
    except httpx.TransportError:
        pass
    await asyncio.sleep(0.2)
    response = await client.get(url, params=params, timeout=7)
    response.raise_for_status()
    return response.json()


async def weather(location: str) -> str:
    parts = [s.strip() for s in location.split(",")]
    if not 2 <= len(parts[0]) <= 80:
        raise ValueError("Please give a city name.")
    try:
        async with httpx.AsyncClient() as client:
            found = await _get(client, "https://geocoding-api.open-meteo.com/v1/search",
                               {"name": parts[0], "count": 10, "language": "en"})
            for place in found.get("results", []):
                regions = {str(place.get(key, "")).casefold()
                           for key in ("admin1", "country", "country_code")}
                if all({p := part.casefold(), ALIASES.get(p, p)} & regions for part in parts[1:]):
                    break
            else:
                return "Location not found. Please give a city and country."
            forecast = await _get(client, "https://api.open-meteo.com/v1/forecast", {
                "latitude": place["latitude"], "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
            })
            now = forecast["current"]
            temp, humidity, wind, precip = (float(now[key]) for key in (
                "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"))
            if not all(map(math.isfinite, (temp, humidity, wind, precip))):
                raise ValueError("Incomplete weather report")
            city = ", ".join(dict.fromkeys(filter(None, (place["name"], place.get("admin1"),
                                                         place.get("country")))))
            return (f"{city} currently has {temp:g} °C, {humidity:g}% humidity, "
                    f"wind {wind:g} km/h and {precip:g} mm precipitation. Source: Open-Meteo.")
    except httpx.TransportError as exc:
        print(f"[weather] {type(exc).__name__} after two tries", flush=True)
        raise RuntimeError("I could not reach the weather service. Check the internet connection "
                           "and ask again.") from None
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        raise RuntimeError("Current weather is unavailable. Please try again later.") from None
