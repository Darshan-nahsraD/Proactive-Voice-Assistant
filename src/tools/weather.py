"""Current weather from Open-Meteo, with GeoNames locations."""
import math

import httpx


async def weather(location: str) -> str:
    parts = [s.strip() for s in location.split(",")]
    if not 2 <= len(parts[0]) <= 80:
        raise ValueError("Please give a city name.")
    try:
        async with httpx.AsyncClient(timeout=6) as client:
            geo = await client.get("https://geocoding-api.open-meteo.com/v1/search",
                                   params={"name": parts[0], "count": 10, "language": "en"})
            geo.raise_for_status()
            for place in geo.json().get("results", []):
                regions = {str(place.get(key, "")).casefold()
                           for key in ("admin1", "country", "country_code")}
                if all(part.casefold() in regions for part in parts[1:]):
                    break
            else:
                return "Location not found. Please give a city and country."
            forecast = await client.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude": place["latitude"], "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
            })
            forecast.raise_for_status()
            now = forecast.json()["current"]
            temp, humidity, wind, precip = (float(now[key]) for key in (
                "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"))
            if not all(map(math.isfinite, (temp, humidity, wind, precip))):
                raise ValueError("Incomplete weather report")
            city = ", ".join(dict.fromkeys(filter(None, (place["name"], place.get("admin1"),
                                                         place.get("country")))))
            return (f"{city} currently has {temp:g} °C, {humidity:g}% humidity, "
                    f"wind {wind:g} km/h and {precip:g} mm precipitation. Source: Open-Meteo.")
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        raise RuntimeError("Current weather is unavailable. Please try again later.") from None
