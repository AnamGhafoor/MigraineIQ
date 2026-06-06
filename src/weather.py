# src/weather.py
from __future__ import annotations

import os
import requests


def _aqi_label(aqi: int | None) -> str:
    """
    AQI labels (OpenWeather returns 1..5):
    1 Good, 2 Fair, 3 Moderate, 4 Poor, 5 Very Poor
    """
    if aqi is None:
        return "Unknown"
    return {
        1: "Good",
        2: "Fair",
        3: "Moderate",
        4: "Poor",
        5: "Very Poor",
    }.get(int(aqi), "Unknown")


def get_weather_and_aqi(city: str, api_key: str | None):
    """
    Returns ALWAYS 4 values:
      (temp_c: float | None, weather_desc: str, aqi: int | None, aqi_label: str)

    - Uses OpenWeather Current Weather API for temp + weather
    - Uses OpenWeather Air Pollution API for AQI
    - If api_key missing or any error: returns graceful defaults (no crash)
    """
    # graceful defaults (never crash the app)
    temp_c = None
    weather_desc = "Unavailable"
    aqi = None
    aqi_label = "Unknown"

    if not api_key:
        return temp_c, weather_desc, aqi, aqi_label

    try:
        # 1) Current weather -> to get coord + temp + weather
        w_url = "https://api.openweathermap.org/data/2.5/weather"
        w_params = {"q": city, "appid": api_key, "units": "metric"}
        w_res = requests.get(w_url, params=w_params, timeout=10)
        w_res.raise_for_status()
        w_data = w_res.json()

        temp_c = float(w_data["main"]["temp"])
        weather_desc = str(w_data["weather"][0]["description"]).title()

        lat = float(w_data["coord"]["lat"])
        lon = float(w_data["coord"]["lon"])

        # 2) Air pollution -> AQI (1..5)
        a_url = "https://api.openweathermap.org/data/2.5/air_pollution"
        a_params = {"lat": lat, "lon": lon, "appid": api_key}
        a_res = requests.get(a_url, params=a_params, timeout=10)
        a_res.raise_for_status()
        a_data = a_res.json()

        aqi = int(a_data["list"][0]["main"]["aqi"])
        aqi_label = _aqi_label(aqi)

        return temp_c, weather_desc, aqi, aqi_label

    except Exception:
        # Any network/API error -> still return 4 values safely
        return temp_c, weather_desc, aqi, aqi_label
