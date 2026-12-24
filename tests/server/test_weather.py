"""Tests for get_weather: geocoding choice, local weather zone, AccuWeather source."""

from __future__ import annotations

import json
from typing import Any

import httpx

from ultron.server import ultron_brain as b

TORONTO_ON = {
    "name": "Toronto",
    "latitude": 43.65333,
    "longitude": -79.38389,
    "feature_code": "PPLA",
    "country_code": "CA",
    "admin1": "Ontario",
    "country": "Canada",
    "population": 2794356,
}
TORONTO_OH = {
    "name": "Toronto",
    "latitude": 40.46423,
    "longitude": -80.60091,
    "feature_code": "PPL",
    "country_code": "US",
    "admin1": "Ohio",
    "country": "United States",
    "population": 4882,
}
FORECAST = {
    "current": {
        "time": "2026-12-24T01:00",
        "temperature_2m": 11.0,
        "apparent_temperature": 10.6,
        "relative_humidity_2m": 85,
        "weather_code": 3,
        "wind_speed_10m": 0.8,
    },
    "daily": {
        "temperature_2m_max": [12.5, 0.8],
        "temperature_2m_min": [-0.4, -2.3],
        "precipitation_probability_max": [65, 10],
        "weather_code": [53, 3],
    },
}


class _Resp:
    def __init__(self, payload: Any, status: int = 200, text: str = "") -> None:
        self._payload = payload
        self.status_code = status
        self.text = text or json.dumps(payload)

    def json(self) -> Any:
        return self._payload


def _fake_httpx(
    geocode_results: list[dict[str, Any]],
    forecast: dict[str, Any] | None = None,
    geo_errors_on: set[str] | None = None,
) -> Any:
    def get(
        url: str,
        params: Any = None,
        timeout: Any = None,
        headers: Any = None,
        **kw: Any,
    ):
        if "geocoding-api.open-meteo.com" in url:
            return _Resp({"results": list(geocode_results)})
        if "api.open-meteo.com" in url:
            return _Resp(forecast if forecast is not None else FORECAST)
        if geo_errors_on and any(h in url for h in geo_errors_on):
            raise httpx.ConnectError(f"blocked {url}")
        return _Resp({})

    return get


class TestPickBestGeocode:
    def test_toronto_picks_canada_highest_population(self) -> None:
        best = b._pick_best_geocode({"results": [TORONTO_OH, TORONTO_ON]}, "Toronto")
        assert best is not None
        assert best["country"] == "Canada"
        assert best["population"] == 2794356

    def test_place_not_found_returns_none(self) -> None:
        assert b._pick_best_geocode({"results": []}, "Nowhere") is None

    def test_non_exact_match_falls_back_to_populated_place(self) -> None:
        forest = {
            "name": "Somewhere Forest",
            "feature_code": "FRST",
            "population": 5,
            "country": "CA",
        }
        town = {
            "name": "Somewhere",
            "feature_code": "PPLC",
            "population": 1000,
            "country": "CA",
        }
        best = b._pick_best_geocode({"results": [forest, town]}, "Unknown")
        assert best is town


class TestGetWeather:
    def test_toronto_returns_celsius_from_open_meteo(self, monkeypatch) -> None:
        monkeypatch.delenv("ULTRON_HOME_CITY", raising=False)
        monkeypatch.delenv("ULTRON_WEATHER_SOURCE", raising=False)
        monkeypatch.setattr(b.httpx, "get", _fake_httpx([TORONTO_OH, TORONTO_ON]))
        out = b.get_weather("Toronto")
        assert out["place"] == "Toronto, Ontario, Canada"
        assert out["units"] == "celsius"
        assert out["source"] == "open-meteo"
        assert out["local_zone"] is False
        assert out["observed_at"] == "2026-12-24T01:00"
        assert out["now"]["temp_c"] == 11.0
        assert out["now"]["feels_like_c"] == 10.6
        assert out["today"]["max_c"] == 12.5
        assert out["tomorrow"]["min_c"] == -2.3

    def test_not_found(self, monkeypatch) -> None:
        monkeypatch.setattr(b.httpx, "get", _fake_httpx([]))
        out = b.get_weather("Nowherevillexyz")
        assert "error" in out
        assert "Nowherevillexyz" in out["error"]

    def test_empty_location_uses_home_city_env(self, monkeypatch) -> None:
        monkeypatch.setenv("ULTRON_HOME_CITY", "Toronto")
        monkeypatch.delenv("ULTRON_WEATHER_SOURCE", raising=False)
        monkeypatch.setattr(b.httpx, "get", _fake_httpx([TORONTO_ON]))
        out = b.get_weather("")
        assert out["place"] == "Toronto, Ontario, Canada"
        assert out["local_zone"] is True
        assert out["now"]["temp_c"] == 11.0

    def test_empty_location_uses_ip_geolocation(self, monkeypatch) -> None:
        monkeypatch.delenv("ULTRON_HOME_CITY", raising=False)
        seen: list[str] = []

        def get(url, params=None, timeout=None, headers=None, **kw):
            seen.append(url)
            if "geocoding-api.open-meteo.com" in url:
                return _Resp({"results": [TORONTO_ON]})
            if "api.open-meteo.com" in url:
                return _Resp(FORECAST)
            if "ipwho.is" in url:
                return _Resp({"success": True, "city": "Toronto"})
            return _Resp({"error": True}, status=429)

        monkeypatch.setattr(b.httpx, "get", get)
        out = b.get_weather("")
        assert out["place"] == "Toronto, Ontario, Canada"
        assert out["local_zone"] is True
        assert any("ipwho.is" in u for u in seen)

    def test_empty_location_falls_back_to_timezone_city(self, monkeypatch) -> None:
        monkeypatch.delenv("ULTRON_HOME_CITY", raising=False)
        monkeypatch.setattr(
            b, "_local_weather_city", lambda: b._TZ_CITY.get("America/Toronto", "")
        )
        monkeypatch.setattr(b.httpx, "get", _fake_httpx([TORONTO_ON]))
        out = b.get_weather("")
        assert out["place"] == "Toronto, Ontario, Canada"
        assert out["local_zone"] is True

    def test_no_local_city_returns_clear_error(self, monkeypatch) -> None:
        monkeypatch.delenv("ULTRON_HOME_CITY", raising=False)
        monkeypatch.setattr(b, "_local_weather_city", lambda: "")
        out = b.get_weather("")
        assert "error" in out
        assert "ULTRON_HOME_CITY" in out["error"]

    def test_accuweather_source_used_when_configured(self, monkeypatch) -> None:
        monkeypatch.setenv("ULTRON_WEATHER_SOURCE", "accuweather")
        monkeypatch.delenv("ULTRON_HOME_CITY", raising=False)

        def get(url, params=None, timeout=None, headers=None, **kw):
            seen.append(url)
            if "accuweather.com" in url:
                return _Resp(
                    {},
                    status=200,
                    text='window.__data={"temp":10,"realfeel":5};',
                )
            if "geocoding-api.open-meteo.com" in url:
                return _Resp({"results": [TORONTO_ON]})
            if "api.open-meteo.com" in url:
                return _Resp(FORECAST)
            return _Resp({})

        seen: list[str] = []
        monkeypatch.setattr(b.httpx, "get", get)
        out = b.get_weather("Toronto")
        assert out["source"] == "accuweather"
        assert out["now"]["temp_c"] == 10.0
        assert out["now"]["feels_like_c"] == 5.0
        assert any("accuweather.com" in u for u in seen)

    def test_accuweather_403_falls_back_to_open_meteo(self, monkeypatch) -> None:
        monkeypatch.setenv("ULTRON_WEATHER_SOURCE", "accuweather")
        monkeypatch.delenv("ULTRON_HOME_CITY", raising=False)

        def get(url, params=None, timeout=None, headers=None, **kw):
            if "accuweather.com" in url:
                return _Resp({}, status=403, text="Access Denied")
            if "geocoding-api.open-meteo.com" in url:
                return _Resp({"results": [TORONTO_ON]})
            if "api.open-meteo.com" in url:
                return _Resp(FORECAST)
            return _Resp({})

        monkeypatch.setattr(b.httpx, "get", get)
        out = b.get_weather("Toronto")
        assert out["source"] == "open-meteo"
        assert out["now"]["temp_c"] == 11.0

    def test_forecast_error_is_reported_not_raised(self, monkeypatch) -> None:
        def get(url, params=None, timeout=None, headers=None, **kw):
            if "geocoding-api.open-meteo.com" in url:
                return _Resp({"results": [TORONTO_ON]})
            raise httpx.ConnectError("down")

        monkeypatch.setattr(b.httpx, "get", get)
        out = b.get_weather("Toronto")
        assert "error" in out


class TestAccuWeatherParser:
    def test_parses_temp_and_realfeel(self) -> None:
        html = '{"temp":10,"realfeel":5,"word":"x"}'
        assert b._parse_accuweather_weather(html) == {
            "temp_c": 10.0,
            "feels_like_c": 5.0,
        }

    def test_returns_none_without_numbers(self) -> None:
        assert b._parse_accuweather_weather("<html>Access Denied</html>") is None


class TestToolSchema:
    def test_location_is_optional_in_the_tool_schema(self) -> None:
        tool = next(t for t in b.TOOLS if t["function"]["name"] == "get_weather")
        params = tool["function"]["parameters"]
        assert params.get("required", []) == []
        assert "local weather zone" in tool["function"]["description"]
