"""
tools/weather.py — Weather tool (user-provided).

Weather condition is supplied directly by the user via the request body.
No external API or LLM call needed for weather data.
"""

from dataclasses import dataclass


# Typical temperature ranges per condition (used for rule engine)
_CONDITION_DEFAULTS = {
    "sunny":       {"temp_c": 32.0, "humidity": 40, "wind_kph": 10.0},
    "hot":         {"temp_c": 38.0, "humidity": 50, "wind_kph": 8.0},
    "warm":        {"temp_c": 26.0, "humidity": 55, "wind_kph": 12.0},
    "mild":        {"temp_c": 18.0, "humidity": 60, "wind_kph": 15.0},
    "cloudy":      {"temp_c": 16.0, "humidity": 70, "wind_kph": 18.0},
    "windy":       {"temp_c": 15.0, "humidity": 60, "wind_kph": 40.0},
    "rainy":       {"temp_c": 14.0, "humidity": 85, "wind_kph": 20.0},
    "stormy":      {"temp_c": 12.0, "humidity": 90, "wind_kph": 55.0},
    "cold":        {"temp_c": 5.0,  "humidity": 65, "wind_kph": 15.0},
    "snowy":       {"temp_c": -2.0, "humidity": 80, "wind_kph": 20.0},
}

WEATHER_OPTIONS = list(_CONDITION_DEFAULTS.keys())


@dataclass
class WeatherData:
    temp_c: float
    condition: str
    humidity: int
    wind_kph: float
    city: str

    def summary(self) -> str:
        return (
            f"{self.city}: {self.temp_c:.1f}°C, {self.condition}, "
            f"humidity {self.humidity}%, wind {self.wind_kph:.1f} km/h"
        )

    def to_dict(self) -> dict:
        return {
            "city": self.city,
            "temp_c": self.temp_c,
            "condition": self.condition,
            "humidity": self.humidity,
            "wind_kph": self.wind_kph,
        }


def build_weather(location: str, condition: str) -> WeatherData:
    """Build a WeatherData object from user-supplied condition."""
    key = condition.lower().strip()
    defaults = _CONDITION_DEFAULTS.get(key, _CONDITION_DEFAULTS["mild"])
    return WeatherData(
        temp_c=defaults["temp_c"],
        condition=key,
        humidity=defaults["humidity"],
        wind_kph=defaults["wind_kph"],
        city=location,
    )
