"""Погода по названию города. Дата и время соответствуют месту прогноза."""

import logging

import requests
from haystack import component

logger = logging.getLogger(__name__)
CONDITIONS = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "туман с изморозью",
    51: "слабая морось",
    53: "морось",
    55: "сильная морось",
    56: "ледяная морось",
    57: "сильная ледяная морось",
    61: "небольшой дождь",
    63: "дождь",
    65: "сильный дождь",
    66: "ледяной дождь",
    67: "сильный ледяной дождь",
    71: "слабый снег",
    73: "снег",
    75: "сильный снег",
    77: "снежные зёрна",
    80: "небольшой ливень",
    81: "ливень",
    82: "сильный ливень",
    85: "снегопад",
    86: "сильный снегопад",
    95: "гроза",
    96: "гроза с градом",
    99: "гроза с сильным градом",
}


def get_json(url: str, **params) -> dict:
    response = requests.get(url, params=params, timeout=(5, 10))
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise TypeError("Ожидался JSON-объект")
    return data


@component
class WeatherTool:
    @component.output_types(report=str)
    def run(self, city: str, day: str = "now") -> dict:
        """Получить погоду в городе.

        :param city: Название города в именительном падеже, при необходимости с регионом.
        :param day: now для текущей погоды, today для прогноза на сегодня или tomorrow на завтра.
        """
        if not city.strip() or len(city) > 100:
            return {"report": "Уточни название города."}
        if day not in ("now", "today", "tomorrow"):
            return {"report": "Доступны только текущая погода и прогноз на сегодня или завтра."}
        try:
            locations = (
                get_json(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    name=city.strip(),
                    language="ru",
                    count=5,
                ).get("results")
                or []
            )
            if not locations:
                return {"report": "Город не найден. Уточни название и страну."}
            place = locations[0]
            if len(locations) > 1:
                other = locations[1]
                if (
                    other["name"] == place["name"]
                    and other.get("population", 0) > place.get("population", 0) * 0.3
                ):
                    return {
                        "report": "Есть несколько одноимённых городов. Уточни регион или страну."
                    }
            data = get_json(
                "https://api.open-meteo.com/v1/forecast",
                latitude=place["latitude"],
                longitude=place["longitude"],
                current="temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                daily="temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                forecast_days=2,
                wind_speed_unit="ms",
                timezone="auto",
            )
            location = ", ".join(filter(None, (place["name"], place.get("country"))))
            if day == "now":
                now = data["current"]
                condition = CONDITIONS.get(now["weather_code"], "")
                report = (
                    f"{location}, {now['time'].replace('T', ' ')} по местному времени. {condition}. "
                    f"{now['temperature_2m']:g} °C, ощущается как {now['apparent_temperature']:g} °C, "
                    f"ветер {now['wind_speed_10m']:g} м/с."
                )
            else:
                i = 1 if day == "tomorrow" else 0
                daily = data["daily"]
                condition = CONDITIONS.get(daily["weather_code"][i], "")
                report = (
                    f"{location}, {daily['time'][i]}. {condition}. "
                    f"От {daily['temperature_2m_min'][i]:g} до {daily['temperature_2m_max'][i]:g} °C. "
                    f"Максимальная вероятность осадков {daily['precipitation_probability_max'][i]:g}%."
                )
            logger.info("weather: получены данные Open-Meteo")
            return {"report": report + " Источник — Open-Meteo."}
        except (requests.RequestException, KeyError, ValueError, TypeError, IndexError) as error:
            logger.warning("weather: %s", type(error).__name__)
            return {"report": "Сервис погоды недоступен. Данных для прогноза нет."}
