import unittest
from unittest.mock import Mock, patch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import WeatherToolError, format_forecast_response, get_daily_forecast, validate_final_answer


class GetDailyForecastTests(unittest.TestCase):
    @patch("app.requests.get")
    def test_get_daily_forecast_parses_payload(self, mock_get):
        mock_response = Mock()
        mock_response.json.return_value = {
            "latitude": -23.55,
            "longitude": -46.63,
            "timezone": "America/Sao_Paulo",
            "timezone_abbreviation": "-03",
            "daily_units": {
                "time": "iso8601",
                "temperature_2m_max": "°C",
                "temperature_2m_min": "°C",
                "precipitation_sum": "mm",
            },
            "daily": {
                "time": ["2026-03-08", "2026-03-09"],
                "temperature_2m_max": [29.1, 28.7],
                "temperature_2m_min": [21.3, 20.9],
                "precipitation_sum": [2.4, 0.8],
            },
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result = get_daily_forecast(-23.55, -46.63, 2)

        self.assertTrue(result["ok"])
        self.assertEqual(result["request"]["forecast_days"], 2)
        self.assertEqual(result["days"][0]["date"], "2026-03-08")
        self.assertEqual(result["days"][1]["precipitation_sum"], 0.8)

    def test_invalid_latitude_raises(self):
        with self.assertRaises(WeatherToolError):
            get_daily_forecast(-200, -46.63, 2)

    def test_formatter_and_validator(self):
        tool_result = {
            "ok": True,
            "request": {
                "latitude": -23.55,
                "longitude": -46.63,
                "timezone": "America/Sao_Paulo",
            },
            "days": [
                {
                    "date": "2026-03-08",
                    "temperature_2m_max": 29.1,
                    "temperature_2m_min": 21.3,
                    "precipitation_sum": 2.4,
                    "units": {
                        "temperature_2m_max": "°C",
                        "temperature_2m_min": "°C",
                        "precipitation_sum": "mm",
                    },
                }
            ],
        }
        text = format_forecast_response(tool_result)
        self.assertIn("2026-03-08", text)
        self.assertTrue(validate_final_answer(text, tool_result))
        self.assertFalse(validate_final_answer("Resposta sem números", tool_result))


if __name__ == "__main__":
    unittest.main()
