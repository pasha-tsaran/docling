"""Локальные проверки без токенов, сетевых запросов и записи в Pinecone."""

import os
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import requests
from PIL import Image
from telebot import types

import config
from bot.telegram_bot import create_bot, send_reply
from components.animals import CatFactTool, DogAnalyzer, DogPhoto, normalize_photo
from components.assistant_agent import Assistant, Reply
from components.weather import WeatherTool


def incoming(text=None, uid=42, mid=10, *, is_bot=False, chat_type="private", **extra):
    message = {
        "message_id": mid,
        "date": 1700000000,
        "from": {"id": uid, "is_bot": is_bot, "first_name": "Иван", "last_name": "Иванов"},
        "chat": {"id": uid, "type": chat_type},
        **extra,
    }
    if text is not None:
        message["text"] = text
    return types.Message.de_json(message)


class TelegramTests(unittest.TestCase):
    def setUp(self):
        self.agent = Mock()
        self.agent.ask.return_value = Reply("Ответ")
        self.bot = create_bot("123:test", self.agent)
        self.bot.send_message = Mock()
        self.bot.send_photo = Mock()

    def test_only_incoming_text_and_personal_namespace(self):
        text = "  Какая у меня погода?  "
        self.bot.process_new_messages([incoming(text), incoming("Привет", 43)])
        self.assertEqual(
            self.agent.ask.call_args_list,
            [
                call("docling-v1-42", 10, text),
                call("docling-v1-43", 10, "Привет"),
            ],
        )
        self.bot.send_message.assert_any_call(42, "Ответ")

    def test_ignore_group_forwarded_bot_and_blank(self):
        self.bot.process_new_messages(
            [
                incoming("Привет", is_bot=True),
                incoming("Привет", chat_type="group"),
                incoming("  "),
                incoming(
                    "Чужая реплика",
                    forward_origin={
                        "type": "hidden_user",
                        "sender_user_name": "Друг",
                        "date": 1700000000,
                    },
                ),
            ]
        )
        self.agent.ask.assert_not_called()

    def test_commands_not_written(self):
        self.agent.memory.return_value = "Москва"
        for command in ["/start", "/help", "/memory", "/unknown", "/clear"]:
            self.bot.process_new_messages([incoming(command)])
        self.agent.store.clear.assert_not_called()
        self.bot.process_new_messages([incoming("/clear_confirm")])
        self.agent.store.clear.assert_called_once_with("docling-v1-42")
        self.agent.ask.assert_not_called()

    def test_clear_requires_recent_request_from_same_user(self):
        self.bot.process_new_messages([incoming("/clear"), incoming("/clear_confirm", uid=43)])
        self.bot.process_new_messages([incoming("/help"), incoming("/clear_confirm")])
        with patch("bot.telegram_bot.time.monotonic", return_value=100):
            self.bot.process_new_messages([incoming("/clear")])
        with patch("bot.telegram_bot.time.monotonic", return_value=161):
            self.bot.process_new_messages([incoming("/clear_confirm")])
        self.agent.store.clear.assert_not_called()

    def test_photo_with_caption_never_enters_history(self):
        self.bot.get_file = Mock(return_value=SimpleNamespace(file_path="test.jpg"))
        self.bot.download_file = Mock(return_value=b"photo")
        self.agent.photo.return_value = Reply("Похожа на корги", b"compressed")
        self.bot.process_new_messages(
            [
                incoming(
                    caption="Это мой пёс",
                    photo=[
                        {
                            "file_id": "id",
                            "file_unique_id": "unique",
                            "width": 80,
                            "height": 80,
                        }
                    ],
                )
            ]
        )
        self.agent.ask.assert_not_called()
        self.agent.photo.assert_called_once_with(b"photo")
        self.assertEqual(self.bot.send_photo.call_args.kwargs["caption"], "Похожа на корги")
        self.assertEqual(self.bot.send_photo.call_args.args[1].getvalue(), b"compressed")

    def test_long_caption_keeps_all_text(self):
        text = "🐕" * 2800
        send_reply(self.bot, 42, Reply(text, b"photo"))
        caption = self.bot.send_photo.call_args.kwargs["caption"]
        self.assertLessEqual(len(caption.encode("utf-16-le")), 2048)
        tail = "".join(c.args[1] for c in self.bot.send_message.call_args_list)
        self.assertEqual(caption + tail, text)

    def test_document_status_summary_and_separation(self):
        self.bot.get_file = Mock(return_value=SimpleNamespace(file_path="test.pdf"))
        self.bot.download_file = Mock(return_value=b"data")
        self.agent.upload.return_value = "В файле приведена схема."
        upload = {"file_name": "a.pdf", "file_id": "id", "file_unique_id": "uniq", "file_size": 4}
        self.bot.process_new_messages([incoming(caption="подпись", document=upload)])
        self.agent.upload.assert_called_once_with("docling-v1-42", "a.pdf", b"data")
        self.agent.ask.assert_not_called()
        sent = [c.args[1] for c in self.bot.send_message.call_args_list]
        self.assertIn("Файл получен", sent[0])
        self.assertIn("В файле приведена схема.", sent[-1])

    def test_reject_oversized_and_unknown_before_download(self):
        self.bot.get_file = Mock()
        for filename, size in [("a.pdf", 16 * 1024**2), ("a.exe", 1)]:
            upload = {
                "file_name": filename,
                "file_id": "i",
                "file_unique_id": "u",
                "file_size": size,
            }
            self.bot.process_new_messages([incoming(document=upload)])
        self.bot.get_file.assert_not_called()
        self.agent.upload.assert_not_called()


class ToolTests(unittest.TestCase):
    @patch.dict(os.environ, {"PROXYAPI_API_KEY": "test-key"}, clear=True)
    def test_tools_registered_and_proxy_prefix(self):
        assistant = Assistant()
        self.assertEqual(
            {tool.name for tool in assistant.agent.tools}, {"weather", "cat_fact", "dog_photo"}
        )
        self.assertEqual(assistant.vision.model, "openai/gpt-4o-mini")
        os.environ["PROXYAPI_BASE_URL"] = "https://api.proxyapi.ru/openai/v1/"
        self.assertEqual(config.model_settings("CHAT_MODEL", "gpt-4o-mini")["model"], "gpt-4o-mini")

    @patch("components.weather.get_json")
    def test_forecast_uses_local_tomorrow(self, get_json):
        get_json.side_effect = [
            {"results": [{"name": "Казань", "latitude": 55.8, "longitude": 49.1}]},
            {
                "daily": {
                    "time": ["2026-03-15", "2026-03-16"],
                    "temperature_2m_min": [0, -4],
                    "temperature_2m_max": [4, 3],
                    "precipitation_probability_max": [30, 65],
                    "weather_code": [3, 73],
                }
            },
        ]
        result = WeatherTool().run("Казань", "tomorrow")["report"]
        self.assertIn("2026-03-16", result)
        self.assertIn("65%", result)
        self.assertIn("снег", result)
        self.assertEqual(get_json.call_args.kwargs["timezone"], "auto")

    @patch("components.weather.get_json", return_value={})
    def test_missing_city_not_invented(self, get_json):
        self.assertIn("не найден", WeatherTool().run("НетГорода")["report"])
        self.assertEqual(get_json.call_count, 1)

    @patch("components.weather.get_json", side_effect=requests.Timeout())
    def test_no_fake_weather_on_timeout(self, _):
        with self.assertLogs("components.weather", level="WARNING"):
            self.assertIn("недоступен", WeatherTool().run("Москва")["report"])

    @patch("components.animals.get_json", return_value={"fact": "Cats purr."})
    def test_cat_fact_comes_from_api(self, fetch):
        self.assertEqual(CatFactTool().run(), {"fact": "Cats purr."})
        fetch.assert_called_once_with("https://catfact.ninja/fact")

    @patch("components.animals.get_json", return_value={"message": "https://example.com/image.jpg"})
    @patch("components.animals.requests.get")
    def test_dog_rejects_unexpected_host(self, fetch, _):
        with self.assertRaises(ValueError):
            DogPhoto().run()
        fetch.assert_not_called()

    def test_vision_receives_same_photo_as_telegram(self):
        import base64

        buf = BytesIO()
        Image.new("RGB", (40, 30), "green").save(buf, "PNG")
        photo = normalize_photo(buf.getvalue())
        vision = Mock()
        vision.run.return_value = {"replies": [SimpleNamespace(text="Собаки нет")]}
        result = DogAnalyzer(vision).run(photo)
        message = vision.run.call_args.kwargs["messages"][0]
        self.assertEqual(base64.b64decode(message.images[0].base64_image), result["photo"])
        self.assertEqual(result["description"], "Собаки нет")


if __name__ == "__main__":
    unittest.main()
