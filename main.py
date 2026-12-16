"""Запуск Telegram-бота в режиме long polling."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import config
from bot.service import Service
from bot.telegram_bot import create_bot
from components.storage import Store

logger = logging.getLogger("bot")


def configure_logging() -> None:
    folder = Path(__file__).with_name("logs")
    folder.mkdir(exist_ok=True)
    file = RotatingFileHandler(
        folder / "bot.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"
    )
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[file, logging.StreamHandler()],
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in ("bot", "components", "config"):
        logging.getLogger(name).setLevel(logging.INFO)
    for name in ("httpx", "httpcore", "pinecone", "haystack", "docling", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main() -> None:
    token = config.required_setting("TELEGRAM_BOT_TOKEN")
    bot = create_bot(token, Service(Store.connect()))
    profile = bot.get_me()
    if bot.get_webhook_info().url:
        raise RuntimeError("У бота настроен webhook. Для polling нужен бот без webhook.")
    logger.info("Telegram   @%s запущен", profile.username)
    logger.info(
        "Haystack   %s и %s через ProxyAPI",
        config.embedding_settings()["model"],
        config.chat_settings()["model"],
    )
    bot.infinity_polling(allowed_updates=["message"], timeout=25, long_polling_timeout=20)


if __name__ == "__main__":
    configure_logging()
    try:
        main()
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    except Exception as error:  # noqa: BLE001 — не раскрываем ключи из исключений SDK
        raise SystemExit(
            f"Ошибка запуска ({type(error).__name__}). Проверьте настройки .env."
        ) from None
