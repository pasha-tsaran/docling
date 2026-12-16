"""Личные чаты Telegram. Содержимое файлов не попадает в историю реплик."""

import logging
import time
from io import BytesIO

from telebot import TeleBot, types

from bot.service import Service
from components.animals import MAX_IMAGE_BYTES
from components.assistant_agent import Reply
from components.documents import InvalidUpload, check_upload

logger = logging.getLogger(__name__)
HELP = (
    "Пришли PDF, DOCX, PPTX, XLSX, CSV или Markdown до 15 МБ. Я кратко опишу файл, "
    "а потом отвечу на вопросы по нему. Например, «Какие разъёмы у этих двух моделей?»\n\n"
    "Я также могу проверить погоду, рассказать факт о кошках и разобрать фото собаки.\n\n"
    "Текст сообщений и фрагменты файлов хранятся в Pinecone. Для ответов и эмбеддингов "
    "использую ProxyAPI. Не присылай секреты.\n"
    "/memory — примеры сохранённых сообщений\n/clear — удалить память и файлы\n/help — помощь"
)


def send_reply(bot: TeleBot, chat_id: int, reply: Reply) -> None:
    text = reply.text
    if reply.photo:
        photo = BytesIO(reply.photo)
        photo.name = "dog.jpg"
        # Лимиты Telegram считаются в кодовых единицах UTF-16.
        split = 1000
        while len(text[:split].encode("utf-16-le")) > 2048:
            split -= 50
        bot.send_photo(chat_id, photo, caption=text[:split])
        text = text[split:]
    for offset in range(0, len(text), 2000):
        bot.send_message(chat_id, text[offset : offset + 2000])


def create_bot(token: str, service: Service) -> TeleBot:
    # Не допускаем перестановку последовательных реплик и команд очистки.
    bot = TeleBot(token, threaded=False)
    clear_until: dict[int, float] = {}

    @bot.message_handler(chat_types=["private"], content_types=["text", "photo", "document"])
    def handle(message: types.Message) -> None:
        user = message.from_user
        if not user or user.is_bot or message.via_bot or message.forward_origin:
            return
        chat_id = message.chat.id
        namespace = f"docling-v1-{user.id}"
        text = message.text or ""
        deadline = clear_until.pop(user.id, 0)
        try:
            if message.content_type == "document":
                upload = message.document
                filename = check_upload(upload.file_name or "", upload.file_size or 1)
                bot.send_message(
                    chat_id,
                    "Файл получен. Разбираю документ и сохраняю его в Pinecone. Это может занять несколько минут.",
                )
                file = bot.get_file(upload.file_id)
                data = bot.download_file(file.file_path)
                summary = service.upload(namespace, filename, data)
                reply = Reply(f"Готово, теперь можно обсудить {filename}.\n\n{summary}")
            elif message.content_type == "photo":
                image = message.photo[-1]
                if (image.file_size or 0) > MAX_IMAGE_BYTES:
                    reply = Reply("Пришли фото размером до 8 МБ.")
                else:
                    file = bot.get_file(image.file_id)
                    reply = service.photo(bot.download_file(file.file_path))
            elif not text.strip():
                return
            elif text.lstrip().startswith("/"):
                command = text.split()[0].split("@")[0].lower()
                if command == "/memory":
                    reply = Reply(service.memory(namespace))
                elif command == "/clear":
                    clear_until[user.id] = time.monotonic() + 60
                    reply = Reply(
                        "Чтобы удалить из Pinecone сообщения и файлы, отправь /clear_confirm следующим сообщением в течение минуты."
                    )
                elif command == "/clear_confirm":
                    if time.monotonic() < deadline:
                        service.store.clear(namespace)
                        reply = Reply("Твоя память очищена. Сообщения в Telegram останутся в чате.")
                    else:
                        reply = Reply("Память сохранена. Чтобы начать очистку, отправь /clear.")
                else:
                    reply = Reply(HELP)
            else:
                reply = service.ask(namespace, message.message_id, text)
        except Exception as error:  # noqa: BLE001 — изолируем сбой в одном чате
            cause = error
            while cause.__cause__:
                cause = cause.__cause__
            if isinstance(cause, InvalidUpload):
                reply = Reply(str(cause))
            else:
                logger.error("Ошибка обработки сообщения (%s)", type(cause).__name__)
                reply = Reply("Не удалось обработать запрос. Попробуй ещё раз чуть позже.")
        try:
            send_reply(bot, chat_id, reply)
            logger.info("Telegram   Ответ отправлен")
        except Exception as error:  # noqa: BLE001 — изолируем сбой в одном чате
            logger.error("Ошибка отправки в Telegram (%s)", type(error).__name__)

    return bot
