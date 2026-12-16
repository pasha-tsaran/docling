"""Настройки Telegram, Pinecone и совместимого с OpenAI API."""

import logging
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "false")

PROXYAPI_URL = "https://api.proxyapi.ru/v1"
DIMENSION = 1536


def required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Заполните поле {name} в .env")
    return value


def model_settings(name: str, default: str) -> dict:
    from haystack.utils import Secret

    url = os.getenv("PROXYAPI_BASE_URL", "").strip().rstrip("/") or PROXYAPI_URL
    if url not in (PROXYAPI_URL, "https://api.proxyapi.ru/openai/v1"):
        raise ValueError("Разрешены только адреса ProxyAPI.")
    model = os.getenv(name, "").strip() or default
    if url == PROXYAPI_URL and "/" not in model:
        model = "openai/" + model
    required_setting("PROXYAPI_API_KEY")
    settings = {
        "api_base_url": url,
        "api_key": Secret.from_env_var("PROXYAPI_API_KEY"),
        "model": model,
        "timeout": 35,
        "max_retries": 1,
    }
    client_options = {"event_hooks": {"response": [log_response]}, "follow_redirects": False}
    settings["http_client_kwargs"] = client_options
    local_ip = os.getenv("PROXYAPI_LOCAL_IP", "").strip()
    if local_ip:
        # Выбор интерфейса только для синхронных обращений к ProxyAPI.
        client_options["transport"] = httpx.HTTPTransport(local_address=local_ip)
    return settings


def log_response(response: httpx.Response) -> None:
    url = response.request.url
    logging.getLogger(__name__).info(
        "ProxyAPI   %s%s  HTTP %s", url.host, url.path, response.status_code
    )


def embedding_settings() -> dict:
    return model_settings("EMBEDDING_MODEL", "text-embedding-3-small")


def chat_settings() -> dict:
    return model_settings("CHAT_MODEL", "gpt-4o-mini")
