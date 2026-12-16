"""Один эмбеддинг на вопрос для поиска в документах и в переписке."""

from haystack import Pipeline
from haystack.components.embedders import OpenAITextEmbedder

from components.assistant_agent import Assistant
from components.storage import Context, Store
from config import embedding_settings


def build_generation(store: Store) -> Pipeline:
    pipeline = Pipeline()
    pipeline.add_component("query", OpenAITextEmbedder(**embedding_settings()))
    pipeline.add_component("context", Context(store))
    pipeline.add_component("assistant", Assistant())
    pipeline.connect("query.embedding", "context.embedding")
    pipeline.connect("context.documents", "assistant.documents")
    pipeline.connect("context.history", "assistant.history")
    pipeline.connect("context.text", "assistant.text")
    return pipeline
