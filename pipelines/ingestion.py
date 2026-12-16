"""Загрузка файла → Docling → ProxyAPI → Pinecone → резюме."""

from haystack import Pipeline
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator

from components.documents import DoclingReader
from components.storage import FileWriter, Store
from components.summary import Summary
from config import chat_settings, embedding_settings


def build_ingestion(store: Store) -> Pipeline:
    pipeline = Pipeline()
    pipeline.add_component("reader", DoclingReader())
    pipeline.add_component(
        "embedder",
        OpenAIDocumentEmbedder(
            **embedding_settings(),
            meta_fields_to_embed=["filename"],
            batch_size=24,
            progress_bar=False,
            raise_on_failure=True,
        ),
    )
    pipeline.add_component("writer", FileWriter(store))
    pipeline.add_component(
        "summary",
        Summary(
            OpenAIChatGenerator(
                **chat_settings(),
                generation_kwargs={"temperature": 0.1},
            )
        ),
    )
    pipeline.connect("reader.documents", "embedder.documents")
    pipeline.connect("embedder.documents", "writer.documents")
    pipeline.connect("writer.documents", "summary.documents")
    return pipeline
