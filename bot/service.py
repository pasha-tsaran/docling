"""Точки входа в пайплайны для личного чата."""

from components.assistant_agent import Reply
from components.storage import Store
from pipelines.generation import build_generation
from pipelines.ingestion import build_ingestion


class Service:
    def __init__(self, store: Store):
        self.store = store
        self.ingestion = build_ingestion(store)
        self.generation = build_generation(store)

    def upload(self, namespace: str, filename: str, data: bytes) -> str:
        result = self.ingestion.run(
            {
                "reader": {"filename": filename, "data": data},
                "writer": {"namespace": namespace},
            }
        )
        return result["summary"]["summary"]

    def ask(self, namespace: str, message_id: int, text: str) -> Reply:
        result = self.generation.run(
            {
                "query": {"text": text},
                "context": {"namespace": namespace, "message_id": message_id, "text": text},
            }
        )
        return result["assistant"]["reply"]

    def photo(self, raw: bytes) -> Reply:
        return self.generation.get_component("assistant").analyze_upload(raw)

    def memory(self, namespace: str) -> str:
        vector = self.generation.get_component("query").run(text="Что известно обо мне?")[
            "embedding"
        ]
        matches = self.store.search(namespace + "-chat", vector, files=False)
        return "\n".join("• " + m.content[:350] for m in matches) or "Память пока пуста."
