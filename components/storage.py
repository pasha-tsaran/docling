"""Чтение и запись структурированных фрагментов и отдельной памяти чата."""

import logging

from haystack import Document, component
from pinecone import DenseVectorField, Pinecone
from pinecone.errors import NotFoundError

from config import DIMENSION, required_setting

logger = logging.getLogger(__name__)
FILE_FIELDS = ["text", "filename", "pages", "chunk", "heading", "checksum", "kind"]


class Store:
    def __init__(self, index, vector_field: str | None = None):
        self.index = index
        self.vector_field = vector_field

    @classmethod
    def connect(cls) -> "Store":
        pc = Pinecone(api_key=required_setting("PINECONE_API_KEY"))
        description = pc.indexes.describe(required_setting("PINECONE_INDEX_NAME"))
        if not description.status.ready or not description.host:
            raise RuntimeError("Индекс Pinecone ещё не готов.")
        fields = description.schema.fields
        dense = [name for name, field in fields.items() if isinstance(field, DenseVectorField)]
        if len(dense) != 1 or any(getattr(field, "embed", None) for field in fields.values()):
            raise ValueError("Нужен один dense_vector без встроенной модели Pinecone.")
        field = fields[dense[0]]
        if field.metric != "cosine" or field.dimension != DIMENSION:
            raise ValueError(f"Нужен индекс Pinecone с метрикой cosine и размерностью {DIMENSION}.")
        logger.info("Pinecone   Индекс готов, cosine, %d измерений", DIMENSION)
        return cls(pc.index(host=description.host), None if dense[0] == "_dense" else dense[0])

    def search(self, namespace: str, vector: list[float], *, files: bool) -> list[Document]:
        if len(vector) != DIMENSION:
            raise ValueError("Неверная размерность вектора")
        fields = FILE_FIELDS if files else ["text"]
        top_k = 12 if files else 6
        try:
            if self.vector_field:
                result = self.index.documents.search(
                    namespace=namespace,
                    score_by=[
                        {"type": "dense_vector", "field": self.vector_field, "values": vector}
                    ],
                    top_k=top_k,
                    include_fields=fields,
                )
                rows = [(m.id, {k: m.get(k) for k in fields}) for m in result.matches]
            else:
                result = self.index.query(
                    namespace=namespace, vector=vector, top_k=top_k, include_metadata=True
                )
                rows = [(m.id, dict(m.metadata or {})) for m in result.matches]
        except NotFoundError:
            return []
        return [
            Document(id=key, content=data.pop("text"), meta=data)
            for key, data in rows
            if data.get("text")
        ]

    def write(self, namespace: str, documents: list[Document]) -> None:
        if not documents or any(len(d.embedding or []) != DIMENSION for d in documents):
            raise ValueError("Не для всех фрагментов получены эмбеддинги")
        for start in range(0, len(documents), 32):
            batch = documents[start : start + 32]
            if self.vector_field:
                self.index.documents.upsert(
                    namespace=namespace,
                    documents=[
                        {"_id": d.id, self.vector_field: d.embedding, "text": d.content, **d.meta}
                        for d in batch
                    ],
                )
            else:
                self.index.upsert(
                    namespace=namespace,
                    vectors=[
                        {
                            "id": d.id,
                            "values": d.embedding,
                            "metadata": {"text": d.content, **d.meta},
                        }
                        for d in batch
                    ],
                )

    def clear(self, namespace: str) -> None:
        for suffix in ("-chat", "-files"):
            try:
                self.index.namespaces.delete(name=namespace + suffix)
            except NotFoundError:
                pass


@component
class FileWriter:
    def __init__(self, store: Store):
        self.store = store

    @component.output_types(documents=list[Document])
    def run(self, namespace: str, documents: list[Document]) -> dict:
        self.store.write(namespace + "-files", documents)
        logger.info("Pinecone   Записано фрагментов — %d", len(documents))
        return {"documents": documents}


@component
class Context:
    def __init__(self, store: Store):
        self.store = store

    @component.output_types(history=list[str], documents=list[Document], text=str)
    def run(self, namespace: str, embedding: list[float], text: str, message_id: int) -> dict:
        if not text.strip() or text.lstrip().startswith("/") or message_id <= 0:
            raise ValueError("Ожидался текст пользователя")
        key = f"{message_id:020d}"
        chat = namespace + "-chat"
        messages = self.store.search(chat, embedding, files=False)
        history = [m.content for m in sorted(messages, key=lambda m: m.id) if m.id < key]
        documents = self.store.search(namespace + "-files", embedding, files=True)
        self.store.write(chat, [Document(id=key, content=text, embedding=embedding)])
        logger.info(
            "Pinecone   Найдено фрагментов — %d, файлов — %d, реплик — %d",
            len(documents),
            len({d.meta["checksum"] for d in documents}),
            len(history),
        )
        return {"history": history, "documents": documents, "text": text}
