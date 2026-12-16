import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from haystack import Document
from pinecone.errors import NotFoundError

import config
from bot.service import Service
from components.assistant_agent import with_sources
from components.documents import DoclingReader, InvalidUpload, check_upload
from components.storage import Context, FileWriter, Store
from components.summary import Summary

VECTOR = [0.01] * 1536


class FileTests(unittest.TestCase):
    def setUp(self):
        self.reader = DoclingReader()
        self.reader.chunker = Mock()
        item = SimpleNamespace(
            label=SimpleNamespace(value="table"),
            prov=[SimpleNamespace(page_no=p) for p in (4, 3, 4)],
        )
        meta = SimpleNamespace(headings=["Ports"], doc_items=[item])
        self.reader.chunker.chunk.return_value = [SimpleNamespace(meta=meta, text="HDMI")]
        self.reader.chunker.contextualize.return_value = "Ports\nHDMI"

    def test_structure_repeat_and_citation(self):
        (doc,) = self.reader.split(None, "spec.pdf", "digest")
        (repeat,) = self.reader.split(None, "copy.pdf", "digest")
        self.assertEqual(doc.id, repeat.id)
        self.assertEqual(doc.meta["pages"], "3, 4")
        self.assertEqual(doc.meta["kind"], "table")
        self.assertEqual(doc.meta["heading"], "Ports")
        self.assertIn("spec.pdf, стр. 3, 4", with_sources("HDMI [1]", [doc]))
        self.assertEqual("Нет данных", with_sources("Нет данных", [doc]))

    def test_model_number_on_another_page_of_same_pdf(self):
        source = {"filename": "spec.pdf", "checksum": "a"}
        docs = [
            Document(content="Cortex-A76 2.4GHz", meta={**source, "pages": "2"}),
            Document(content="BCM2712 2.4GHz", meta={**source, "pages": "3"}),
            Document(content="BCM2712", meta={**source, "checksum": "b", "pages": "7"}),
        ]
        result = with_sources("Broadcom BCM2712 на 2,4 ГГц [1].", docs)
        self.assertEqual(result.splitlines()[-1], "[1] spec.pdf, стр. 2, 3")

    def test_citation_only_uses_identifiers_from_its_own_claim(self):
        source = {"filename": "parts.pdf", "checksum": "a"}
        docs = [
            Document(content="ABC123", meta={**source, "pages": "2"}),
            Document(content="ABC1234", meta={**source, "pages": "11"}),
        ]
        result = with_sources("ABC123 [1]. ABC1234 [2].", docs)
        self.assertEqual(
            result.splitlines()[-2:], ["[1] parts.pdf, стр. 2", "[2] parts.pdf, стр. 11"]
        )

    def test_empty_document(self):
        self.reader.chunker.chunk.return_value = []
        with self.assertRaises(InvalidUpload):
            self.reader.split(None, "blank.pdf", "hash")

    def test_names_and_size(self):
        self.assertEqual(check_upload("../docs\\a.PDF", 410), "a.PDF")
        for name, size in [("a.pdf.exe", 100), ("a.pdf", 0), ("b.docx", 20 * 1024**2)]:
            with self.assertRaises(InvalidUpload):
                check_upload(name, size)

    def test_summary_is_one_sentence_and_covers_last_section(self):
        llm = Mock()
        llm.run.return_value = {
            "replies": [SimpleNamespace(text="Частота 2.4 ГГц. Подробности ниже.")]
        }
        docs = [Document(content=f"test{i}") for i in range(32)]
        self.assertEqual(Summary(llm).run(docs)["summary"], "Частота 2.4 ГГц.")
        self.assertIn("test31", llm.run.call_args.kwargs["messages"][-1].text)


class StorageTests(unittest.TestCase):
    def test_classic_and_named_indexes_keep_metadata(self):
        for field in [None, "embedding"]:
            index = Mock()
            store = Store(index, field)
            doc = Document(content="test", embedding=VECTOR, meta={"chunk": 1})
            FileWriter(store).run("private", [doc])
            if field:
                kwargs = index.documents.upsert.call_args.kwargs
                self.assertEqual(kwargs["documents"][0]["embedding"], VECTOR)
                data = kwargs["documents"][0]
            else:
                kwargs = index.upsert.call_args.kwargs
                data = kwargs["vectors"][0]["metadata"]
            self.assertEqual(kwargs["namespace"], "private-files")
            self.assertEqual((data["text"], data["chunk"]), ("test", 1))

    def test_memory_is_separate_and_only_incoming_text(self):
        store = Mock()
        store.search.side_effect = [
            [Document(id=f"{i:020d}", content=str(i)) for i in (3, 1, 2)],
            [Document(content="manual", meta={"checksum": "abc"})],
        ]
        result = Context(store).run("user42", VECTOR, "Привет", 3)
        self.assertEqual(result["history"], ["1", "2"])
        self.assertEqual(result["documents"][0].content, "manual")
        self.assertEqual(
            [c.args[0] for c in store.search.call_args_list], ["user42-chat", "user42-files"]
        )
        namespace, docs = store.write.call_args.args
        self.assertEqual(namespace, "user42-chat")
        self.assertEqual([d.content for d in docs], ["Привет"])

    def test_missing_namespace(self):
        index = Mock()
        index.query.side_effect = NotFoundError
        self.assertEqual(Store(index).search("new", VECTOR, files=True), [])

    def test_invalid_embedding_stops_before_writing(self):
        index = Mock()
        with self.assertRaises(ValueError):
            Store(index).write("n", [Document(content="a", embedding=[0.1])])
        index.upsert.assert_not_called()


@patch.dict(os.environ, {"PROXYAPI_API_KEY": "test"}, clear=True)
class PipelineTests(unittest.TestCase):
    def test_proxy_for_all_models(self):
        service = Service(Mock())
        assistant = service.generation.get_component("assistant")
        clients = [
            service.ingestion.get_component("embedder"),
            service.generation.get_component("query"),
            service.ingestion.get_component("summary").generator,
            assistant.vision,
            assistant.agent.chat_generator,
        ]
        for client in clients:
            self.assertEqual(client.api_base_url, "https://api.proxyapi.ru/v1")
            self.assertTrue(client.model.startswith("openai/"))

    def test_direct_endpoint_rejected(self):
        os.environ["PROXYAPI_BASE_URL"] = "https://api.openai.com/v1"
        with self.assertRaises(ValueError):
            config.embedding_settings()
        with self.assertRaises(ValueError):
            config.chat_settings()
