"""Docling выделяет структуру, tiktoken только считает токены для границ чанков."""

import hashlib
import logging
import os
import re
import tempfile
from functools import cached_property
from pathlib import Path

from haystack import Document, component

logger = logging.getLogger(__name__)
FORMATS = {".pdf", ".docx", ".pptx", ".xlsx", ".md", ".csv"}
MAX_BYTES = 15 * 1024 * 1024
MAX_PAGES = 100
MAX_CHUNKS = 240


class InvalidUpload(ValueError):
    """Сообщение, которое можно показать пользователю."""


def check_upload(name: str, size: int) -> str:
    name = re.sub(
        r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", "", name.replace("\\", "/").split("/")[-1]
    )
    if Path(name).suffix.lower() not in FORMATS or len(name) > 160:
        raise InvalidUpload("Пришли PDF, DOCX, PPTX, XLSX, CSV или Markdown с коротким именем.")
    if not 0 < size <= MAX_BYTES:
        raise InvalidUpload("Нужен непустой файл размером до 15 МБ.")
    return name


@component
class DoclingReader:
    @cached_property
    def converter(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            RapidOcrOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(
            do_ocr=True,
            ocr_options=RapidOcrOptions(
                backend="onnxruntime", lang=[os.getenv("DOCLING_OCR_LANG", "en")]
            ),
            do_table_structure=True,
            document_timeout=300,
        )
        return DocumentConverter(
            allowed_formats=[InputFormat(suffix[1:]) for suffix in sorted(FORMATS)],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
        )

    @cached_property
    def chunker(self):
        import tiktoken
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

        tokenizer = OpenAITokenizer(tokenizer=tiktoken.get_encoding("cl100k_base"), max_tokens=512)
        return HybridChunker(tokenizer=tokenizer, merge_peers=True)

    @component.output_types(documents=list[Document])
    def run(self, filename: str, data: bytes) -> dict:
        from docling.datamodel.base_models import ConversionStatus

        filename = check_upload(filename, len(data))
        checksum = hashlib.sha256(data).hexdigest()
        logger.info("Docling    %s, %d КБ", filename, len(data) // 1024)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ("upload" + Path(filename).suffix.lower())
            path.write_bytes(data)
            result = self.converter.convert(
                path,
                raises_on_error=False,
                max_file_size=MAX_BYTES,
                max_num_pages=MAX_PAGES,
                max_zip_expanded_size=100 * 1024 * 1024,
            )
            if result.status != ConversionStatus.SUCCESS:
                raise InvalidUpload(
                    "Не удалось разобрать весь файл. Проверь формат, пароль и лимит 100 страниц."
                )
            docs = self.split(result.document, filename, checksum)
        logger.info("Docling    HybridChunker выделил фрагментов — %d", len(docs))
        return {"documents": docs}

    def split(self, document, filename: str, checksum: str) -> list[Document]:
        docs = []
        for part in self.chunker.chunk(dl_doc=document):
            if not part.text.strip():
                continue
            if len(docs) >= MAX_CHUNKS:
                raise InvalidUpload(
                    "Слишком много текста. Раздели файл на части и пришли по очереди."
                )
            items = part.meta.doc_items
            pages = sorted({p.page_no for item in items for p in item.prov})
            number = len(docs) + 1
            meta = {
                "filename": filename,
                "checksum": checksum,
                "chunk": number,
                "pages": ", ".join(map(str, pages)),
                "heading": " / ".join(part.meta.headings or [])[:500],
                "kind": ", ".join(sorted({item.label.value for item in items})),
            }
            docs.append(
                Document(
                    id=f"{checksum}-{number:04d}",
                    content=re.sub(
                        r"[\x00-\x08\x0b-\x1f\x7f]", "", self.chunker.contextualize(chunk=part)
                    ).strip(),
                    meta=meta,
                )
            )
        if not docs:
            raise InvalidUpload(
                "Не нашёл в файле читаемого текста. Попробуй прислать другую копию."
            )
        return docs
