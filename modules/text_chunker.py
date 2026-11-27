"""Split page text into overlapping chunks that keep their source metadata."""

from __future__ import annotations

from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from modules.pdf_processor import PageText


class Chunk(BaseModel):
    """A retrievable piece of a document."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str

    def to_langchain(self) -> Document:
        return Document(
            page_content=self.text,
            metadata={
                "chunk_id": self.chunk_id,
                "document_id": self.document_id,
                "source": self.document_name,
                "page": self.page_number,
                "chunk_index": self.chunk_index,
            },
        )


class TextChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            length_function=len,
        )

    def chunk_pages(self, pages: Iterable[PageText], document_id: str, document_name: str) -> list[Chunk]:
        """Chunk each page separately so every chunk maps to exactly one page number."""
        page_docs = [
            Document(page_content=p.text, metadata={"page": p.page_number})
            for p in pages if p.text.strip()
        ]
        split_docs = self.splitter.split_documents(page_docs)
        chunks: list[Chunk] = []
        for index, doc in enumerate(split_docs):
            text = doc.page_content.strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}:{index}",
                    document_id=document_id,
                    document_name=document_name,
                    page_number=int(doc.metadata["page"]),
                    chunk_index=index,
                    text=text,
                )
            )
        return chunks
