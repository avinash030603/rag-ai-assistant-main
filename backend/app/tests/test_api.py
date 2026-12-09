import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.rag.chunker import chunk_pages
from app.rag.loader import load_pdf
from app.rag.vector_store import FaissVectorStore


def create_minimal_pdf_bytes(text_lines: list[str]) -> bytes:
    """Create a valid minimal single-page PDF containing the given lines of text."""
    escaped_ops = []
    y = 720
    for line in text_lines:
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        escaped_ops.append(f"BT /F1 12 Tf 72 {y} Td ({safe}) Tj ET")
        y -= 20
    stream_data = "\n".join(escaped_ops).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
        + stream_data
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(pdf)


class DeterministicFakeEmbedder:
    """Deterministic unit-norm bag-of-words embedder for offline unit tests."""

    model_name = "fake-384"
    dimension = 16

    _vocab = [
        "fastapi",
        "python",
        "faiss",
        "vector",
        "pdf",
        "chunk",
        "sqlite",
        "react",
        "flan",
        "embedding",
        "database",
        "retrieval",
        "chocolate",
        "cake",
        "recipe",
        "mars",
    ]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [float(low.count(tok)) for tok in self._vocab], dtype=np.float32
            )
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            else:
                v[0] = 1e-6
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


class TestRagPipeline(unittest.TestCase):
    def test_health_endpoint(self):
        with TestClient(app) as client:
            resp = client.get("/api/health")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "healthy")
            self.assertIn("total_documents", data)
            self.assertIn("total_vectors", data)

    def test_pdf_extraction_and_chunking(self):
        pdf_bytes = create_minimal_pdf_bytes(
            [
                "FastAPI is a modern Python web framework for APIs.",
                "FAISS stores vector embeddings for semantic search.",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            pdf_path.write_bytes(pdf_bytes)

            extracted = load_pdf(pdf_path)
            self.assertEqual(extracted["num_pages"], 1)
            self.assertEqual(len(extracted["pages"]), 1)
            self.assertIn("FastAPI", extracted["pages"][0]["text"])

            chunks = chunk_pages(
                extracted["pages"], source="sample.pdf", chunk_size=60, chunk_overlap=15
            )
            self.assertGreaterEqual(len(chunks), 1)
            for ch in chunks:
                self.assertEqual(ch["source"], "sample.pdf")
                self.assertEqual(ch["page"], 1)
                self.assertTrue(ch["text"])

    def test_empty_and_invalid_pdf_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "not_a_pdf.pdf"
            bad_path.write_text("hello world", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pdf(bad_path)

            empty_page_pdf = create_minimal_pdf_bytes([])
            empty_path = Path(tmp) / "blank.pdf"
            empty_path.write_bytes(empty_page_pdf)
            with self.assertRaises(ValueError):
                load_pdf(empty_path)

    def test_faiss_persistence_and_retrieval_across_restart(self):
        fake_embedder = DeterministicFakeEmbedder()
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "faiss_index"
            with patch(
                "app.rag.vector_store.get_embedding_service", return_value=fake_embedder
            ):
                store1 = FaissVectorStore(index_dir=idx_dir)
                chunks = [
                    {
                        "source": "guide.pdf",
                        "page": 1,
                        "chunk_id": 0,
                        "text": "FastAPI is a Python web framework.",
                    },
                    {
                        "source": "guide.pdf",
                        "page": 2,
                        "chunk_id": 1,
                        "text": "FAISS vector database enables similarity retrieval.",
                    },
                ]
                res = store1.add_document_chunks(
                    filename="guide.pdf",
                    file_hash=hashlib.sha256(b"guide").hexdigest(),
                    num_pages=2,
                    chunks=chunks,
                )
                self.assertFalse(res["duplicate"])
                self.assertEqual(res["chunks_added"], 2)
                self.assertTrue((idx_dir / "index.faiss").exists())
                self.assertTrue((idx_dir / "metadata.json").exists())

                # Simulate backend restart by creating a new FaissVectorStore instance
                store2 = FaissVectorStore(index_dir=idx_dir)
                status = store2.get_status()
                self.assertEqual(status["total_vectors"], 2)
                self.assertEqual(status["total_documents"], 1)

                hits = store2.search("What is FAISS vector retrieval?", top_k=2, min_score=0.2)
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0]["source"], "guide.pdf")
                self.assertEqual(hits[0]["page"], 2)

                # Irrelevant question should return no chunks above threshold
                irrelevant = store2.search("chocolate cake recipe", top_k=2, min_score=0.25)
                self.assertEqual(irrelevant, [])

                # Duplicate check
                dup_res = store2.add_document_chunks(
                    filename="guide.pdf",
                    file_hash=hashlib.sha256(b"guide").hexdigest(),
                    num_pages=2,
                    chunks=chunks,
                )
                self.assertTrue(dup_res["duplicate"])

                # Delete check
                self.assertTrue(store2.delete_document("guide.pdf"))
                self.assertTrue(store2.is_empty())

    def test_upload_validation_rejects_bad_files(self):
        with TestClient(app) as client:
            resp_txt = client.post(
                "/api/upload",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(resp_txt.status_code, 400)

            resp_fake_pdf = client.post(
                "/api/upload",
                files={"file": ("fake.pdf", b"not actually pdf", "application/pdf")},
            )
            self.assertEqual(resp_fake_pdf.status_code, 400)

            resp_empty_chat = client.post("/api/chat", json={"question": "   "})
            self.assertEqual(resp_empty_chat.status_code, 400)


if __name__ == "__main__":
    unittest.main()
