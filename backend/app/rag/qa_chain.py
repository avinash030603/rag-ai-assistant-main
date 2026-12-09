import threading
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.core.config import settings
from app.rag.vector_store import get_vector_store
from app.utils.logger import logger

INSUFFICIENT_INFO_MSG = (
    "The uploaded documents do not provide enough information to answer this question."
)
NO_DOCS_MSG = "Please upload at least one PDF document before asking questions."

_llm_lock = threading.Lock()


class FlanT5Generator:
    """
    CPU-compatible Hugging Face FLAN-T5-base wrapper that loads the tokenizer and
    model once and reuses them across requests.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        try:
            logger.info(f"Loading Hugging Face LLM: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.to("cpu")
            self.model.eval()
            logger.info(f"LLM '{model_name}' loaded successfully on CPU")
        except Exception as exc:
            logger.error(f"Failed to load LLM '{model_name}': {exc}")
            raise RuntimeError(
                f"Could not load LLM '{model_name}'. Ensure model files are cached "
                "or internet access is available."
            ) from exc

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=settings.LLM_MAX_INPUT_TOKENS,
        )
        with _llm_lock, torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=settings.LLM_MAX_NEW_TOKENS,
                min_new_tokens=settings.LLM_MIN_NEW_TOKENS,
                do_sample=False,
                num_beams=2,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_llm() -> FlanT5Generator:
    """Return a cached singleton FlanT5Generator instance."""
    return FlanT5Generator(settings.LLM_MODEL_NAME)


def _build_prompt(question: str, chunks: List[Dict[str, Any]], tokenizer: AutoTokenizer) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Build a grounded prompt that fits safely within FLAN-T5's input token budget,
    returning the prompt string and the subset of chunks included.
    """
    instruction_prefix = (
        "Answer the question based strictly on the provided context. "
        "If the context does not contain the answer, reply exactly with: "
        '"Not enough information in the provided documents."\n\nContext:\n'
    )
    question_suffix = f"\n\nQuestion: {question.strip()}\nAnswer:"

    overhead_tokens = len(
        tokenizer.encode(instruction_prefix + question_suffix, add_special_tokens=True)
    )
    remaining_tokens = max(64, settings.LLM_MAX_INPUT_TOKENS - overhead_tokens)

    selected_parts: List[str] = []
    used_chunks: List[Dict[str, Any]] = []
    used_tokens = 0

    for chunk in chunks:
        snippet = (
            f"[{chunk['source']} - Page {chunk['page']}]\n{chunk['text']}"
        )
        snippet_tokens = len(tokenizer.encode(snippet + "\n\n", add_special_tokens=False))
        if used_tokens + snippet_tokens > remaining_tokens:
            if not selected_parts:
                # Truncate first chunk to fit if even a single chunk exceeds remaining budget
                allowed_chars = max(200, int(len(snippet) * (remaining_tokens / max(1, snippet_tokens))))
                selected_parts.append(snippet[:allowed_chars])
                used_chunks.append(chunk)
            break
        selected_parts.append(snippet)
        used_chunks.append(chunk)
        used_tokens += snippet_tokens

    context_block = "\n\n".join(selected_parts)
    prompt = f"{instruction_prefix}{context_block}{question_suffix}"
    return prompt, used_chunks


def answer_question(question: str) -> Dict[str, Any]:
    """
    End-to-end RAG question answering:
    1. Verify FAISS index is non-empty.
    2. Retrieve top-K relevant chunks via cosine similarity.
    3. Reject low-similarity/irrelevant queries without fabricating answers.
    4. Construct token-budgeted prompt and run FLAN-T5 on CPU.
    """
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    vector_store = get_vector_store()
    if vector_store.is_empty():
        return {
            "answer": NO_DOCS_MSG,
            "sources": [],
            "grounded": False,
        }

    retrieved = vector_store.search(
        query=cleaned_question,
        top_k=settings.TOP_K,
        min_score=settings.SIMILARITY_THRESHOLD,
    )

    if not retrieved:
        logger.info("No chunks met similarity threshold; returning safe fallback.")
        return {
            "answer": INSUFFICIENT_INFO_MSG,
            "sources": [],
            "grounded": False,
        }

    llm = get_llm()
    prompt, used_chunks = _build_prompt(cleaned_question, retrieved, llm.tokenizer)
    raw_answer = llm.generate(prompt)

    lowered = raw_answer.lower()
    if (
        not raw_answer
        or "not enough information" in lowered
        or lowered in {"i don't know", "i do not know", "unknown", "unanswerable"}
    ):
        return {
            "answer": INSUFFICIENT_INFO_MSG,
            "sources": [],
            "grounded": False,
        }

    # Deduplicate source citations while keeping highest similarity score per (source, page)
    seen: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for ch in used_chunks:
        key = (ch["source"], int(ch["page"]))
        if key not in seen or ch["score"] > seen[key]["score"]:
            seen[key] = {
                "filename": ch["source"],
                "page": int(ch["page"]),
                "score": ch["score"],
            }

    sources = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
    return {
        "answer": raw_answer,
        "sources": sources,
        "grounded": True,
    }
