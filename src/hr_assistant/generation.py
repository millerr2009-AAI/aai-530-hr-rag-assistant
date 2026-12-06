"""Grounded answer generation using a free local Hugging Face model.

Owner: Christian Lopez (Model setup, prompting, answer generation)
Contract: INTERFACE.md / src/hr_assistant/contracts.py
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from hr_assistant.contracts import Answer, Passage

INSUFFICIENT_INFO_TEXT = (
    "The available HR documents do not contain enough information to answer this question. "
    "Please direct your inquiry to the authoritative system or responsible team (such as HR, "
    "Benefits HR, Payroll, IT Service Desk, or your manager) for official guidance."
)

SYSTEM_PROMPT = """You are an HR Onboarding Assistant answering employee questions using ONLY the retrieved HR document excerpts provided in the prompt.

MANDATORY GROUNDING & RAG RESPONSE RULES (per 07_HR_Knowledge_Base):
1. STRICT CONTEXT ONLY: Answer solely from the provided HR document excerpts. Never use outside HR knowledge, assumptions, or general industry practices.
2. STATE WHEN INFORMATION IS ABSENT: If the provided excerpts do not contain the answer—or only partially answer the question without covering what was asked—set "insufficient_info" to true, clearly state what information is absent from the available documents, and do NOT guess.
3. NO INVENTED DETAILS: Never invent company contacts, email addresses, phone numbers, URLs, deadlines, approval times, benefit amounts, or employee-specific status that are not explicitly written in the excerpts.
4. EXAMPLES VS. OFFICIAL POLICY: Explicitly distinguish illustrative examples in the documents from mandatory or official company policy when applicable.
5. ESCALATION FOR PERSONAL / LIVE / LEGAL QUERIES: If answering requires a personal record, current deadline, case status, or legal interpretation, state that this is not available in the documents and direct the employee to the authoritative system or responsible team (HR onboarding, Benefits HR, Payroll, IT service desk, or their manager).
6. INLINE CITATIONS: Cite supporting facts inline using the exact Citation label from the excerpt header, formatted as [Document Title - Section].

OUTPUT FORMAT (STRICT JSON ONLY — NO MARKDOWN OR EXTRA TEXT):
{
  "answer_text": "grounded answer with [Document Title - Section] citations, or clear explanation of what is absent",
  "insufficient_info": false,
  "used_excerpt_indices": [1]
}
Set "insufficient_info" to true and "used_excerpt_indices" to [] whenever the excerpts do not cover the question."""

USER_PROMPT_TEMPLATE = """RETRIEVED HR DOCUMENT EXCERPTS:
{context}

EMPLOYEE QUESTION:
{question}

Return ONLY valid JSON with keys "answer_text", "insufficient_info", and "used_excerpt_indices"."""


class GenerationError(RuntimeError):
    """Raised when local model loading or generation fails (caught by HRAssistant)."""


@dataclass(frozen=True)
class StructuredGenerationPayload:
    """Parsed structured output produced by the generator backend."""

    answer_text: str
    insufficient_info: bool
    used_excerpt_indices: list[int]


class StructuredLLMClient(Protocol):
    """Protocol enabling fast offline unit/contract tests without loading weights."""

    model_name: str

    def generate_structured(self, system_prompt: str, user_prompt: str) -> StructuredGenerationPayload:
        ...


def _select_default_model() -> str:
    """Pick a free, ungated Hugging Face model sized for the available hardware."""
    env_model = os.getenv("HF_MODEL")
    if env_model:
        return env_model
    try:
        import torch

        if torch.cuda.is_available():
            return "Qwen/Qwen2.5-3B-Instruct"
    except ImportError:
        pass
    return "Qwen/Qwen2.5-1.5B-Instruct"


def _parse_json_payload(raw_text: str) -> StructuredGenerationPayload:
    """Extract and validate JSON from local LLM output safely."""
    cleaned = raw_text.strip()

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    try:
        data: dict[str, Any] = json.loads(cleaned)
    except json.JSONDecodeError:
        return StructuredGenerationPayload(
            answer_text=raw_text.strip() or INSUFFICIENT_INFO_TEXT,
            insufficient_info=True,
            used_excerpt_indices=[],
        )

    raw_indices = data.get("used_excerpt_indices", [])
    valid_indices: list[int] = []
    if isinstance(raw_indices, list):
        for item in raw_indices:
            if isinstance(item, int) and not isinstance(item, bool):
                valid_indices.append(item)
            elif isinstance(item, str) and item.strip().isdigit():
                valid_indices.append(int(item.strip()))

    return StructuredGenerationPayload(
        answer_text=str(data.get("answer_text", "")).strip(),
        insufficient_info=bool(data.get("insufficient_info", True)),
        used_excerpt_indices=valid_indices,
    )


class LocalHuggingFaceClient:
    """Zero-cost, zero-API-key local inference using Hugging Face Transformers."""

    def __init__(
        self,
        model_name: str | None = None,
        max_new_tokens: int = 400,
    ) -> None:
        self.model_name = model_name or _select_default_model()
        self._max_new_tokens = max_new_tokens
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        """Lazy-load model weights on first actual query so imports and CLI startup stay instant."""
        if self._model is not None and self._tokenizer is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise GenerationError(
                "Missing dependencies. Run: pip install transformers accelerate torch"
            ) from exc

        try:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map="auto",
            )
        except Exception as exc:
            raise GenerationError(f"Failed to load model '{self.model_name}': {exc}") from exc

    def generate_structured(self, system_prompt: str, user_prompt: str) -> StructuredGenerationPayload:
        import torch

        self._ensure_loaded()

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self._max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
            raw_reply = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        except Exception as exc:
            raise GenerationError(f"Local generation failed: {exc}") from exc

        return _parse_json_payload(raw_reply)


def format_passages(passages: Sequence[Passage]) -> str:
    """Format retrieved Passage objects using Passage.citation() for exact inline matching."""
    blocks: list[str] = []
    for idx, passage in enumerate(passages, start=1):
        blocks.append(
            f"[Excerpt {idx} | Citation: {passage.citation()} | Document ID: {passage.doc_id}]\n"
            f"{passage.text.strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def resolve_used_passages(
    passages: Sequence[Passage],
    used_indices: Sequence[int],
) -> list[Passage]:
    """Map 1-based LLM citation indices back to the exact input Passage objects."""
    resolved: list[Passage] = []
    seen_indices: set[int] = set()
    total = len(passages)

    for idx in used_indices:
        if 1 <= idx <= total and idx not in seen_indices:
            seen_indices.add(idx)
            resolved.append(passages[idx - 1])

    return resolved


class LocalHFRAGGenerator:
    """Contract-compliant RAG answer generator backed by a free local LLM."""

    def __init__(
        self,
        client: StructuredLLMClient | None = None,
        model_name: str | None = None,
    ) -> None:
        self._client = client or LocalHuggingFaceClient(model_name=model_name)
        self.model_name = self._client.model_name

    def generate(self, question: str, passages: Sequence[Passage]) -> Answer:
        """Generate a grounded Answer strictly from the provided Passage sequence."""
        start_time = time.perf_counter()

        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        passage_list = list(passages)

        if not passage_list:
            return Answer(
                text=INSUFFICIENT_INFO_TEXT,
                sources=[],
                insufficient_info=True,
                model=self.model_name,
                latency_s=round(time.perf_counter() - start_time, 4),
            )

        context_block = format_passages(passage_list)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=context_block,
            question=cleaned_question,
        )

        payload = self._client.generate_structured(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        used_sources = (
            []
            if payload.insufficient_info
            else resolve_used_passages(passage_list, payload.used_excerpt_indices)
        )

        insufficient = payload.insufficient_info or len(used_sources) == 0
        final_text = payload.answer_text or INSUFFICIENT_INFO_TEXT

        return Answer(
            text=final_text,
            sources=used_sources,
            insufficient_info=insufficient,
            model=self.model_name,
            latency_s=round(time.perf_counter() - start_time, 4),
        )

    def __call__(self, question: str, passages: Sequence[Passage]) -> Answer:
        return self.generate(question, passages)


# Alias expected by src/hr_assistant/cli.py COMPONENT WIRING block
GeminiGenerator = LocalHFRAGGenerator

_default_generator: LocalHFRAGGenerator | None = None


def generate(question: str, passages: Sequence[Passage]) -> Answer:
    """Module-level contract function matching `def generate(question, passages) -> Answer`."""
    global _default_generator
    if _default_generator is None:
        _default_generator = LocalHFRAGGenerator()
    return _default_generator.generate(question, passages)
