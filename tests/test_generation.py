"""Unit and CLI-wiring tests verifying LocalHFRAGGenerator against contracts.py."""

import pytest
from hr_assistant.cli import build_assistant
from hr_assistant.contracts import Answer, Generator, Passage
from hr_assistant.generation import (
    GeminiGenerator,
    GenerationError,
    INSUFFICIENT_INFO_TEXT,
    LocalHFRAGGenerator,
    StructuredGenerationPayload,
    _parse_json_payload,
)
from hr_assistant.pipeline import HRAssistant
from hr_assistant.stubs import StubGenerator, StubRetriever


class FakeLocalClient:
    def __init__(self, payload: StructuredGenerationPayload, model_name: str = "Qwen/Qwen2.5-3B-Instruct") -> None:
        self.payload = payload
        self.model_name = model_name
        self.calls: list[tuple[str, str]] = []

    def generate_structured(self, system_prompt: str, user_prompt: str) -> StructuredGenerationPayload:
        self.calls.append((system_prompt, user_prompt))
        return self.payload


SAMPLE_PASSAGES = [
    Passage(
        text="New hires must enroll within 30 days of hire through the benefits portal.",
        doc_id="03_Benefits_Enrollment",
        doc_title="Benefits Enrollment",
        section="How to enroll",
        score=0.74,
    ),
    Passage(
        text="Bring government-issued ID on day one for I-9 verification.",
        doc_id="02_Required_HR_Documents",
        doc_title="Required HR Documents",
        section="Day one verification",
        score=0.21,
    ),
]


def test_generator_satisfies_contract_protocol() -> None:
    fake = FakeLocalClient(
        StructuredGenerationPayload(answer_text="ok", insufficient_info=False, used_excerpt_indices=[1])
    )
    gen = LocalHFRAGGenerator(client=fake)
    assert isinstance(gen, Generator)
    assert GeminiGenerator is LocalHFRAGGenerator


def test_cli_wires_real_generator_instead_of_stub() -> None:
    assistant = build_assistant(use_stubs=False, k=4)
    assert not isinstance(assistant.generator, StubGenerator)
    assert isinstance(assistant.generator, LocalHFRAGGenerator)


def test_empty_passages_abstains_without_invoking_model() -> None:
    fake = FakeLocalClient(
        StructuredGenerationPayload(answer_text="Unused", insufficient_info=False, used_excerpt_indices=[1])
    )
    gen = LocalHFRAGGenerator(client=fake)

    ans = gen.generate("What is the pet policy?", [])

    assert isinstance(ans, Answer)
    assert ans.insufficient_info is True
    assert ans.sources == []
    assert ans.citations == []
    assert ans.text == INSUFFICIENT_INFO_TEXT
    assert len(fake.calls) == 0


def test_grounded_answer_matches_contract_citation_format() -> None:
    fake = FakeLocalClient(
        StructuredGenerationPayload(
            answer_text="Enroll within 30 days via the benefits portal [Benefits Enrollment - How to enroll].",
            insufficient_info=False,
            used_excerpt_indices=[1],
        )
    )
    gen = LocalHFRAGGenerator(client=fake)

    ans = gen.generate("How do I enroll in benefits?", SAMPLE_PASSAGES)

    assert ans.insufficient_info is False
    assert ans.sources == [SAMPLE_PASSAGES[0]]
    assert ans.citations == ["Benefits Enrollment - How to enroll"]


def test_invalid_indices_cannot_fabricate_sources() -> None:
    fake = FakeLocalClient(
        StructuredGenerationPayload(
            answer_text="Claimed answer",
            insufficient_info=False,
            used_excerpt_indices=[42, 0],
        )
    )
    gen = LocalHFRAGGenerator(client=fake)

    ans = gen.generate("How do I enroll in benefits?", SAMPLE_PASSAGES)

    assert ans.sources == []
    assert ans.citations == []
    assert ans.insufficient_info is True


def test_pipeline_catches_generation_error_gracefully() -> None:
    class FailingClient:
        model_name = "Qwen/Qwen2.5-3B-Instruct"

        def generate_structured(self, system_prompt: str, user_prompt: str) -> StructuredGenerationPayload:
            raise GenerationError("Simulated OOM or model failure")

    gen = LocalHFRAGGenerator(client=FailingClient())
    result = HRAssistant(StubRetriever(), gen).ask("How do I enroll in benefits?")

    assert result.ok is False
    assert "generation failed" in result.error
    assert result.answer.insufficient_info is True


def test_json_parser_handles_markdown_fences() -> None:
    raw = '```json\n{"answer_text": "Grounded [Doc - Sec].", "insufficient_info": false, "used_excerpt_indices": [1]}\n```'
    parsed = _parse_json_payload(raw)

    assert parsed.answer_text == "Grounded [Doc - Sec]."
    assert parsed.insufficient_info is False
    assert parsed.used_excerpt_indices == [1]
