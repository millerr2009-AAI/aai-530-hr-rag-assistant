"""Tests for the TF-IDF retriever and the notebook-Passage adapter.

Retrieval quality itself is Arslan's; these check that the module satisfies the shared
contract, that the chunking still lines up with what the evaluation matches on, and that
the port behaves the same as the notebook it came from.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from hr_assistant.contracts import ALLOWED_DOC_IDS, Passage, Retriever
from hr_assistant.pipeline import HRAssistant
from hr_assistant.retrieval import TfidfRetriever, adapt_passage, adapt_passages, load_corpus
from hr_assistant.stubs import StubGenerator

CORPUS = Path(__file__).resolve().parents[1] / "data" / "hr_documents"


@pytest.fixture(scope="module")
def retriever() -> TfidfRetriever:
    return TfidfRetriever(corpus_dir=CORPUS)


def test_satisfies_the_retriever_protocol(retriever):
    assert isinstance(retriever, Retriever)


def test_corpus_chunks_to_one_passage_per_section(retriever):
    """36 chunks over 7 documents.

    This matters beyond the count: Russell's evaluation matches on (doc_id, section), which
    only works while a section stays in one piece. If a document grows past the 150-word
    window a section will split and that matching silently degrades, so this is a tripwire.
    """
    assert len(retriever) == 36
    assert {p.doc_id for p in retriever.passages} == set(ALLOWED_DOC_IDS)


def test_every_passage_carries_full_metadata(retriever):
    for p in retriever.passages:
        assert p.doc_id in ALLOWED_DOC_IDS
        assert p.doc_title and p.section and p.text
        assert p.source_file.endswith(".txt")


def test_returns_contract_passages_not_notebook_ones(retriever):
    hits = retriever.retrieve("How do I enroll in benefits?", k=4)
    assert hits and all(isinstance(p, Passage) for p in hits)
    assert hasattr(hits[0], "doc_id") and hasattr(hits[0], "doc_title")


def test_results_are_ranked_and_capped(retriever):
    hits = retriever.retrieve("benefits enrollment deadline", k=3)
    assert len(hits) <= 3
    assert [p.score for p in hits] == sorted((p.score for p in hits), reverse=True)
    assert all(p.score > 0 for p in hits)


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_unusable_questions_return_empty_not_raise(retriever, bad):
    assert retriever.retrieve(bad, k=4) == []


def test_k_zero_returns_empty(retriever):
    assert retriever.retrieve("benefits", k=0) == []


def test_off_topic_question_retrieves_nothing(retriever):
    assert retriever.retrieve("What is the capital of France?", k=4) == []


def test_pipeline_runs_end_to_end_with_real_retrieval(retriever):
    result = HRAssistant(retriever, StubGenerator(), k=3).ask("How do I enroll in benefits?")
    assert result.ok and result.n_passages > 0
    assert any("Benefits Enrollment" in c for c in result.answer.citations)


def test_missing_corpus_directory_is_a_clear_error():
    with pytest.raises(FileNotFoundError, match="Corpus directory not found"):
        load_corpus("does/not/exist")


# -- the adapter ---------------------------------------------------------------------
@dataclass
class NotebookPassage:
    """The shape Arslan's notebook produces: document_id/title instead of doc_id/doc_title."""
    document_id: str
    title: str
    section: str
    text: str
    source: str
    score: float = 0.0
    version: str = ""


def test_adapter_translates_notebook_field_names():
    nb = NotebookPassage("03_Benefits_Enrollment", "Benefits Enrollment", "How to enroll",
                         "Open the benefits portal.", "03_Benefits_Enrollment.txt", 0.7, "1.0")
    p = adapt_passage(nb)
    assert isinstance(p, Passage)
    assert p.doc_id == "03_Benefits_Enrollment" and p.doc_title == "Benefits Enrollment"
    assert p.score == 0.7 and p.source_file == "03_Benefits_Enrollment.txt"
    assert p.citation() == "Benefits Enrollment - How to enroll"


def test_adapter_passes_contract_passages_through(retriever):
    original = retriever.retrieve("benefits", k=1)[0]
    assert adapt_passage(original) is original


def test_adapter_rejects_an_unusable_object():
    with pytest.raises(TypeError, match="Cannot adapt"):
        adapt_passage(object())


def test_adapt_passages_handles_a_list():
    nb = [NotebookPassage("06_HR_Policies", "HR Policies", "Code of conduct", "x", "f.txt")]
    assert all(isinstance(p, Passage) for p in adapt_passages(nb))


# -- parity with the notebook ----------------------------------------------------------
# Arslan's seven retrieval checks, re-run through this module. Six pass. The notebook's
# committed output claims 7/7, but running his code verbatim against the corpus now on
# main also gives 6/7, so this module is faithful to his algorithm and the gap is in the
# corpus or in when that output was captured. Raised in the PR rather than silently fixed,
# because retrieval quality is his component, not mine.
NOTEBOOK_CASES = [
    ("What should I do during my first week?", "01_First_Week_Onboarding_Tasks"),
    ("What HR documents do I need to submit?", "02_Required_HR_Documents"),
    ("How do I enroll in benefits?", "03_Benefits_Enrollment"),
    ("Where do I find required employee training?", "04_Employee_Training"),
    ("How do I request a laptop or software access?", "05_Equipment_and_Account_Requests"),
    ("How do I report workplace harassment?", "06_HR_Policies"),
]
KNOWN_MISS = ("Who should I contact about payroll?", "07_HR_Knowledge_Base")


@pytest.mark.parametrize("question,expected_doc", NOTEBOOK_CASES)
def test_expected_document_in_top_four(retriever, question, expected_doc):
    assert any(p.doc_id == expected_doc for p in retriever.retrieve(question, k=4))


def test_known_retrieval_gap_is_still_present(retriever):
    """Documents a real weakness so it is visible, and tells us if it ever gets fixed."""
    question, expected = KNOWN_MISS
    hits = retriever.retrieve(question, k=4)
    if any(p.doc_id == expected for p in hits):
        pytest.skip("the payroll question now retrieves 07_HR_Knowledge_Base; "
                    "remove this test and move the case into NOTEBOOK_CASES")
    assert hits, "the question should still retrieve something, just not the right document"
