
"""HR document search and retrieval component."""

from pathlib import Path
from dataclasses import replace
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .contracts import Passage, CORPUS_DIR, ALLOWED_DOC_IDS


# Locate the shared HR document corpus
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_FOLDER = PROJECT_ROOT / CORPUS_DIR


def parse_file(file_path: Path) -> list[Passage]:
    """Create one Passage for each document section."""

    lines = file_path.read_text(encoding="utf-8-sig").splitlines()

    doc_id = file_path.stem
    doc_title = ""
    section = None
    body = []
    passages = []

    for line in lines:
        line = line.strip()

        if line.startswith("# "):
            doc_title = line[2:].strip()

        elif line.startswith("Document ID:"):
            doc_id = line.split(":", 1)[1].strip()

        elif line.startswith("## "):

            if section and body:
                text = "\n".join(body).strip()

                if text:
                    passages.append(
                        Passage(
                            doc_id=doc_id,
                            doc_title=doc_title,
                            section=section,
                            text=text,
                            score=0.0
                        )
                    )

            section = line[3:].strip()
            body = []

        elif section is not None:
            body.append(line)

    # Save the final section
    if section and body:
        text = "\n".join(body).strip()

        if text:
            passages.append(
                Passage(
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section=section,
                    text=text,
                    score=0.0
                )
            )

    if doc_id not in ALLOWED_DOC_IDS:
        raise ValueError(f"Invalid document ID: {doc_id}")

    if not doc_title:
        raise ValueError(f"Missing document title: {file_path}")

    return passages


class HRRetriever:
    """Retrieve relevant HR passages using TF-IDF."""

    def __init__(self, folder=DOCUMENT_FOLDER):

        self.folder = Path(folder)
        self.passages = []

        for doc_id in ALLOWED_DOC_IDS:
            file_path = self.folder / f"{doc_id}.txt"

            if not file_path.exists():
                raise FileNotFoundError(
                    f"Missing HR document: {file_path}"
                )

            self.passages.extend(parse_file(file_path))

        if not self.passages:
            raise ValueError("No HR passages found.")

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.matrix = self.vectorizer.fit_transform(
            [
                f"{p.doc_title} {p.section} {p.text}"
                for p in self.passages
            ]
        )

    def retrieve(
        self,
        question: str,
        k: int = 4
    ) -> list[Passage]:
        """Return up to k relevant passages, best first."""

        # `not question` first: the contract says return [], never raise, and a
        # None slipping through from a caller should not blow up the pipeline.
        if not question or not question.strip() or k <= 0:
            return []

        question_vector = self.vectorizer.transform(
            [question]
        )

        scores = cosine_similarity(
            question_vector,
            self.matrix
        ).ravel()

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (-scores[i], i)
        )

        results = []

        for i in ranked_indices:

            if scores[i] <= 0:
                continue

            results.append(
                replace(
                    self.passages[i],
                    score=float(scores[i])
                )
            )

            if len(results) >= k:
                break

        return results



class OptimizedHRRetriever(HRRetriever):
    """HR retrieval with query expansion and vocabulary validation."""

    QUERY_EXPANSIONS = {
        "mandatory": "required",
        "located": "find",
        "upload": "submission",
        "submit": "submission",
        "activate": "activation",
        "enrol": "enroll",
        "payroll": "pay dates direct deposit",
        "wages": "payroll",
        "paycheck": "payroll",
        "notebook": "laptop"
    }

    GENERIC_WORDS = {
        "contact", "request", "company",
        "find", "need", "want", "help",
        "tell", "know", "information",
        "get", "please"
    }

    def retrieve(
        self,
        question: str,
        k: int = 4
    ) -> list[Passage]:

        # `not question` first: the contract says return [], never raise, and a
        # None slipping through from a caller should not blow up the pipeline.
        if not question or not question.strip() or k <= 0:
            return []

        analyzer = self.vectorizer.build_analyzer()

        terms = [
            term for term in analyzer(question.lower())
            if " " not in term
            and term not in self.GENERIC_WORDS
        ]

        if not terms:
            return []

        vocabulary = self.vectorizer.vocabulary_

        matched_terms = []

        for term in terms:

            alternatives = self.QUERY_EXPANSIONS.get(
                term, ""
            ).split()

            if term in vocabulary or any(
                word in vocabulary
                for word in alternatives
            ):
                matched_terms.append(term)

        coverage = len(matched_terms) / len(terms)

        if coverage < 0.5 or not matched_terms:
            return []

        expanded_terms = []

        for term in terms:

            expanded_terms.append(term)

            if term in self.QUERY_EXPANSIONS:
                expanded_terms.extend(
                    self.QUERY_EXPANSIONS[term].split()
                )

        expanded_terms = list(
            dict.fromkeys(expanded_terms)
        )

        expanded_question = " ".join(expanded_terms)

        return super().retrieve(expanded_question, k)


@lru_cache(maxsize=1)
def build_index() -> HRRetriever:
    """Build and cache the optimized retrieval index."""

    return OptimizedHRRetriever()


def retrieve(
    question: str,
    k: int = 4
) -> list[Passage]:
    """Public retrieval function for the shared pipeline."""

    return build_index().retrieve(question, k)


# ---------------------------------------------------------------------------------------
# Notebook interop (added by Faisal).
#
# Feature2_HR_Document_Search_and_Retrieval_Fixed.ipynb defines its own Passage with
# `document_id` and `title`, where the contract uses `doc_id` and `doc_title`. The pipeline
# validates passages by type and the evaluation reads the contract names, so anything coming
# out of the notebook has to be translated before it crosses into them. Nothing in this
# module needs these; they exist for anyone still working in the notebook.
# ---------------------------------------------------------------------------------------
def adapt_passage(obj) -> Passage:
    """Convert a notebook-style Passage into the shared contract Passage."""
    if isinstance(obj, Passage):
        return obj
    try:
        return Passage(
            text=obj.text,
            doc_id=getattr(obj, "doc_id", None) or obj.document_id,
            doc_title=getattr(obj, "doc_title", None) or obj.title,
            section=obj.section,
            score=float(getattr(obj, "score", 0.0) or 0.0),
            source_file=getattr(obj, "source", "") or getattr(obj, "source_file", ""),
            version=getattr(obj, "version", ""),
        )
    except AttributeError as exc:
        raise TypeError(
            f"Cannot adapt {type(obj).__name__} to Passage: {exc}. Expected text, "
            f"document_id/doc_id, title/doc_title and section.") from exc


def adapt_passages(objs) -> list[Passage]:
    return [adapt_passage(o) for o in objs]
