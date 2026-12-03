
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

    lines = file_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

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
        raise ValueError(
            f"Missing document title: {file_path}"
        )

    return passages


class HRRetriever:
    """Retrieve relevant HR passages using weighted TF-IDF."""

    def __init__(self, folder=DOCUMENT_FOLDER):

        self.folder = Path(folder)
        self.passages = []

        for doc_id in sorted(ALLOWED_DOC_IDS):
            file_path = self.folder / f"{doc_id}.txt"

            if not file_path.exists():
                raise FileNotFoundError(
                    f"Missing HR document: {file_path}"
                )

            self.passages.extend(parse_file(file_path))

        if not self.passages:
            raise ValueError("No HR passages found.")

        # Index document titles, headings and content
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.matrix = self.vectorizer.fit_transform([
            f"{p.doc_title} {p.section} {p.text}"
            for p in self.passages
        ])

        # Separate index for section headings
        self.heading_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.heading_matrix = (
            self.heading_vectorizer.fit_transform([
                p.section for p in self.passages
            ])
        )

    def rank_passages(
        self,
        question: str,
        expanded_question: str,
        k: int = 4
    ) -> list[Passage]:

        original_vector = self.vectorizer.transform(
            [question]
        )

        original_scores = cosine_similarity(
            original_vector,
            self.matrix
        ).ravel()

        expanded_vector = self.vectorizer.transform(
            [expanded_question]
        )

        expanded_scores = cosine_similarity(
            expanded_vector,
            self.matrix
        ).ravel()

        heading_vector = self.heading_vectorizer.transform(
            [expanded_question]
        )

        heading_scores = cosine_similarity(
            heading_vector,
            self.heading_matrix
        ).ravel()

        # Combine original, expanded and heading relevance
        scores = (
            0.20 * original_scores
            + 0.30 * expanded_scores
            + 0.50 * heading_scores
        )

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

    def retrieve(
        self,
        question: str,
        k: int = 4
    ) -> list[Passage]:

        if not question or not question.strip() or k <= 0:
            return []

        return self.rank_passages(
            question,
            question,
            k
        )


class OptimizedHRRetriever(HRRetriever):
    """HR retrieval with query expansion and section ranking."""

    QUERY_EXPANSIONS = {
        # Existing query expansions
        "mandatory": "required",
        "located": "find",
        "upload": "submission",
        "submit": "submission",
        "activate": "activation",
        "enrol": "enroll enrollment",
        "payroll": "pay dates direct deposit",
        "wages": "payroll",
        "paycheck": "payroll",
        "notebook": "laptop",

        # Training and deadline terminology
        "miss": "missed",
        "missed": "miss",
        "late": "missed overdue",
        "overdue": "missed deadline",
        "deadline": "deadlines due date",
        "deadlines": "deadline due date",
        "training": "course courses",
        "course": "training courses",
        "courses": "training course",

        # Benefits enrollment terminology
        "benefit": "benefits",
        "benefits": "benefit",
        "enroll": "enrollment",
        "enrollment": "enroll",
        "enrolling": "enrollment enroll",
        "window": "period",
        "period": "window",
        "eligible": "eligibility"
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

        # Preserve existing vocabulary validation
        if coverage < 0.5 or not matched_terms:
            return []

        expanded_terms = []

        for term in terms:

            expanded_terms.append(term)

            if term in self.QUERY_EXPANSIONS:
                expanded_terms.extend(
                    self.QUERY_EXPANSIONS[term].split()
                )

        term_set = set(expanded_terms)

        # Context-aware training deadline expansion
        training_terms = {
            "training", "course", "courses", "lms"
        }

        deadline_terms = {
            "miss", "missed", "late", "overdue",
            "deadline", "deadlines", "due", "tomorrow"
        }

        if (
            term_set.intersection(training_terms)
            and term_set.intersection(deadline_terms)
        ):
            expanded_terms.extend([
                "employee training",
                "missed deadlines",
                "training deadline",
                "missed deadlines or accessibility",
                "accessibility",
                "missed",
                "deadlines",
                "IT service desk",
                "account access"
            ])
        # Context-aware benefits enrollment expansion
        benefits_terms = {
            "benefit", "benefits"
        }

        enrollment_terms = {
            "enroll", "enrollment", "enrolling",
            "window", "period", "deadline",
            "deadlines", "days", "long", "time"
        }

        if (
            term_set.intersection(benefits_terms)
            and term_set.intersection(enrollment_terms)
        ):
            expanded_terms.extend([
                "benefits enrollment",
                "enrollment window",
                "enrollment period"
            ])

        expanded_terms = list(
            dict.fromkeys(expanded_terms)
        )

        expanded_question = (
            question + " " + " ".join(expanded_terms)
        )

        return self.rank_passages(
            question,
            expanded_question,
            k
        )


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


# Notebook interop (added by Faisal).
# Convert notebook passages to the shared Passage contract.

def adapt_passage(obj) -> Passage:
    """Convert a notebook-style Passage into the shared contract."""

    if isinstance(obj, Passage):
        return obj

    try:
        return Passage(
            text=obj.text,
            doc_id=(
                getattr(obj, "doc_id", None)
                or obj.document_id
            ),
            doc_title=(
                getattr(obj, "doc_title", None)
                or obj.title
            ),
            section=obj.section,
            score=float(
                getattr(obj, "score", 0.0) or 0.0
            ),
            source_file=(
                getattr(obj, "source", "")
                or getattr(obj, "source_file", "")
            ),
            version=getattr(obj, "version", ""),
        )

    except AttributeError as exc:
        raise TypeError(
            f"Cannot adapt {type(obj).__name__} "
            f"to Passage: {exc}. Expected text, "
            f"document_id/doc_id, title/doc_title "
            f"and section."
        ) from exc


def adapt_passages(objs) -> list[Passage]:
    return [adapt_passage(o) for o in objs]
