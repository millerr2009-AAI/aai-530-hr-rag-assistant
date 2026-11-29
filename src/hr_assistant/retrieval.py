"""TF-IDF retrieval over the HR corpus.

The algorithm is Arslan's, from `Feature2_HR_Document_Search_and_Retrieval_Fixed.ipynb`:
section-aware chunking with a word-window fallback, a TF-IDF index over
"title + section + text" with bigrams and sublinear term frequency, and cosine similarity
with zero-score results dropped. Nothing about the retrieval behaviour is changed here.

What this module adds is only what integration needs:

  * it is importable, so the pipeline and the evaluation can call it (a notebook cannot be)
  * it emits the shared `Passage` from contracts.py, so the field names match what the
    pipeline and Russell's evaluation already read (`doc_id`, `doc_title`)
  * `adapt_passage()` converts a notebook-style Passage for anyone still working there

Arslan: if you change the retrieval logic in the notebook, change it here too, or better,
let's delete the duplicate and keep this module as the single copy.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .contracts import CORPUS_DIR, Passage

# Arslan's chunking parameters. With this corpus every "## " section is well under 150
# words, so the window never splits a section and the result is exactly one chunk per
# section: 36 chunks over 7 documents. That matters because Russell's evaluation matches on
# (doc_id, section) pairs, which only works while sections stay whole.
CHUNK_WORDS = 150
CHUNK_OVERLAP = 30

_TITLE_RE = re.compile(r"(?m)^#\s+(.+)$")
_DOCID_RE = re.compile(r"(?mi)^Document ID:\s*(.+)$")
_VERSION_RE = re.compile(r"(?mi)^Version:\s*(.+)$")
_HEADING_RE = re.compile(r"(?m)^#{2,3}\s+(.+?)\s*$")


def parse_file(path: Path, chunk_words: int = CHUNK_WORDS,
               overlap: int = CHUNK_OVERLAP) -> list[Passage]:
    """Split one HR document into Passages, preserving title, Document ID and section."""
    if chunk_words <= 0 or not (0 <= overlap < chunk_words):
        raise ValueError("Require chunk_words > overlap >= 0")

    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig")

    title_m, id_m, ver_m = (_TITLE_RE.search(raw), _DOCID_RE.search(raw),
                            _VERSION_RE.search(raw))
    doc_title = (title_m.group(1).strip() if title_m
                 else path.stem.split("_", 1)[-1].replace("_", " "))
    doc_id = id_m.group(1).strip() if id_m else path.stem
    version = ver_m.group(1).strip() if ver_m else ""

    headings = list(_HEADING_RE.finditer(raw))
    if headings:
        sections = [
            (h.group(1).strip(),
             raw[h.end():(headings[i + 1].start() if i + 1 < len(headings) else len(raw))].strip())
            for i, h in enumerate(headings)
        ]
    else:
        sections = [("General", raw.strip())]

    passages: list[Passage] = []
    step = chunk_words - overlap
    for section, body in sections:
        words = body.split()
        for start in range(0, len(words), step):
            chunk = words[start:start + chunk_words]
            if chunk:
                passages.append(Passage(
                    text=" ".join(chunk), doc_id=doc_id, doc_title=doc_title,
                    section=section, source_file=path.name, version=version))
            if start + chunk_words >= len(words):
                break
    return passages


def load_corpus(corpus_dir: str | Path = CORPUS_DIR) -> list[Passage]:
    """Parse every .txt in the corpus directory into Passages."""
    directory = Path(corpus_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {directory.resolve()}. The HR documents live in "
            f"'{CORPUS_DIR}' relative to the repository root.")
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt documents in {directory.resolve()}")

    passages: list[Passage] = []
    for f in files:
        passages.extend(parse_file(f))
    if not passages:
        raise ValueError("No searchable passages were created from the corpus")
    return passages


class TfidfRetriever:
    """Satisfies the `Retriever` protocol from contracts.py.

        retriever = TfidfRetriever()                 # loads and indexes the corpus
        passages = retriever.retrieve("How do I enroll in benefits?", k=4)
    """

    def __init__(self, corpus_dir: str | Path = CORPUS_DIR,
                 passages: Sequence[Passage] | None = None) -> None:
        self.passages: list[Passage] = (list(passages) if passages is not None
                                        else load_corpus(corpus_dir))
        # Indexing title and section alongside the body lets a question match a heading
        # even when the wording does not appear in the paragraph itself.
        corpus = [f"{p.doc_title} {p.section} {p.text}" for p in self.passages]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(corpus)

    def __len__(self) -> int:
        return len(self.passages)

    def retrieve(self, question: str, k: int = 4) -> list[Passage]:
        """Top `k` passages by cosine similarity, best first. [] when nothing matches."""
        if not isinstance(question, str) or not question.strip() or k <= 0:
            return []
        scores = cosine_similarity(self.vectorizer.transform([question]),
                                   self.matrix).ravel()
        ranked = scores.argsort()[::-1]
        out: list[Passage] = []
        for i in ranked:
            if scores[i] <= 0:
                break                      # ranked descending, so the rest are zero too
            p = self.passages[i]
            out.append(Passage(text=p.text, doc_id=p.doc_id, doc_title=p.doc_title,
                               section=p.section, score=float(scores[i]),
                               source_file=p.source_file, version=p.version))
            if len(out) == k:
                break
        return out


def adapt_passage(obj: Any) -> Passage:
    """Convert a notebook-style Passage into the shared contract Passage.

    The notebook class uses `document_id` and `title` where the contract uses `doc_id` and
    `doc_title`. The pipeline and the evaluation both read the contract names, so anything
    coming from the notebook has to be translated before it crosses into them.
    """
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


def adapt_passages(objs: Iterable[Any]) -> list[Passage]:
    return [adapt_passage(o) for o in objs]
