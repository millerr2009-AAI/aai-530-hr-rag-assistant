
"""Test HR retrieval against the actual evaluation questions."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hr_assistant.retrieval import build_index


def evidence_coverage(case, passages):
    groups = case["evidence_groups"]

    if not groups:
        return "not_applicable"

    retrieved = {
        (p.doc_id, p.section)
        for p in passages
    }

    covered = [
        any(
            (source["doc_id"], source["section"])
            in retrieved
            for source in group["alternatives"]
        )
        for group in groups
    ]

    if all(covered):
        return "all"

    return "some" if any(covered) else "none"


def main():

    questions_file = (
        ROOT / "evaluation" / "questions.json"
    )

    with questions_file.open(encoding="utf-8") as file:
        cases = json.load(file)["cases"]

    build_index.cache_clear()
    retriever = build_index()

    target_ids = {"DEV04", "DEV05"}
    target_results = {}
    summary = []

    print("=" * 70)
    print("HR DOCUMENT RETRIEVAL TEST")
    print("=" * 70)
    print(f"Indexed passages: {len(retriever.passages)}")

    for case in cases:

        question_id = case["question_id"]
        question = case["question"]

        passages = retriever.retrieve(question, k=4)
        coverage = evidence_coverage(case, passages)

        print("\n" + "=" * 70)
        print(f"Test: {question_id}")
        print(f"Question: {question}")
        print(f"Evidence coverage: {coverage}")

        print("\nRetrieved passages:")

        if not passages:
            print("No passages retrieved.")

        for rank, passage in enumerate(passages, 1):

            print(f"\nRank: {rank}")
            print(f"Document: {passage.doc_id}")
            print(f"Section: {passage.section}")
            print(f"Score: {passage.score:.4f}")

            if question_id in target_ids:
                print(f"Text: {passage.text}")

        if question_id in target_ids:

            success = coverage == "all"
            target_results[question_id] = success

            print("\nExpected evidence:")
            print(json.dumps(
                case["evidence_groups"],
                indent=2
            ))

            print(
                "\nTARGET RESULT:",
                "PASS" if success else "FAIL"
            )

        summary.append(
            (question_id, coverage, len(passages))
        )

    print("\n" + "=" * 70)
    print("RETRIEVAL SUMMARY")
    print("=" * 70)

    for question_id, coverage, count in summary:
        print(
            f"{question_id}: "
            f"{coverage} | {count} passages"
        )

    print("\nTARGET TEST RESULTS")

    for question_id in sorted(target_ids):
        passed = target_results.get(question_id, False)
        print(
            f"{question_id}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    passed_count = sum(target_results.values())

    print(
        f"\nTarget tests passed: "
        f"{passed_count}/{len(target_ids)}"
    )

    print("No LLM or API requests were made.")

    if (
        set(target_results) != target_ids
        or not all(target_results.values())
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
