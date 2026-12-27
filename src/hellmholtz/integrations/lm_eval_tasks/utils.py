"""Document helpers for the hellm_* tasks. lm-eval loads this file by path."""

import hashlib
import random
from typing import Any

LETTERS = "ABCD"


def pubmedqa_doc_to_text(doc: dict[str, Any]) -> str:
    abstract = "\n".join(doc["context"]["contexts"])
    return (
        f"Abstract: {abstract}\nQuestion: {doc['question']}\n"
        "Answer with one word: yes, no or maybe.\nAnswer:"
    )


def add_options(doc: dict[str, Any]) -> dict[str, Any]:
    """Mix the correct SciQ answer into the distractors, in the same order on every run."""
    options = [doc[k] for k in ("correct_answer", "distractor1", "distractor2", "distractor3")]
    seed = hashlib.sha256(f"{doc['question']}|{doc['correct_answer']}".encode()).hexdigest()
    random.Random(seed).shuffle(options)  # nosec B311
    listed = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, options, strict=True))
    return {**doc, "options": listed, "answer": LETTERS[options.index(doc["correct_answer"])]}


def sciq_process_docs(dataset: Any) -> Any:
    return dataset.map(add_options)
