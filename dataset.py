import hashlib
import json
import math
import random
from itertools import combinations
from pathlib import Path

from semantic_annotation_model import ROLE_TO_ID


ANNOTATION_SUFFIXES = (".annotations.json", ".annotation.json")


def read_document(path: Path, suffix: str):
    with path.open(encoding="utf-8", newline="") as file:
        record = json.load(file)
    if not isinstance(record, dict) or set(record) != {"Text", "Annotations"}:
        raise ValueError("Expected exactly Text and Annotations fields")
    text, annotations = record["Text"], record["Annotations"]
    if not isinstance(text, str) or not isinstance(annotations, list):
        raise ValueError("Text must be a string and Annotations must be an array")
    text.encode("utf-8")  # Reject invalid Unicode surrogates, including in JSON escapes.

    previous = None
    for number, annotation in enumerate(annotations, 1):
        if not isinstance(annotation, dict) or set(annotation) != {"Element", "Start", "End"}:
            raise ValueError(f"Annotation {number}: expected Element, Start, and End fields")
        role, start, end = annotation["Element"], annotation["Start"], annotation["End"]
        if not isinstance(role, str) or role not in ROLE_TO_ID:
            raise ValueError(f"Annotation {number}: unsupported role {role!r}")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError(f"Annotation {number}: invalid offsets [{start!r}, {end!r})")
        span = (start, end, role)
        if previous is not None and span <= previous:
            problem = "duplicate" if span == previous else "out of order"
            raise ValueError(f"Annotation {number}: {problem} span {span!r}")
        previous = span

    source_path = path.with_name(path.name.removesuffix(suffix) + ".txt")
    if source_path.is_file():
        with source_path.open(encoding="utf-8", newline="") as source:
            if source.read() != text:
                raise ValueError(f"Text differs from {source_path.name}")
    return {"id": path.name, **record}


def load_dataset(data_dir: Path):
    documents = []
    errors = []
    for suffix in ANNOTATION_SUFFIXES:
        for path in sorted(data_dir.glob(f"*{suffix}")):
            stem = path.name[:-len(suffix)].casefold()
            # Prediction exports use the annotation schema and these reserved filename endings.
            if not path.is_file() or stem.endswith(".final") or ".final.threshold-" in stem:
                continue
            try:
                documents.append(read_document(path, suffix))
            except (OSError, ValueError) as error:
                errors.append(f"{path}: {error}")
    if errors:
        raise ValueError("Invalid annotation files:\n" + "\n".join(errors))
    if not documents:
        raise ValueError(f"No annotation files found in {data_dir}")
    return sorted(documents, key=lambda document: document["id"])


def related_document_groups(documents):
    """Group duplicate and near-duplicate text, including excerpts of longer documents."""
    words = [document["Text"].casefold().split() for document in documents]
    shingles = [set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:])) for tokens in words]
    parents = list(range(len(documents)))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    for left, right in combinations(range(len(documents)), 2):
        smaller = min(len(shingles[left]), len(shingles[right]))
        if words[left] == words[right] or (
            smaller >= 5 and len(shingles[left] & shingles[right]) / smaller >= 0.8
        ):
            parents[root(right)] = root(left)

    groups = {}
    for index, document in enumerate(documents):
        groups.setdefault(root(index), []).append(document)
    return list(groups.values())


def split_documents(documents, train_ratio, seed):
    groups = related_document_groups(documents)
    random.Random(seed).shuffle(groups)
    if len(groups) < 2:
        return documents, []

    # Round up for training, reserving at least one independent group for validation.
    validation_remaining = max(1, len(documents) - math.ceil(train_ratio * len(documents)))
    train, validation = [], []
    for group in reversed(groups):
        if len(group) <= validation_remaining:
            validation.extend(group)
            validation_remaining -= len(group)
        else:
            train.append(group)
    if not validation:
        smallest = min(range(len(train)), key=lambda index: len(train[index]))
        validation.extend(train.pop(smallest))
    return [document for group in reversed(train) for document in group], list(reversed(validation))


def split_manifest(train, validation, train_ratio, seed):
    def fingerprints(documents):
        return {
            document["id"]: hashlib.sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()
            for document in documents
        }

    return {
        "seed": seed,
        "train_ratio": train_ratio,
        "train": fingerprints(train),
        "validation": fingerprints(validation),
    }
