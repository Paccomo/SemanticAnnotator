import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from semantic_annotation_model import ID_TO_ROLE


SAME_ROLE_OVERLAP_THRESHOLD = 0.8


def select_token_spans(scores, spans, block_starts, threshold, *, document_ids=None, include_scores=False):
    probabilities = scores.detach().sigmoid()
    span_indices, role_ids = (probabilities >= threshold).nonzero(as_tuple=True)
    selected_spans = spans[span_indices].cpu().tolist()
    selected_scores = probabilities[span_indices, role_ids].cpu().tolist() if include_scores else None
    for index, ((row, start, end), role_id) in enumerate(zip(selected_spans, role_ids.cpu().tolist(), strict=True)):
        offset = block_starts[row]
        span = (offset + start, offset + end, ID_TO_ROLE[role_id])
        document_id = document_ids[row] if document_ids is not None else None
        if document_id is not None:
            span = (document_id, *span)
        yield (span, selected_scores[index]) if selected_scores is not None else span


def update_span_scores(span_scores, scores, spans, block_starts, threshold, *, document_ids=None):
    for span, probability in select_token_spans(
        scores, spans, block_starts, threshold, document_ids=document_ids, include_scores=True,
    ):
        span_scores[span] = max(span_scores.get(span, 0.0), probability)


def filter_boundary_variants(span_scores, overlap_threshold=SAME_ROLE_OVERLAP_THRESHOLD):
    """Keep the highest scoring same-role spans that share a boundary."""
    if overlap_threshold is None:
        return set(span_scores)
    if not 0 < overlap_threshold <= 1:
        raise ValueError("Same-role overlap threshold must be greater than 0 and at most 1")

    kept = set()
    lengths_by_start, lengths_by_end = {}, {}
    # The input uses absolute token offsets, with an optional document ID prefix.
    for span in sorted(span_scores, key=lambda span: (-span_scores[span], span[-3:])):
        start, end, role = span[-3:]
        length = end - start
        by_document_role = (*span[:-3], role)
        start_key = (*by_document_role, start)
        end_key = (*by_document_role, end)
        if any(
            min(length, other) >= overlap_threshold * max(length, other)
            for other in (*lengths_by_start.get(start_key, ()), *lengths_by_end.get(end_key, ()))
        ):
            continue
        kept.add(span)
        lengths_by_start.setdefault(start_key, []).append(length)
        lengths_by_end.setdefault(end_key, []).append(length)
    return kept


def predict_annotations(
    model, batches, token_to_character, device, threshold, *,
    same_role_overlap_threshold=SAME_ROLE_OVERLAP_THRESHOLD,
):
    model.eval()
    span_scores = {}
    with torch.inference_mode():
        for batch in batches:
            spans = batch["candidate_spans"].to(device)
            if spans.numel() == 0:
                continue
            scores = model(batch["input_ids"].to(device), spans=spans)
            update_span_scores(span_scores, scores, spans, batch["block_starts"], threshold)

    predictions = filter_boundary_variants(span_scores, same_role_overlap_threshold)
    character_spans = sorted((token_to_character[start], token_to_character[end], role) for start, end, role in predictions)
    return [{"Element": role, "Start": start, "End": end} for start, end, role in character_spans]


def write_annotation_json(path, text, annotations):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            json.dump({"Text": text, "Annotations": annotations}, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
