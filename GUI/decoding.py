"""Merge window predictions and recover absolute character offsets."""

import torch

from .network import ID_TO_ROLE


SAME_ROLE_OVERLAP_THRESHOLD = 0.8


def update_span_scores(span_scores, scores, spans, block_starts, threshold):
    probabilities = scores.sigmoid()
    indices, roles = (probabilities >= threshold).nonzero(as_tuple=True)
    selected = spans[indices].tolist()
    values = probabilities[indices, roles].tolist()
    for (row, start, end), role, score in zip(selected, roles.tolist(), values, strict=True):
        offset = block_starts[row]
        span = (offset + start, offset + end, ID_TO_ROLE[role])
        span_scores[span] = max(span_scores.get(span, 0.0), score)


def filter_boundary_variants(span_scores, overlap_threshold=SAME_ROLE_OVERLAP_THRESHOLD):
    """Keep the highest scoring same-role spans that share a boundary."""
    if overlap_threshold is None:
        return set(span_scores)
    if not 0 < overlap_threshold <= 1:
        raise ValueError("Same-role overlap threshold must be greater than 0 and at most 1")

    kept = set()
    lengths_by_start, lengths_by_end = {}, {}
    for span in sorted(span_scores, key=lambda span: (-span_scores[span], span)):
        start, end, role = span
        length = end - start
        start_key = (role, start)
        end_key = (role, end)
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
