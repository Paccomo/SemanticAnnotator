import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from semantic_annotation_model import ID_TO_ROLE


def select_token_spans(scores, spans, block_starts, threshold, *, document_ids=None):
    span_indices, role_ids = (scores.detach().sigmoid() >= threshold).nonzero(as_tuple=True)
    selected_spans = spans[span_indices].cpu().tolist()
    for (row, start, end), role_id in zip(selected_spans, role_ids.cpu().tolist(), strict=True):
        offset = block_starts[row]
        span = (offset + start, offset + end, ID_TO_ROLE[role_id])
        document_id = document_ids[row] if document_ids is not None else None
        yield (document_id, *span) if document_id is not None else span


def predict_annotations(model, batches, token_to_character, device, threshold):
    model.eval()
    predictions = set()
    with torch.inference_mode():
        for batch in batches:
            spans = batch["candidate_spans"].to(device)
            if spans.numel() == 0:
                continue
            scores = model(batch["input_ids"].to(device), spans=spans)
            predictions.update(select_token_spans(scores, spans, batch["block_starts"], threshold))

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
