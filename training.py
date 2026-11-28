import math
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from semantic_annotation_model import ID_TO_ROLE


def compute_span_loss(scores, gold_targets, criterion):
    if scores.shape != gold_targets.shape:
        raise ValueError("Span scores and gold targets must have the same shape")
    if scores.numel() == 0:
        return scores.sum()
    return criterion(scores, gold_targets)


def run_epoch(model, batches, criterion, device, optimizer=None, threshold=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    label_count = 0
    optimizer_steps = 0
    predictions = set()
    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(batches, start=1):
            gold_targets = batch["gold_targets"].to(device)
            if gold_targets.numel() == 0:
                continue
            inputs = batch["input_ids"].to(device)
            spans = batch["candidate_spans"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            scores = model(inputs, spans=spans)
            loss = compute_span_loss(scores, gold_targets, criterion)
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                stage = "training" if training else "evaluation"
                raise RuntimeError(f"Nonfinite span loss in {stage} batch {batch_index}")
            if training:
                loss.backward()
                optimizer.step()
                optimizer_steps += 1

            loss_sum += batch_loss * gold_targets.numel()
            label_count += gold_targets.numel()
            if threshold is not None:
                span_indices, role_ids = (scores.detach().sigmoid() >= threshold).nonzero(as_tuple=True)
                selected_spans = spans[span_indices].cpu().tolist()
                for (row, start, end), role_id in zip(selected_spans, role_ids.cpu().tolist(), strict=True):
                    offset = batch["block_starts"][row]
                    predictions.add((offset + start, offset + end, ID_TO_ROLE[role_id]))

    average_loss = loss_sum / label_count if label_count else None
    return average_loss, optimizer_steps, predictions


def span_metrics(predictions, gold):
    matched = Counter(span[-1] for span in predictions & gold)
    predicted = Counter(span[-1] for span in predictions)
    support = Counter(span[-1] for span in gold)

    def scores(tp, predicted_count, gold_count):
        return {
            "tp": tp,
            "fp": predicted_count - tp,
            "fn": gold_count - tp,
            "support": gold_count,
            "precision": tp / predicted_count if predicted_count else 0.0,
            "recall": tp / gold_count if gold_count else 0.0,
            "f1": 2 * tp / (predicted_count + gold_count) if predicted_count + gold_count else 0.0,
        }

    return {
        "micro": scores(sum(matched.values()), len(predictions), len(gold)),
        "roles": {role: scores(matched[role], predicted[role], support[role]) for role in ID_TO_ROLE},
    }


def save_checkpoint(path, state):
    # Write in the destination directory so replacing the checkpoint is atomic.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
