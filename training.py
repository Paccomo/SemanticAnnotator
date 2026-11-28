import math
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from inference import SAME_ROLE_OVERLAP_THRESHOLD, filter_boundary_variants, update_span_scores
from semantic_annotation_model import ID_TO_ROLE


def compute_span_loss(scores, gold_targets, criterion):
    if scores.shape != gold_targets.shape:
        raise ValueError("Span scores and gold targets must have the same shape")
    if scores.numel() == 0:
        return scores.sum()
    return criterion(scores, gold_targets)


def compute_boundary_loss(scores, boundary_gold, boundary_mistakes, margin):
    if boundary_mistakes.numel() == 0:
        return scores.new_zeros(())

    correct_indices, roles = boundary_gold.unbind(dim=1)
    gold_indices, wrong_indices = boundary_mistakes.unbind(dim=1)
    correct_scores = scores[correct_indices, roles]
    wrong_scores = scores[wrong_indices, roles[gold_indices]]
    violations = (margin + wrong_scores - correct_scores[gold_indices]).relu()
    # Train against the highest-scoring mistake for each gold span and role.
    hardest = torch.zeros_like(correct_scores).scatter_reduce(0, gold_indices, violations, reduce="amax")
    return hardest.mean()


def run_epoch(
    model, batches, criterion, device, optimizer=None, threshold=None, *, boundary_loss_weight=0.0, boundary_margin=0.5,
    same_role_overlap_threshold=SAME_ROLE_OVERLAP_THRESHOLD,
):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    label_count = 0
    optimizer_steps = 0
    span_scores = {}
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
            if training and boundary_loss_weight:
                boundary_loss = compute_boundary_loss(
                    scores, batch["boundary_gold"].to(device), batch["boundary_mistakes"].to(device), boundary_margin,
                )
                loss = loss + boundary_loss_weight * boundary_loss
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
                update_span_scores(
                    span_scores, scores, spans, batch["block_starts"], threshold, document_ids=batch.get("document_ids"),
                )

    average_loss = loss_sum / label_count if label_count else None
    predictions = filter_boundary_variants(span_scores, same_role_overlap_threshold)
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
