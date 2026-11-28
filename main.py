import argparse
import logging
import math
import platform
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable
from functools import partial
from itertools import accumulate, chain, combinations
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from dataset import ANNOTATION_SUFFIXES, load_dataset, split_documents, split_manifest
from inference import SAME_ROLE_OVERLAP_THRESHOLD, predict_annotations, write_annotation_json
from semantic_annotation_model import ID_TO_ROLE, ROLE_TO_ID, SemanticAnnotationModel
from tokenizer import Tokenizer
from training import run_epoch, save_checkpoint, span_metrics

logger = logging.getLogger(__name__)

# Hyperparameters and run defaults
TOKENIZER_VOCAB_SIZE = 300
TOKENIZER_MIN_OCCURRENCE = 4
CONTEXT_SIZE = 384
OVERLAP_TOKENS = 32
REQUIRE_TOKENIZER_PIECE_BOUNDARIES = True

N_EMBED = 384
N_HEAD = 6
N_LAYER = 2
DROPOUT = 0.1

BATCH_SIZE = 2
EPOCHS = 56
LEARNING_RATE = 3e-4
OPTIMIZER = torch.optim.Adam
MAX_POS_WEIGHT = 10000  # Set a number >= 1 to cap the training-derived weights.
BOUNDARY_LOSS_WEIGHT = 0.65
BOUNDARY_MARGIN = 0.5  # Required gap between gold and incorrect logits for the same role.
SEED = 42
TRAIN_RATIO = 0.9
DEFAULT_DEVICE = "cuda"
SCORE_THRESHOLD = 0.95
PREDICTION_DOCUMENT_STEM = "1"

PERIOD_ABBREVIATIONS = frozenset({
    "d", "dr", "g", "kt", "m", "min", "mln", "mlrd", "nr", "pan", "pvz",
    "proc", "prof", "sek", "t", "tūkst", "val", "y",
})


def token_offsets_by_character(tokenizer: Tokenizer, text: str, input_ids: list[int]):
    token_bytes = [tokenizer.vocab[token_id] for token_id in input_ids]

    token_by_byte_offset: dict[int, int] = {0: 0}
    byte_offset = 0
    for token_offset, raw_token in enumerate(token_bytes, start=1):
        byte_offset += len(raw_token)
        token_by_byte_offset[byte_offset] = token_offset

    token_by_char_offset: dict[int, int] = {0: 0}
    byte_offset = 0
    for char_offset, character in enumerate(text, start=1):
        byte_offset += len(character.encode("utf-8"))
        token_offset = token_by_byte_offset.get(byte_offset)
        if token_offset is not None:
            token_by_char_offset[char_offset] = token_offset
    return token_by_char_offset


def encode_text_and_annotations(tokenizer: Tokenizer, record: dict):
    text = record["Text"]
    input_ids = tokenizer.encode(text)
    token_by_char_offset = token_offsets_by_character(tokenizer, text, input_ids)

    targets = []
    for annotation in record["Annotations"]:
        start: int = annotation["Start"]
        end: int = annotation["End"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
        ):
            raise ValueError(f"Invalid annotation offsets [{start!r}, {end!r})")
        start_token = token_by_char_offset.get(start)
        end_token = token_by_char_offset.get(end)
        if start_token is None or end_token is None:
            raise ValueError(f"Annotation [{start}, {end}) must align with BPE token boundaries")

        targets.append((start_token, end_token, annotation["Element"]))

    return {"input_ids": input_ids, "targets": targets}


def sentence_end_offsets(text: str):
    for match in re.finditer(r"""([.!?]+)["'“”’»)\]}]*(\s+|$)""", text):
        punctuation, spacing = match.groups()
        if punctuation == "." and not any(char in spacing for char in "\r\n"):
            word_start = match.start()
            while word_start > 0 and text[word_start - 1].isalpha():
                word_start -= 1
            word = text[word_start:match.start()]
            if word.casefold() in PERIOD_ABBREVIATIONS or (len(word) == 1 and word.isupper()):
                continue
        yield match.end()


def build_blocks(
    tokenizer: Tokenizer, text: str, example: dict, max_tokens: int, overlap_tokens: int = 32, *,
    protect_targets: bool = True, require_piece_boundaries: bool = False,
):
    if max_tokens < 1 or overlap_tokens < 0:
        raise ValueError("max_tokens must be positive and overlap_tokens must be nonnegative")

    input_ids = example["input_ids"]
    targets = example["targets"]
    total = len(input_ids)
    token_by_char = token_offsets_by_character(tokenizer, text, input_ids)

    changes = [0] * (total + 1)
    if protect_targets:
        for left, right, _ in targets:
            changes[left + 1] += 1
            changes[right] -= 1
    character_cuts = sorted(token_by_char.values())
    aligned_cuts = set(character_cuts)
    candidate_cuts = character_cuts
    candidate_cut_set = aligned_cuts
    if require_piece_boundaries:
        # Use the same pieces as BPE encoding and retain absolute token offsets.
        candidate_cut_set = {
            token_by_char[offset]
            for piece in tokenizer.split_regex.finditer(text)
            for offset in piece.span()
            if offset in token_by_char
        }
        candidate_cuts = sorted(candidate_cut_set)
        if protect_targets:
            unsupported = next((
                (left, right, role) for left, right, role in targets
                if left not in candidate_cut_set or right not in candidate_cut_set
            ), None)
            if unsupported is not None:
                left, right, role = unsupported
                character_by_token = {token: char for char, token in token_by_char.items()}
                raise ValueError(
                    f"Gold {role} span [{character_by_token[left]}, {character_by_token[right]}) starts or ends "
                    "inside a tokenizer piece. Set REQUIRE_TOKENIZER_PIECE_BOUNDARIES = False "
                    "to train with all aligned character boundaries."
                )

    safe_cuts = [
        cut for cut, crossing in enumerate(accumulate(changes))
        if crossing == 0 and cut in aligned_cuts
    ]
    safe_cut_set = set(safe_cuts)

    def safe_token_cuts(char_offsets: Iterable[int]):
        return sorted(safe_cut_set.intersection(token_by_char.get(offset) for offset in char_offsets))

    sentence_cuts = sorted({0, total, *safe_token_cuts(sentence_end_offsets(text))})
    clause_cuts = safe_token_cuts(match.end() for match in re.finditer(r"[,;:]\s+", text))
    word_cuts = sorted({0, total, *safe_token_cuts(
        offset for match in re.finditer(r"\s+", text) for offset in match.span()
    )})

    blocks = []
    start = covered_until = 0
    while covered_until < total:
        limit = min(start + max_tokens, total)
        for cuts in (sentence_cuts, clause_cuts, word_cuts, safe_cuts):
            index = bisect_right(cuts, limit) - 1
            if index >= 0 and cuts[index] > covered_until:
                end = cuts[index]
                break
        else:
            index = bisect_right(character_cuts, limit) - 1
            end = character_cuts[index]
            if end <= covered_until:
                end = limit

            crossing_targets = [target for target in targets if target[0] < end < target[1]]
            boundary = "at a character boundary" if end in aligned_cuts else "inside a UTF-8 character"
            logger.warning(
                "Forced block cut at BPE token %d (%s, limit %d). Gold spans crossing the cut: %s",
                end, boundary, max_tokens, crossing_targets,
            )

        first_boundary = bisect_left(candidate_cuts, start)
        past_last_boundary = bisect_right(candidate_cuts, end)
        blocks.append({
            "start_token": start,
            "input_ids": input_ids[start:end],
            "character_boundaries": [
                token_offset - start for token_offset in candidate_cuts[first_boundary:past_last_boundary]
            ],
            "targets": [
                (left - start, right - start, role)
                for left, right, role in targets
                if start <= left and right <= end and left in candidate_cut_set and right in candidate_cut_set
            ],
        })
        covered_until = end
        previous_start = start
        start = end

        if end < total and overlap_tokens:
            # Leave room for a whole sentence or word whenever the budget allows it.
            next_cut = sentence_cuts[bisect_right(sentence_cuts, end)]
            if next_cut - end > max_tokens:
                next_cut = word_cuts[bisect_right(word_cuts, end)]
            if next_cut - end > max_tokens:
                next_cut = safe_cuts[bisect_right(safe_cuts, end)]
            earliest_start = max(previous_start + 1, end - overlap_tokens, next_cut - max_tokens)
            last_sentence_start = sentence_cuts[bisect_left(sentence_cuts, end) - 1]
            if last_sentence_start >= earliest_start:
                start = last_sentence_start
            else:
                start = min(end, word_cuts[bisect_left(word_cuts, earliest_start)])

    return blocks


def prepare_split(tokenizer, documents, *, training):
    blocks = []
    offsets_by_document = {}
    token_count = 0
    for document in documents:
        document_id, text = document["id"], document["Text"]
        try:
            example = encode_text_and_annotations(tokenizer, document)
            # Validation uses the same windows as export, independent of gold spans.
            document_blocks = build_blocks(
                tokenizer, text, example, CONTEXT_SIZE, OVERLAP_TOKENS, protect_targets=training,
                require_piece_boundaries=REQUIRE_TOKENIZER_PIECE_BOUNDARIES,
            )
        except ValueError as error:
            raise ValueError(f"{document_id}: {error}") from error
        covered_targets = set()
        for block in document_blocks:
            block["document_id"] = document_id
            offset = block["start_token"]
            covered_targets.update((offset + start, offset + end, role) for start, end, role in block["targets"])
        missing = set(example["targets"]) - covered_targets
        if missing:
            if training:
                raise ValueError(
                    f"{document_id}: {len(missing)} gold spans are outside every full window. "
                    "Increase context size or overlap."
                )
            logger.warning(
                "%s: %d gold spans have no candidate under the validation window and boundary settings. "
                "Exact-span metrics count them as misses.",
                document_id, len(missing),
            )
        if not training:
            offsets_by_document[document_id] = {
                token: char for char, token in token_offsets_by_character(tokenizer, text, example["input_ids"]).items()
            }
        blocks.extend(document_blocks)
        token_count += len(example["input_ids"])

    name = "Training" if training else "Validation"
    support = Counter(annotation["Element"] for document in documents for annotation in document["Annotations"])
    word_count = sum(len(document["Text"].split()) for document in documents)
    print(
        f"{name}: {len(documents)} documents, {word_count:,} words, {token_count:,} BPE tokens, "
        f"{sum(support.values()):,} gold spans, {len(blocks):,} blocks"
    )
    print(f"{name} files " + ", ".join(document["id"] for document in documents))
    print(f"{name} role support " + ", ".join(f"{role}={support[role]}" for role in ID_TO_ROLE))
    return blocks, offsets_by_document


def build_boundary_mistakes(candidate_spans, boundaries_by_row, gold_positions):
    """Pair gold span-role labels with candidates that move one boundary."""
    gold_spans = sorted(gold_positions)
    mistakes = []
    for gold_index, (candidate_index, role_id) in enumerate(gold_spans):
        row, start, end = candidate_spans[candidate_index]
        boundaries = boundaries_by_row[row]
        wrong_spans = chain(
            ((row, edge, end) for edge in boundaries if edge < end and edge != start),
            ((row, start, edge) for edge in boundaries if start < edge and edge != end),
        )
        for wrong_span in wrong_spans:
            # The sorted candidate list contains every pair of valid boundaries.
            wrong_index = bisect_left(candidate_spans, wrong_span)
            if (wrong_index, role_id) not in gold_positions:
                mistakes.append((gold_index, wrong_index))

    return {
        "boundary_gold": torch.tensor(gold_spans, dtype=torch.long).reshape(-1, 2),
        "boundary_mistakes": torch.tensor(mistakes, dtype=torch.long).reshape(-1, 2),
    }


def collate_blocks(blocks, pad_id, include_boundary_mistakes=False):
    sequences = [torch.tensor(block["input_ids"], dtype=torch.long) for block in blocks]
    candidate_spans = []
    boundaries_by_row = []
    for row, block in enumerate(blocks):
        length = len(block["input_ids"])
        boundaries = sorted({offset for offset in block["character_boundaries"] if 0 <= offset <= length})
        boundaries_by_row.append(boundaries)
        candidate_spans.extend((row, start, end) for start, end in combinations(boundaries, 2))

    gold_targets = torch.zeros((len(candidate_spans), len(ID_TO_ROLE)), dtype=torch.float32)
    gold_positions = set()
    for row, block in enumerate(blocks):
        for start, end, role in block["targets"]:
            span = (row, start, end)
            candidate_index = bisect_left(candidate_spans, span)
            if candidate_index == len(candidate_spans) or candidate_spans[candidate_index] != span:
                raise ValueError(f"No candidate for gold span ({start}, {end}, {role!r}) in batch row {row}")
            if not isinstance(role, str) or role not in ROLE_TO_ID:
                raise ValueError(f"Unsupported gold role {role!r} for span ({start}, {end}) in batch row {row}")
            role_id = ROLE_TO_ID[role]
            gold_targets[candidate_index, role_id] = 1.0
            if include_boundary_mistakes:
                gold_positions.add((candidate_index, role_id))

    batch = {
        "input_ids": pad_sequence(sequences, batch_first=True, padding_value=pad_id),
        "block_starts": [block.get("start_token") for block in blocks],
        "document_ids": [block.get("document_id") for block in blocks],
        "character_boundaries": [block["character_boundaries"] for block in blocks],
        "candidate_spans": torch.tensor(candidate_spans, dtype=torch.long).reshape(-1, 3),
        "gold_targets": gold_targets,
        "targets": [block["targets"] for block in blocks],
    }
    if include_boundary_mistakes:
        batch.update(build_boundary_mistakes(candidate_spans, boundaries_by_row, gold_positions))
    return batch


def estimate_pos_weight(train_batches, max_pos_weight=None):
    if max_pos_weight is not None and (not math.isfinite(max_pos_weight) or max_pos_weight < 1):
        raise ValueError("max_pos_weight must be finite and at least 1")

    positive_counts = torch.zeros(len(ID_TO_ROLE), dtype=torch.long)
    candidate_count = 0
    for batch in train_batches:
        gold_targets = batch["gold_targets"]
        positive_counts += gold_targets.sum(dim=0, dtype=torch.long)
        candidate_count += gold_targets.shape[0]
    if candidate_count == 0:
        raise ValueError("The training split contains no eligible span candidates")

    negative_counts = candidate_count - positive_counts
    weights = (negative_counts / positive_counts.clamp_min(1)).clamp(min=1.0, max=max_pos_weight)
    missing_roles = [role for role, count in zip(ID_TO_ROLE, positive_counts.tolist()) if count == 0]
    if missing_roles:
        logger.warning("Using positive weight 1 for roles with no training positives: %s", ", ".join(missing_roles))
    return weights.masked_fill(positive_counts == 0, 1.0)


def export_document_predictions(output_dir, document, device, threshold_override):
    checkpoint_path = output_dir / "latest.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    if tuple(metadata["roles"]) != ID_TO_ROLE:
        raise ValueError("Checkpoint role mapping does not match the model role inventory")

    text = document["Text"]

    tokenizer = Tokenizer()
    tokenizer.vocab = metadata["tokenizer"]["vocab"]
    tokenizer.merges = metadata["tokenizer"]["merges"]
    input_ids = tokenizer.encode(text)
    token_to_character = {
        token: character for character, token in token_offsets_by_character(tokenizer, text, input_ids).items()
    }
    config = metadata["model_config"]
    require_piece_boundaries = checkpoint.get("require_piece_boundaries", REQUIRE_TOKENIZER_PIECE_BOUNDARIES)
    blocks = build_blocks(
        tokenizer, text, {"input_ids": input_ids, "targets": []}, config["block_size"], metadata["overlap_tokens"],
        require_piece_boundaries=require_piece_boundaries,
    )
    batches = DataLoader(
        blocks, batch_size=metadata["batch_size"], collate_fn=partial(collate_blocks, pad_id=config["pad_id"]),
    )
    model = SemanticAnnotationModel(**config).to(device)
    model.load_state_dict(checkpoint["model"])
    threshold = metadata["decoder_threshold"] if threshold_override is None else threshold_override
    overlap_threshold = checkpoint.get("same_role_overlap_threshold", SAME_ROLE_OVERLAP_THRESHOLD)
    annotations = predict_annotations(
        model, batches, token_to_character, device, threshold, same_role_overlap_threshold=overlap_threshold,
    )

    stem = document["id"].rsplit(".", 2)[0]
    threshold_suffix = "" if threshold_override is None else f".threshold-{threshold_override:g}"
    path = output_dir / f"{stem}.final{threshold_suffix}.annotations.json"
    write_annotation_json(path, text, annotations)
    print(
        f"Exported {len(annotations):,} predictions for {document['id']} from epoch {checkpoint['epoch']} "
        f"({checkpoint_path.name}) "
        f"at threshold {threshold:g} to {path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and validate on separate documents and export final predictions.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=DEFAULT_DEVICE)
    parser.add_argument("--data-dir", type=Path, default=Path("Data"), help="Annotation directory (default Data).")
    parser.add_argument(
        "--train-ratio", type=float, default=TRAIN_RATIO,
        help=f"Fraction of documents for training, rounded up (default {TRAIN_RATIO:g}).",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help=f"Total epochs (default {EPOCHS}), or 0 for a forward-only check.",
    )
    parser.add_argument(
        "--learning-rate", type=float, help=f"{OPTIMIZER.__name__} learning rate (fresh-run default {LEARNING_RATE:g}).",
    )
    parser.add_argument("--output-dir", type=Path, help="Checkpoint directory. Defaults to a new run under build/training.")
    parser.add_argument("--resume", action="store_true", help="Continue from latest.pt in --output-dir.")
    parser.add_argument("--export-threshold", type=float, help="Override the checkpoint threshold for export only.")
    args = parser.parse_args()
    if args.epochs < 0:
        parser.error("--epochs must be nonnegative")
    if not 0 < args.train_ratio < 1:
        parser.error("--train-ratio must be between 0 and 1, exclusive")
    learning_rate = args.learning_rate if args.learning_rate is not None else LEARNING_RATE
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        parser.error("The learning rate must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in (BOUNDARY_LOSS_WEIGHT, BOUNDARY_MARGIN)):
        parser.error("BOUNDARY_LOSS_WEIGHT and BOUNDARY_MARGIN must be finite and nonnegative")
    if args.resume and (args.output_dir is None or args.epochs == 0):
        parser.error("--resume requires --output-dir and a positive --epochs total")
    if args.export_threshold is not None and not 0 <= args.export_threshold <= 1:
        parser.error("--export-threshold must be between 0 and 1")
    device_type = args.device
    if device_type == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this PyTorch environment")
    device = torch.device(device_type)
    device_name = f"CUDA ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "CPU"
    print(f"Using {device_name}")

    project_dir = Path(__file__).resolve().parent
    data_dir = (project_dir / args.data_dir).resolve()
    documents = load_dataset(data_dir)
    train, validation = split_documents(documents, args.train_ratio, SEED)
    if not validation:
        logger.warning("Held-out validation needs at least two independent documents.")

    tokenizer = Tokenizer(minimum_occurrence=TOKENIZER_MIN_OCCURRENCE)
    tokenizer.train((document["Text"] for document in train), vocab_length=TOKENIZER_VOCAB_SIZE, print_progress=False)
    train_blocks, _ = prepare_split(tokenizer, train, training=True)
    validation_blocks, validation_offsets = prepare_split(tokenizer, validation, training=False)

    pad_id = max(tokenizer.vocab) + 1
    collate_batch = partial(collate_blocks, pad_id=pad_id)
    collate_training_batch = partial(
        collate_blocks, pad_id=pad_id, include_boundary_mistakes=bool(args.epochs and BOUNDARY_LOSS_WEIGHT),
    )
    train_rng = torch.Generator().manual_seed(SEED)
    train_batches = DataLoader(
        train_blocks, batch_size=BATCH_SIZE, shuffle=args.epochs > 0, generator=train_rng, collate_fn=collate_training_batch,
    )
    validation_batches = DataLoader(validation_blocks, batch_size=BATCH_SIZE, collate_fn=collate_batch)
    weight_batches = DataLoader(train_blocks, batch_size=BATCH_SIZE, collate_fn=collate_batch)
    pos_weight = estimate_pos_weight(weight_batches, max_pos_weight=MAX_POS_WEIGHT)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(device)
    torch.manual_seed(SEED)
    model_config = dict(
        vocab_size=pad_id + 1,
        n_embed=N_EMBED,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=CONTEXT_SIZE,
        dropout=DROPOUT,
        pad_id=pad_id,
    )
    model = SemanticAnnotationModel(**model_config).to(device)
    optimizer = OPTIMIZER(model.parameters(), lr=learning_rate)

    if args.epochs and BOUNDARY_LOSS_WEIGHT:
        print(f"Training loss includes boundary ranking (weight {BOUNDARY_LOSS_WEIGHT:g}, logit margin {BOUNDARY_MARGIN:g})")
    validation_gold = {
        (document["id"], annotation["Start"], annotation["End"], annotation["Element"])
        for document in validation
        for annotation in document["Annotations"]
    }
    metadata = {
        "model_config": model_config,
        "tokenizer": {"vocab": tokenizer.vocab, "merges": tokenizer.merges},
        "roles": ID_TO_ROLE,
        "decoder_threshold": SCORE_THRESHOLD,
        "batch_size": BATCH_SIZE,
        "overlap_tokens": OVERLAP_TOKENS,
        "seed": SEED,
        "split": split_manifest(train, validation, args.train_ratio, SEED),
    }
    first_epoch, total_steps, best_epoch, best_f1 = 1, 0, 0, -1.0
    if args.epochs:
        if args.output_dir is None:
            training_dir = project_dir / "build" / "training"
            training_dir.mkdir(parents=True, exist_ok=True)
            output_dir = Path(mkdtemp(prefix="run-", dir=training_dir))
        else:
            output_dir = (project_dir / args.output_dir).resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
        latest_path = output_dir / "latest.pt"
        best_path = output_dir / "best.pt"
        if args.resume:
            checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
            if checkpoint["metadata"]["split"] != metadata["split"]:
                parser.error("Checkpoint split or annotation files have changed. Start a fresh run for this dataset.")
            if checkpoint.get("train_require_piece_boundaries", False) != REQUIRE_TOKENIZER_PIECE_BOUNDARIES:
                parser.error("Checkpoint used different training span boundaries. Start a fresh run for this setup.")
            if checkpoint["metadata"] != metadata or not torch.equal(checkpoint["pos_weight"], pos_weight):
                parser.error("Checkpoint configuration does not match the current training setup")
            if checkpoint.get("optimizer_name", "Adam") != OPTIMIZER.__name__:
                parser.error(f"The checkpoint optimizer does not match {OPTIMIZER.__name__}")
            if checkpoint["epoch"] >= args.epochs:
                parser.error("--epochs must be greater than the checkpoint epoch")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if args.learning_rate is not None:
                optimizer.param_groups[0]["lr"] = args.learning_rate
            torch.set_rng_state(checkpoint["torch_rng"])
            train_rng.set_state(checkpoint["train_rng"])
            if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
            first_epoch = checkpoint["epoch"] + 1
            total_steps = checkpoint["optimizer_steps"]
            if (
                checkpoint.get("same_role_overlap_threshold") == SAME_ROLE_OVERLAP_THRESHOLD
                and checkpoint.get("require_piece_boundaries", False) == REQUIRE_TOKENIZER_PIECE_BOUNDARIES
            ):
                best_epoch = checkpoint["best_epoch"]
                best_f1 = checkpoint["best_f1"]
                if best_epoch == checkpoint["epoch"]:
                    save_checkpoint(best_path, checkpoint)
            else:
                print("Validation filtering changed. Comparing best F1 from the resumed epochs.")
        elif latest_path.exists() or best_path.exists():
            parser.error("Checkpoint files already exist in --output-dir. Use --resume or choose another directory")
        print(f"Checkpoints under {output_dir}")

    epochs = range(first_epoch, args.epochs + 1) if args.epochs else (0,)
    for epoch in epochs:
        train_loss, steps, _ = run_epoch(
            model, train_batches, criterion, device, optimizer=optimizer if epoch else None,
            boundary_loss_weight=BOUNDARY_LOSS_WEIGHT, boundary_margin=BOUNDARY_MARGIN,
        )
        validation_loss, _, token_predictions = run_epoch(
            model, validation_batches, criterion, device, threshold=SCORE_THRESHOLD,
            same_role_overlap_threshold=SAME_ROLE_OVERLAP_THRESHOLD,
        )
        predictions = {
            (document_id, validation_offsets[document_id][start], validation_offsets[document_id][end], role)
            for document_id, start, end, role in token_predictions
        }
        metrics = span_metrics(predictions, validation_gold) if validation else None
        total_steps += steps
        train_display = f"{train_loss:.6f}" if train_loss is not None else "unavailable"
        validation_display = f"{validation_loss:.6f}" if validation_loss is not None else "unavailable"
        summary = f"Epoch {epoch} | updates {steps} | train loss {train_display} | validation loss {validation_display}"
        if metrics is None:
            print(summary + " | validation exact span scores unavailable")
        else:
            micro = metrics["micro"]
            print(
                summary + f" | validation exact span P {micro['precision']:.4f} "
                f"R {micro['recall']:.4f} F1 {micro['f1']:.4f}"
            )
            print("Validation role F1 " + ", ".join(f"{role}={score['f1']:.4f}" for role, score in metrics["roles"].items()))

        if epoch:
            is_best = metrics is not None and metrics["micro"]["f1"] > best_f1
            if is_best:
                best_f1, best_epoch = metrics["micro"]["f1"], epoch
            checkpoint = {
                "metadata": metadata,
                "model": model.state_dict(),
                "optimizer_name": OPTIMIZER.__name__,
                "optimizer": optimizer.state_dict(),
                "pos_weight": pos_weight,
                "boundary_loss_weight": BOUNDARY_LOSS_WEIGHT,
                "boundary_margin": BOUNDARY_MARGIN,
                "same_role_overlap_threshold": SAME_ROLE_OVERLAP_THRESHOLD,
                "require_piece_boundaries": REQUIRE_TOKENIZER_PIECE_BOUNDARIES,
                "train_require_piece_boundaries": REQUIRE_TOKENIZER_PIECE_BOUNDARIES,
                "epoch": epoch,
                "optimizer_steps": total_steps,
                "best_epoch": best_epoch,
                "best_f1": best_f1,
                "selection_metric": "validation exact span micro F1",
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_metrics": metrics,
                "torch_rng": torch.get_rng_state(),
                "train_rng": train_rng.get_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "versions": {"python": platform.python_version(), "torch": str(torch.__version__)},
            }
            save_checkpoint(latest_path, checkpoint)
            if is_best:
                save_checkpoint(best_path, checkpoint)

    if args.epochs:
        documents_by_id = {document["id"]: document for document in documents}
        prediction_document = next((
            documents_by_id[filename]
            for suffix in ANNOTATION_SUFFIXES
            if (filename := PREDICTION_DOCUMENT_STEM + suffix) in documents_by_id
        ), None)
        if prediction_document is None:
            logger.warning("Prediction export skipped: %s.annotations.json is missing.", PREDICTION_DOCUMENT_STEM)
        else:
            export_document_predictions(output_dir, prediction_document, device, args.export_threshold)
