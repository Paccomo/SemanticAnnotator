"""Local inference using the project's training-time tokenizer and windowing."""
from functools import partial

import torch
from torch.utils.data import DataLoader

from inference import SAME_ROLE_OVERLAP_THRESHOLD, predict_annotations
from main import REQUIRE_TOKENIZER_PIECE_BOUNDARIES, build_blocks, collate_blocks, token_offsets_by_character
from semantic_annotation_model import ID_TO_ROLE, SemanticAnnotationModel
from tokenizer import Tokenizer


class Annotator:
    def __init__(self, path, device="auto"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["metadata"]
        if tuple(meta["roles"]) != ID_TO_ROLE:
            raise ValueError("Incompatible checkpoint roles")
        self.tokenizer = Tokenizer()
        self.tokenizer.vocab = meta["tokenizer"]["vocab"]
        self.tokenizer.merges = meta["tokenizer"]["merges"]
        config = meta["model_config"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = SemanticAnnotationModel(**config)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.batch_size = meta["batch_size"]
        self.overlap = meta["overlap_tokens"]
        self.threshold = meta["decoder_threshold"]
        self.pieces = state.get("require_piece_boundaries", REQUIRE_TOKENIZER_PIECE_BOUNDARIES)
        self.filter_threshold = state.get("same_role_overlap_threshold", SAME_ROLE_OVERLAP_THRESHOLD)

    def annotate(self, text):
        ids = self.tokenizer.encode(text)
        if any(not 0 <= i < self.model.token_embedding_table.num_embeddings or i == self.model.pad_id for i in ids):
            raise ValueError("Invalid token ID")
        offsets = token_offsets_by_character(self.tokenizer, text, ids)
        blocks = build_blocks(
            self.tokenizer, text, {"input_ids": ids, "targets": []},
            self.model.block_size, self.overlap, require_piece_boundaries=self.pieces,
        )
        batches = DataLoader(
            blocks, batch_size=self.batch_size, collate_fn=partial(collate_blocks, pad_id=self.model.pad_id),
        )
        return predict_annotations(
            self.model, batches, {i: c for c, i in offsets.items()}, self.device,
            self.threshold, same_role_overlap_threshold=self.filter_threshold,
        )
