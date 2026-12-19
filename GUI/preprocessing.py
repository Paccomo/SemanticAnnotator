"""Encode original text and prepare overlapping windows for inference."""

import re
from bisect import bisect_left, bisect_right
from itertools import combinations

import regex
import torch
from torch.nn.utils.rnn import pad_sequence


class Tokenizer:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        self.merges = merges
        self.split_regex = regex.compile(r"\p{L}[\p{L}\p{M}]*|\p{N}+|\s+|[^\s\p{L}\p{N}]")

    @staticmethod
    def _merge(ids, pair, idx):
        new_ids = []
        i = 0

        while i < len(ids):
            if (
                i < len(ids) - 1
                and ids[i] == pair[0]
                and ids[i + 1] == pair[1]
            ):
                new_ids.append(idx)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1

        return new_ids

    def encode(self, text):
        encoded = []
        for piece in self.split_regex.findall(text):
            ids = list(piece.encode("utf-8"))
            while len(ids) >= 2:
                pairs = zip(ids, ids[1:])
                pair = min((pair for pair in pairs if pair in self.merges), key=self.merges.get, default=None)
                if pair is None:
                    break
                ids = self._merge(ids, pair, self.merges[pair])
            encoded.extend(ids)
        return encoded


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


def build_blocks(tokenizer, text, input_ids, token_by_char, max_tokens, overlap_tokens, *, require_piece_boundaries):
    if max_tokens < 1 or overlap_tokens < 0:
        raise ValueError("Invalid context length or overlap")

    total = len(input_ids)
    character_cuts = sorted(token_by_char.values())
    candidate_cuts = character_cuts
    if require_piece_boundaries:
        candidate_cuts = sorted({
            token_by_char[offset]
            for piece in tokenizer.split_regex.finditer(text)
            for offset in piece.span()
            if offset in token_by_char
        })

    def safe_token_cuts(char_offsets):
        return sorted({token_by_char[offset] for offset in char_offsets if offset in token_by_char})

    sentence_cuts = sorted({0, total, *safe_token_cuts(sentence_end_offsets(text))})
    clause_cuts = safe_token_cuts(match.end() for match in re.finditer(r"[,;:]\s+", text))
    word_cuts = sorted({0, total, *safe_token_cuts(
        offset for match in re.finditer(r"\s+", text) for offset in match.span()
    )})

    blocks = []
    start = covered_until = 0
    while covered_until < total:
        limit = min(start + max_tokens, total)
        for cuts in (sentence_cuts, clause_cuts, word_cuts, character_cuts):
            index = bisect_right(cuts, limit) - 1
            if index >= 0 and cuts[index] > covered_until:
                end = cuts[index]
                break
        else:
            # A single character may require more tokens than fit in a window.
            end = limit

        first_boundary = bisect_left(candidate_cuts, start)
        past_last_boundary = bisect_right(candidate_cuts, end)
        blocks.append({
            "start_token": start,
            "input_ids": input_ids[start:end],
            "character_boundaries": [
                token_offset - start for token_offset in candidate_cuts[first_boundary:past_last_boundary]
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
                next_cut = character_cuts[bisect_right(character_cuts, end)]
            earliest_start = max(previous_start + 1, end - overlap_tokens, next_cut - max_tokens)
            last_sentence_start = sentence_cuts[bisect_left(sentence_cuts, end) - 1]
            if last_sentence_start >= earliest_start:
                start = last_sentence_start
            else:
                start = min(end, word_cuts[bisect_left(word_cuts, earliest_start)])

    return blocks


def collate_blocks(blocks, pad_id):
    sequences = [torch.tensor(block["input_ids"], dtype=torch.long) for block in blocks]
    spans = [
        (row, start, end)
        for row, block in enumerate(blocks)
        for start, end in combinations(block["character_boundaries"], 2)
    ]
    return {
        "input_ids": pad_sequence(sequences, batch_first=True, padding_value=pad_id),
        "block_starts": [block["start_token"] for block in blocks],
        "candidate_spans": torch.tensor(spans, dtype=torch.long).reshape(-1, 3),
    }
