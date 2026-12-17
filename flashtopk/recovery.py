# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Exact recovery of the rows the selection could not finish, enqueued on every call and decided on the device.

A row is bad when its candidates overflowed the buffer or it selected fewer than min(topk, window) keys. The
selection counts bad rows and records the first RECOVERY_ROWS of them; triage (kernels/triage.py) then picks:

  * per-row recovery, at most RECOVERY_ROWS bad rows: their q rows are gathered into slots, scored densely over their
    windows, and each slot's exact top-k replaces its row. Windows of at least SPLIT_MIN_KEYS keys are cut into
    slices whose top-ks are selected first, so a long row keeps the whole GPU busy;
  * whole-call recovery, more bad rows: every row is rescored densely, `chunk` rows at a time, and reselected;
  * nothing: every stage sees empty windows and unmapped slots, and returns at once.

A recovered row is the exact top-k of the dense scan's scores, which are the scan's own bits, in canonical order:
the output does not depend on which path produced it.
"""

from __future__ import annotations

import math

import torch

from .kernels import launch
from .kernels.common import HEAD_DIM, NEXT_N, NUM_HEADS, QSA_BLOCK_Q, QSA_HEADS
from .kernels.selection import RECOVERY_ROWS

SPLIT_MIN_KEYS = 32768
SPLIT_KEYS = 16384
MAX_SPLITS = 64


def recovery_splits(seq_len_kv: int, num_heads: int = NUM_HEADS) -> int:
    """Slices a per-row recovery slot is cut into: 8K-key slices for 4-head QSA (matching Select FAST_MAX), 16K for DSA."""
    if num_heads == QSA_HEADS:
        if seq_len_kv <= 8192:
            return 1
        return min(MAX_SPLITS, math.ceil(seq_len_kv / 8192))
    if seq_len_kv < SPLIT_MIN_KEYS:
        return 1
    return min(MAX_SPLITS, math.ceil(seq_len_kv / SPLIT_KEYS))


def dense_rows(arena_elements: int, seq_len_kv: int, num_q: int, tile_rows: int = NEXT_N) -> int:
    """Rows whole-call recovery scores at a time in an arena of `arena_elements` floats: whole query tiles."""
    rows = arena_elements // max(seq_len_kv, 1) // tile_rows * tile_rows
    return max(tile_rows, min(rows, math.ceil(num_q / tile_rows) * tile_rows))


def recovery_stage_rows(max_rows: int, max_kv: int, num_heads: int = NUM_HEADS) -> int:
    """Staging rows allocated for split-dense top-k (per-row recovery and QSA short-row direct dense)."""
    splits = recovery_splits(max_kv, num_heads) if max_kv > 0 else 1
    if splits <= 1:
        return 0
    rows = RECOVERY_ROWS * splits
    if num_heads == QSA_HEADS and max_rows > RECOVERY_ROWS and max_kv <= 32768:
        rows = max(rows, min(max_rows, 256) * splits)
    return rows


class Recovery:
    """One plan's recovery buffers, for up to `max_rows` rows and `max_kv` keys. `arena` is the call's float
    workspace (free once the selection has run), at least RECOVERY_ROWS * max_kv floats."""

    def __init__(self, max_rows: int, max_kv: int, topk: int, dtype: torch.dtype, arena: torch.Tensor,
                 num_heads: int = NUM_HEADS):
        dev = arena.device
        if arena.numel() < RECOVERY_ROWS * max_kv:
            raise ValueError("the recovery arena must hold RECOVERY_ROWS rows of dense scores")
        i32 = dict(dtype=torch.int32, device=dev)
        words_per_head = HEAD_DIM * torch.empty((), dtype=dtype).element_size() // 4
        self.topk = topk
        self.num_heads = num_heads
        self.arena = arena
        self.row_map = torch.empty(RECOVERY_ROWS, **i32)
        self.slot_ks = torch.empty(RECOVERY_ROWS, **i32)
        self.slot_ke = torch.empty(RECOVERY_ROWS, **i32)
        self.q_gather = torch.zeros(RECOVERY_ROWS * num_heads * words_per_head, **i32)
        self.w_gather = torch.zeros(RECOVERY_ROWS, num_heads, dtype=torch.float32, device=dev)
        self.whole_map = torch.empty(max_rows, **i32)
        self.whole_ks = torch.empty(max_rows, **i32)
        self.whole_ke = torch.empty(max_rows, **i32)
        self.scratch = torch.empty(max(max_rows, RECOVERY_ROWS), **i32)
        self.max_splits = recovery_splits(max_kv, num_heads)
        stage_rows = recovery_stage_rows(max_rows, max_kv, num_heads)
        self.stage_scores = torch.empty(stage_rows, topk, dtype=torch.float32, device=dev)
        self.stage_indices = torch.empty(stage_rows, topk, **i32)

    def run(self, q, kv, kv_scales, weights, ks, ke, health, bad_rows, scores, indices,
            score_divisor: float = 1.0) -> None:
        """Enqueue the recovery of this call's selection (scores / indices, its health and bad-row table)."""
        num_q, seq_len_kv = q.shape[0], kv.shape[0]
        sm90 = launch.arch(q) == 9
        use_sm90_q = sm90 and self.num_heads == NUM_HEADS
        tile_rows = QSA_BLOCK_Q if self.num_heads == QSA_HEADS else NEXT_N
        launch.triage(health, bad_rows, ks, ke, q, weights, self.row_map, self.slot_ks, self.slot_ke, self.q_gather,
                      self.w_gather, self.whole_map[:num_q], self.whole_ks[:num_q], self.whole_ke[:num_q])

        # per-row: the gathered slots
        dense = self.arena[: RECOVERY_ROWS * seq_len_kv].view(RECOVERY_ROWS, seq_len_kv)
        q_slots = self.q_gather.view(q.dtype).view(RECOVERY_ROWS, self.num_heads, HEAD_DIM)
        operand = launch.as_operand(q_slots).view(-1, HEAD_DIM, 1) if use_sm90_q else None
        slot_weights = None if weights is None else self.w_gather
        launch.scan_dense(q_slots, kv, kv_scales, slot_weights, self.slot_ks, self.slot_ke, dense,
                          self.scratch[:RECOVERY_ROWS], q_operand=operand, score_divisor=score_divisor)
        splits = min(self.max_splits, recovery_splits(seq_len_kv, self.num_heads))
        if splits > 1:
            stage = RECOVERY_ROWS * splits
            launch.select_dense(dense, self.slot_ks, self.slot_ke, self.row_map, self.stage_scores[:stage],
                                self.stage_indices[:stage], splits)
            launch.select_staged(self.stage_scores[:stage], self.stage_indices[:stage], self.row_map, scores, indices)
        else:
            launch.select_dense(dense, self.slot_ks, self.slot_ke, self.row_map, scores, indices)

        # whole call, `chunk` rows at a time (impossible to trigger when num_q <= RECOVERY_ROWS)
        if num_q <= RECOVERY_ROWS:
            return
        chunk = dense_rows(self.arena.numel(), seq_len_kv, num_q, tile_rows=tile_rows)
        full_operand = launch.q_operand_sm90(q) if use_sm90_q else None
        for off in range(0, num_q, chunk):
            rows = min(chunk, num_q - off)
            dense = self.arena[: rows * seq_len_kv].view(rows, seq_len_kv)
            part = slice(off, off + rows)
            operand = None
            if use_sm90_q:
                operand = full_operand[off * NUM_HEADS: (off + math.ceil(rows / NEXT_N) * NEXT_N) * NUM_HEADS]
            part_weights = None if weights is None else weights[part]
            launch.scan_dense(q[part], kv, kv_scales, part_weights, self.whole_ks[part], self.whole_ke[part], dense,
                              self.scratch[:rows], q_operand=operand, score_divisor=score_divisor)
            launch.select_dense(dense, self.whole_ks[part], self.whole_ke[part], self.whole_map[part], scores,
                                indices)
