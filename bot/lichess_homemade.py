"""
Homemade engine for lichess-bot: loads Patzer from checkpoints.

Import only from a running lichess-bot process (so `lib.engine_wrapper` exists),
after the Patzer repo root is on sys.path and PATZER_ROOT is set (see bot/templates/homemade_shim.py).
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
import sys
from pathlib import Path

import chess
from chess.engine import PlayResult

from lib.engine_wrapper import MinimalEngine

logger = logging.getLogger(__name__)

# ── module-level singleton ──────────────────────────────────────────────
_patzer_singleton: dict = {}
_patzer_lock = threading.Lock()


def _mem_mb() -> float:
    """Current process RSS in MB."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


def _swap_mb() -> float:
    """Current process swap usage in MB."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmSwap:"):
                val = line.split()[1]
                return int(val) / 1024 if val != "0" else 0.0
    return 0.0


# ── path helpers ────────────────────────────────────────────────────────

def _patzer_repo_root() -> Path:
    root = os.environ.get("PATZER_ROOT")
    if root:
        return Path(root).resolve()
    return Path(__file__).resolve().parents[1]


def _resolve_checkpoint(raw: str | None) -> Path:
    if not raw:
        raise ValueError(
            "Set engine.homemade_options.patzer_checkpoint in your lichess-bot config "
            "(path to weights_best.pt or ckpt.pt, relative to PATZER_ROOT or absolute)."
        )
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = _patzer_repo_root() / p
    return p.resolve()


def _pick_device(preference: str | None) -> str:
    pref = (preference or "auto").strip().lower()
    if pref not in ("", "auto"):
        return pref
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _opt_str(options: dict, key: str) -> str | None:
    v = options.get(key)
    if v is None:
        return None
    return str(v)


def _opt_float(options: dict, key: str) -> float | None:
    v = options.get(key)
    if v is None:
        return None
    return float(v)


# ── singleton access ────────────────────────────────────────────────────

def _get_patzer(checkpoint_path: Path, device: str, temperature: float, conditioning: str):
    """Return a shared Patzer instance – load once, reuse forever."""
    global _patzer_singleton
    key = str(checkpoint_path.resolve())

    with _patzer_lock:
        existing = _patzer_singleton.get(key)
        if existing is not None:
            logger.info("Reusing cached Patzer model (key=%s)", key)
            return existing

        logger.info(
            "PatzerEngine loading checkpoint=%s device=%s (RSS: %.0f MB, swap: %.0f MB)",
            checkpoint_path, device, _mem_mb(), _swap_mb(),
        )

        from eval.engine import Patzer

        t0 = time.time()
        p = Patzer(
            checkpoint_path=checkpoint_path,
            device=device,
            temperature=temperature,
            top_k=None,
            conditioning=conditioning,
        )
        elapsed = time.time() - t0
        logger.info(
            "PatzerEngine loaded in %.2fs (RSS: %.0f MB, swap: %.0f MB)",
            elapsed, _mem_mb(), _swap_mb(),
        )
        _patzer_singleton[key] = p
        return p


class PatzerEngine(MinimalEngine):
    """Patzer GPT — checkpoint and device from engine.homemade_options.

    The underlying model is loaded once and shared across all games as a
    module-level singleton, eliminating per-game reload overhead (~2.2s
    per game, plus cumulative memory growth from unreleased tensor buffers).
    """

    def __init__(self, commands, options, stderr, draw_or_resign, game, debug, **kwargs):
        super().__init__(commands, options, stderr, draw_or_resign, game, debug, **kwargs)
        repo = _patzer_repo_root()
        rp = str(repo)
        if rp not in sys.path:
            sys.path.insert(0, rp)

        ckpt_path = _resolve_checkpoint(_opt_str(options, "patzer_checkpoint"))
        device = _pick_device(_opt_str(options, "device"))
        temperature = float(_opt_str(options, "temperature") or "0")
        conditioning = _opt_str(options, "conditioning") or "match_color"
        self.min_think_ms = int(_opt_float(options, "min_think_ms") or 50)
        self.think_jitter_ms = int(_opt_float(options, "think_jitter_ms") or 50)

        self.patzer = _get_patzer(ckpt_path, device, temperature, conditioning)
        self._games_served = _patzer_singleton.get("_games_served", 0) + 1
        _patzer_singleton["_games_served"] = self._games_served
        logger.info(
            "Engine ready for game #%d (RSS: %.0f MB, swap: %.0f MB)",
            self._games_served, _mem_mb(), _swap_mb(),
        )

    def search(self, board: chess.Board, *args) -> PlayResult:
        if self.min_think_ms > 0:
            jitter = random.randint(0, max(0, self.think_jitter_ms))
            time.sleep((self.min_think_ms + jitter) / 1000.0)
        move_history = [m.uci() for m in board.move_stack]
        t0 = time.time()
        uci = self.patzer.get_move(board, move_history)
        elapsed = time.time() - t0
        logger.debug("search: %.3fs for %s from %s", elapsed, uci, board.fen())
        return PlayResult(chess.Move.from_uci(uci), None)