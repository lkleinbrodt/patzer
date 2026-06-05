#!/usr/bin/env python3
"""Standalone sync-and-analyze runner for cron.

Loads .env, syncs all Lichess bots, runs Stockfish analysis sequentially,
prints a summary to stdout. Sends NTFY notification on failure.
"""

import os
import sys
import time
import json
import urllib.request
import urllib.error
import traceback
from pathlib import Path

# ── Path bootstrap (same as run.py) ──────────────────────────────────────────
_dash_dir = Path(__file__).resolve().parent
_repo_root = _dash_dir.parent
sys.path.insert(0, str(_dash_dir))
sys.path.insert(1, str(_repo_root))

from dotenv import load_dotenv
load_dotenv(_repo_root / ".env")

NTFY_TOPIC = (os.environ.get("NTFY_TOPIC") or "").strip()


def _ntfy_send(title: str, message: str, priority: str = "default") -> None:
    if not NTFY_TOPIC:
        return
    url = f"https://ntfy.sh/{NTFY_TOPIC}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        method="POST",
    )
    req.add_header("Title", title)
    req.add_header("Priority", priority)
    try:
        urllib.request.urlopen(req, timeout=10)
    except Exception:
        pass  # best effort


def main():
    t0 = time.time()

    try:
        _run()
    except Exception as e:
        elapsed = time.time() - t0
        tb = traceback.format_exc()
        print(f"\nFATAL: {e}\n{tb}", flush=True)
        _ntfy_send(
            "Patzer sync failed",
            f"sync_and_analyze crashed after {elapsed:.0f}s:\n{e}",
            priority="high",
        )
        sys.exit(1)


def _run():
    from backend.db import init_db, lichess_store_stats, get_all_sync_states
    from backend.lichess_sync import _run_sync
    from backend.analysis import run_analysis

    # Import and monkey-patch to prevent double analysis
    import backend.analysis as analysis_mod
    _original_trigger = analysis_mod.trigger_analysis
    analysis_mod.trigger_analysis = lambda: None

    t0 = time.time()
    print("=" * 60)
    print("Patzer: sync & analyze")
    print("=" * 60)

    init_db()

    # ── Step 1: Sync ──────────────────────────────────────────────────────
    print("\n── Sync ──────────────────────────────────────────────────────")
    print("Fetching new games from Lichess for all configured bots…")
    _run_sync()
    sync_elapsed = time.time() - t0
    print(f"Sync finished ({sync_elapsed:.1f}s)")

    # Restore original (not strictly needed but clean)
    analysis_mod.trigger_analysis = _original_trigger

    # ── Step 2: Analyze ───────────────────────────────────────────────────
    print("\n── Analysis ───────────────────────────────────────────────────")
    sf_path = os.environ.get("STOCKFISH_PATH", "/opt/homebrew/bin/stockfish")
    print(f"Stockfish: {sf_path}", flush=True)
    n_analyzed = run_analysis(batch_size=500)
    analysis_elapsed = time.time() - t0 - sync_elapsed
    print(f"Analysis finished: {n_analyzed} game(s) processed ({analysis_elapsed:.1f}s)")

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    stats = lichess_store_stats()
    sync_states = get_all_sync_states()

    print("\n── Summary ────────────────────────────────────────────────────")
    print(f"  DB:              {stats['db_path']}")
    print(f"  Games:           {stats['games']}")
    print(f"  Move rows:       {stats['moves']}")
    print(f"  With PGN:        {stats['nonempty_pgn']}")
    print(f"  Analysis queue:  {stats['analysis_queue']} (unanalyzed games with PGN)")
    print(f"  Total time:      {elapsed:.1f}s")
    print()

    for version, state in sorted(sync_states.items()):
        fetched = state.get("total_fetched", 0)
        last = state.get("last_sync_at", "never")
        print(f"  {version:20s}  total fetched: {fetched:>4d}  last sync: {last or 'never'}")

    print(f"\n{'Done.' :>60}")
    print("=" * 60)


if __name__ == "__main__":
    main()
