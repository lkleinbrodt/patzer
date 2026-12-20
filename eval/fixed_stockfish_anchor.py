#!/usr/bin/env python3
"""Play Patzer checkpoints against Stockfish at fixed Elo levels for anchoring.

Usage:
  python eval/fixed_stockfish_anchor.py --stockfish /usr/games/stockfish
"""
import argparse
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eval.db import DB_PATH, insert_game, stockfish_name, player_name
from eval.engine import Patzer, StockfishPlayer
from eval.evaluate import play_game, _score_from_result, _load_opening_book

#   Version → [(Stockfish Elo, games), ...]
ANCHOR_PLAN = {
    "patzer_v1": [(1300, 50), (1500, 50)],
    "patzer_v2": [(1500, 50), (1700, 50)],
    "patzer_v3": [(1700, 50), (1800, 50)],
    "patzer_v4": [(1700, 50), (1800, 50)],
    "patzer_v5": [(1800, 50), (1900, 50)],
    "patzer_v6": [(1800, 50), (1900, 50), (2000, 50)],
    "patzer_v7": [(1900, 50), (2000, 50), (2100, 50)],
    "patzer_v8": [(1900, 50), (2000, 50), (2100, 50)],
}


def main():
    parser = argparse.ArgumentParser(description="Fixed-Elo Stockfish anchors")
    parser.add_argument("--stockfish", default="/usr/games/stockfish", help="Stockfish binary path")
    parser.add_argument("--device", default="cpu", help="torch device")
    parser.add_argument("--temperature", type=float, default=0.01, help="Patzer temperature")
    parser.add_argument("--top-k", type=int, default=None, help="Patzer top-k")
    parser.add_argument("--conditioning", default="match_color", help="Patzer conditioning")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="DB path")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    opening_book = _load_opening_book()
    total_games = sum(g for anchors in ANCHOR_PLAN.values() for _, g in anchors)
    played = 0
    t0 = time.time()

    print(f"Fixed Stockfish anchors — {total_games} total games")
    print(f"Stockfish: {args.stockfish}")
    print(f"DB: {args.db}")
    print("=" * 60)

    for version_label, anchors in ANCHOR_PLAN.items():
        ckpt_dir = REPO_ROOT / "checkpoints" / version_label
        ckpt = ckpt_dir / "weights_best.pt"
        if not ckpt.exists():
            print(f"  [skip] {ckpt} not found")
            continue

        print(f"\n── {version_label} ────────────────────────────────────────")
        patzer = Patzer(ckpt, device=args.device, temperature=args.temperature,
                        top_k=args.top_k, conditioning=args.conditioning)
        pname = player_name(ckpt, patzer.iter_num)

        for sf_elo, n_games in anchors:
            sf = StockfishPlayer(args.stockfish, elo_limit=sf_elo)
            sf_name = stockfish_name(sf_elo)
            w = l = d = 0

            print(f"  vs {sf_name}  ({n_games}g)")
            for g in range(1, n_games + 1):
                patzer_is_white = g % 2 == 0
                white = patzer if patzer_is_white else sf
                black = sf if patzer_is_white else patzer

                opening_moves = rng.choice(opening_book)
                t_game = time.time()
                result, termination = play_game(white, black, opening_moves=opening_moves)
                game_secs = time.time() - t_game

                score = _score_from_result(result, patzer_is_white)
                if score == 1.0:   w += 1
                elif score == 0.0: l += 1
                else:              d += 1

                insert_game(
                    white=pname if patzer_is_white else sf_name,
                    black=sf_name if patzer_is_white else pname,
                    result=result, termination=termination,
                    opening=" ".join(opening_moves),
                    temperature=args.temperature,
                    top_k=args.top_k,
                    conditioning=args.conditioning,
                    db_path=args.db,
                )

                played += 1
                eta = (time.time() - t0) / played * (total_games - played)
                print(f"    {g:>3}/{n_games}  {result:>7}  ({termination:20s})  {game_secs:5.1f}s  "
                      f"[{w}-{l}-{d}]  eta {eta/60:.0f}m", flush=True)

            sf.close()

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Done! {played} games in {elapsed/60:.1f}m ({elapsed/played:.1f}s/game)")


if __name__ == "__main__":
    main()