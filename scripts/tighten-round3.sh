#!/bin/bash
set -e
cd /home/landon/Projects/patzer
PY=/home/landon/Projects/patzer/.venv/bin/python
SF=/usr/games/stockfish

echo "[$(date)] Round 3: Tightening mid cluster + anchor gaps"

# ── 1. v3 vs v4 head-to-head (most uncertain pair, only 15 Elo apart) ──
echo ""
echo "Match 1: v3 vs v4 (200 games)"
$PY eval/evaluate.py head2head \
    checkpoints/patzer_v3/weights_best.pt \
    checkpoints/patzer_v4/weights_best.pt \
    --games 200 --device cpu

# ── 2. v4 vs v5 (solidify mid cluster) ──
echo ""
echo "Match 2: v4 vs v5 (100 games)"
$PY eval/evaluate.py head2head \
    checkpoints/patzer_v4/weights_best.pt \
    checkpoints/patzer_v5/weights_best.pt \
    --games 100 --device cpu

# ── 3. v2 vs v3 (bridge lower→mid) ──
echo ""
echo "Match 3: v2 vs v3 (100 games)"
$PY eval/evaluate.py head2head \
    checkpoints/patzer_v2/weights_best.pt \
    checkpoints/patzer_v3/weights_best.pt \
    --games 100 --device cpu

# ── 4. New Stockfish anchors at 1400 and 1600 ──
echo ""
echo "Stockfish anchors: SF:1400 + SF:1600 (50g each)"
$PY -c "
import sys, random, time
from pathlib import Path
sys.path.insert(0, '.')
from eval.db import DB_PATH, insert_game, stockfish_name, player_name
from eval.engine import Patzer, StockfishPlayer
from eval.evaluate import play_game, _score_from_result, _load_opening_book

REPO_ROOT = Path('.').resolve()
BOOK = _load_opening_book()
rng = random.Random(99)
anchors = [('patzer_v1', 1400, 50), ('patzer_v2', 1400, 50),
           ('patzer_v3', 1600, 50), ('patzer_v4', 1600, 50),
           ('patzer_v5', 1600, 50)]

total = sum(n for _,_,n in anchors)
played = 0; t0 = time.time()

for ver, sf_elo, n in anchors:
    ckpt = REPO_ROOT / 'checkpoints' / ver / 'weights_best.pt'
    patzer = Patzer(ckpt, device='cpu', temperature=0.01, conditioning='match_color')
    pname = player_name(ckpt, patzer.iter_num)
    sf = StockfishPlayer('/usr/games/stockfish', elo_limit=sf_elo)
    sf_name = stockfish_name(sf_elo)
    w = l = d = 0
    print(f'  {pname} vs {sf_name} ({n}g)')
    for g in range(1, n+1):
        pw = g % 2 == 0
        opening_moves = rng.choice(BOOK)
        t_game = time.time()
        result, term = play_game(patzer if pw else sf, sf if pw else patzer, opening_moves=opening_moves)
        score = _score_from_result(result, pw)
        if score == 1.0: w += 1
        elif score == 0.0: l += 1
        else: d += 1
        insert_game(white=pname if pw else sf_name, black=sf_name if pw else pname,
                    result=result, termination=term, opening=' '.join(opening_moves),
                    db_path=DB_PATH)
        played += 1
        eta = (time.time()-t0)/played*(total-played)
        print(f'    {g:>3}/{n} {result:>7} ({term:20s}) {time.time()-t_game:5.1f}s [{w}-{l}-{d}] eta {eta/60:.0f}m', flush=True)
    sf.close()

print(f'Done! {played}g in {(time.time()-t0)/60:.1f}m')
"

echo ""
echo "[$(date)] Final leaderboard:"
$PY eval/evaluate.py leaderboard