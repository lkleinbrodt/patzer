#!/bin/bash
set -e
cd /home/landon/Projects/patzer
PY=/home/landon/Projects/patzer/.venv/bin/python
SF=/usr/games/stockfish

echo "[$(date)] Phase 1: Tighten top cluster (v6/v7/v8)"
$PY eval/evaluate.py head2head \
    checkpoints/patzer_v6/weights_best.pt \
    checkpoints/patzer_v7/weights_best.pt \
    checkpoints/patzer_v8/weights_best.pt \
    --round-robin --games 150 --device cpu

echo ""
echo "[$(date)] Phase 1 done. Starting Phase 2: Fixed Stockfish anchors"
echo ""

$PY eval/fixed_stockfish_anchor.py --stockfish "$SF" --device cpu

echo ""
echo "[$(date)] Both phases complete!"
echo "Final leaderboard:"
$PY eval/evaluate.py leaderboard