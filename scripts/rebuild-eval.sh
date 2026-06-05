#!/bin/bash
# Rebuild eval/results.db: all 8 Patzer versions round-robin, then Stockfish ladder
set -e

cd /home/landon/Projects/patzer
PY=/home/landon/Projects/patzer/.venv/bin/python
SF=/usr/games/stockfish
DB=/home/landon/Projects/patzer/eval/results.db

echo "[$(date)] Starting eval rebuild"
echo "DB: $DB"
echo ""

# ── Round robin: every version plays every other ──
$PY eval/evaluate.py head2head \
    checkpoints/patzer_v1/weights_best.pt \
    checkpoints/patzer_v2/weights_best.pt \
    checkpoints/patzer_v3/weights_best.pt \
    checkpoints/patzer_v4/weights_best.pt \
    checkpoints/patzer_v5/weights_best.pt \
    checkpoints/patzer_v6/weights_best.pt \
    checkpoints/patzer_v7/weights_best.pt \
    checkpoints/patzer_v8/weights_best.pt \
    --round-robin --games 50 --device cpu

echo ""
echo "[$(date)] Round-robin done. Now running Stockfish ladder..."

# ── Stockfish ladder: each version vs Stockfish ──
$PY eval/evaluate.py stockfish \
    patzer_v1@best patzer_v2@best patzer_v3@best patzer_v4@best \
    patzer_v5@best patzer_v6@best patzer_v7@best patzer_v8@best \
    --games 50 --device cpu --stockfish "$SF"

echo ""
echo "[$(date)] Done! Final leaderboard:"
$PY eval/evaluate.py leaderboard --db "$DB"

echo ""
echo "[$(date)] All done."