#!/usr/bin/env python3
"""Patzer bot daily report — per-bot deltas with session-vs-previous comparison.

Shows only bots that played since the last check, with:
- Current ELO per format with rating change since last report
- Games played this session with W/L/D breakdown
- Comparison to the same number of immediately preceding games
- Idle bots collapsed into a single line
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://lichess.org/api"

# Lichess bot usernames: patzer_v1 → patzer_v1, patzer_v2 → patzer_v2b, etc.
_LICHESS_USERNAME: dict[str, str] = {
    "patzer_v2": "patzer_v2b",
}


def lichess_username(version: str) -> str:
    return _LICHESS_USERNAME.get(version, version)


BOTS = [lichess_username(f"patzer_v{i}") for i in range(1, 9)]


# ── API helpers ────────────────────────────────────────────────────────

def fetch(url: str) -> dict | list:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=15) as r:
        data = r.read()
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return {"error": "non-json response", "raw": data[:500]}


def fetch_ndjson(url: str) -> list[dict]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        raw = r.read().decode()
    results = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if line:
            results.append(json.loads(line))
    return results


# ── Lichess data ───────────────────────────────────────────────────────

def user_stats(username: str) -> dict:
    """Fetch comprehensive stats for a Lichess user."""
    data = fetch(f"{BASE}/user/{username}")
    if "error" in data:
        return {"error": data["error"], "username": username}

    perfs = data.get("perfs", {})
    counts = data.get("count", {})
    playing_url = data.get("playing")

    formats = {}
    for f in ["bullet", "blitz", "rapid", "classical", "correspondence"]:
        p = perfs.get(f, {})
        formats[f] = {
            "rating": p.get("rating", "—"),
            "games": p.get("games", 0),
            "rd": p.get("rd", "—"),
            "prov": p.get("prov", False),
            "prog": p.get("prog", 0),
        }

    game_id = None
    if playing_url:
        game_id = playing_url.split("/")[-1]
        for suffix in ["/black", "/white"]:
            if suffix in game_id:
                game_id = game_id.split(suffix)[0]
        game_id = game_id.split("?")[0]

    return {
        "username": username,
        "url": data["url"],
        "perfs": formats,
        "count": {
            "all": counts.get("all", 0),
            "rated": counts.get("rated", 0),
            "win": counts.get("win", 0),
            "loss": counts.get("loss", 0),
            "draw": counts.get("draw", 0),
        },
        "play_time_min": data.get("playTime", {}).get("total", 0) // 60,
        "currently_playing": bool(playing_url),
        "game_id": game_id,
    }


def recent_games(username: str, n: int = 100) -> list[dict]:
    """Fetch last N rated games, newest-first (as returned by Lichess API)."""
    url = f"{BASE}/games/user/{username}?max={n}&rated=true"
    games = fetch_ndjson(url)
    results = []
    for g in games:
        is_white = g["players"]["white"]["user"]["name"] == username
        my_rating = g["players"]["white"]["rating"] if is_white else g["players"]["black"]["rating"]
        opp = g["players"]["black"]["user"]["name"] if is_white else g["players"]["white"]["user"]["name"]
        opp_rating = g["players"]["black"]["rating"] if is_white else g["players"]["white"]["rating"]
        winner = g.get("winner")
        if winner is None:
            result = "½"
        elif (winner == "white" and is_white) or (winner == "black" and not is_white):
            result = "W"
        else:
            result = "L"
        speed = g.get("speed", "?")
        created_ts = g["createdAt"] // 1000
        ts = datetime.fromtimestamp(created_ts, tz=timezone.utc)
        results.append({
            "id": g["id"],
            "result": result,
            "speed": speed,
            "opponent": opp,
            "opp_rating": opp_rating,
            "my_rating": my_rating,
            "created_at": created_ts,
            "date": ts.strftime("%Y-%m-%d %H:%M"),
        })
    return results  # newest first


# ── Snapshot system ────────────────────────────────────────────────────

def compute_snapshot(stats: dict[str, dict]) -> dict:
    bots = {}
    for name, s in stats.items():
        if "error" in s:
            continue
        c = s["count"]
        bots[name] = {
            "total_games": c["all"],
            "total_win": c["win"],
            "total_loss": c["loss"],
            "total_draw": c["draw"],
            "play_time_min": s["play_time_min"],
            "perfs": {
                f: {"rating": p["rating"], "games": p["games"], "rd": p["rd"]}
                for f, p in s["perfs"].items()
            },
        }
    return {"_timestamp": int(time.time()), "bots": bots}


def load_snapshot(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"_timestamp": 0, "bots": {}}


# ── Report formatting ──────────────────────────────────────────────────

def fmt_rating(r: dict) -> str:
    if r.get("prov"):
        return "   ?"
    return f"{r['rating']:>4d}"


def rating_change(old: dict, new: dict) -> str:
    """Format a rating change string for one speed format."""
    if old is None or new is None:
        return ""
    old_r = old.get("rating")
    new_r = new.get("rating")
    if old_r == "—" or new_r == "—":
        return ""
    diff = new_r - old_r
    if diff > 0:
        return f"+{diff}"
    elif diff < 0:
        return str(diff)
    return "—"


def wld_summary(games: list[dict]) -> tuple[int, int, int]:
    """Return (wins, losses, draws) for a list of games."""
    w = sum(1 for g in games if g["result"] == "W")
    l = sum(1 for g in games if g["result"] == "L")
    d = sum(1 for g in games if g["result"] == "½")
    return w, l, d


def score_pct(w: int, l: int, d: int) -> float:
    total = w + l + d
    if total == 0:
        return 0.0
    return (w + 0.5 * d) / total * 100


def generate_report(
    current_stats: dict[str, dict],
    prev_snapshot: dict,
) -> str:
    """Generate the simplified daily report."""
    prev_bots = prev_snapshot.get("bots", {})
    now = datetime.now(timezone.utc)

    # Classify bots
    active: list[tuple[str, dict, int, dict]] = []
    idle_names: list[str] = []

    for name in BOTS:
        s = current_stats.get(name)
        if not s or "error" in s:
            continue
        prev = prev_bots.get(name)
        prev_total = prev["total_games"] if prev else 0
        cur_total = s["count"]["all"]
        delta = cur_total - prev_total

        if delta > 0 or prev is None:
            active.append((name, s, delta, prev))
        else:
            idle_names.append(name)

    if not active:
        return f"No bot activity since last report."

    lines = []
    date_str = now.strftime("%a %b %d")
    total_new = sum(d for _, _, d, _ in active)
    lines.append(f"Patzer Daily · {date_str}")
    lines.append(f"─── {len(active)} of {len(BOTS)} bots active · {total_new} new games ───")
    lines.append("")

    for name, s, delta, prev in active:
        c = s["count"]
        p = s["perfs"]
        playing = f" ♪" if s["currently_playing"] else ""

        # Delta W/L/D for this session
        if prev:
            dw = c["win"] - prev["total_win"]
            dl = c["loss"] - prev["total_loss"]
            dd = c["draw"] - prev["total_draw"]
        else:
            dw, dl, dd = c["win"], c["loss"], c["draw"]

        score_this = score_pct(dw, dl, dd)
        delta_str = f"+{delta} games · {dw}W {dl}L {dd}D ({score_this:.0f}%)"

        # Rating changes — fold into header
        prev_perfs = prev.get("perfs", {}) if prev else {}
        bullet_ch = rating_change(prev_perfs.get("bullet"), p["bullet"])
        blitz_ch = rating_change(prev_perfs.get("blitz"), p["blitz"])
        bullet_str = f"{fmt_rating(p['bullet'])}"
        blitz_str = f"{fmt_rating(p['blitz'])}"

        header = f"── {name} ──  bullet {bullet_str}  blitz {blitz_str}{playing}"

        # ── Previous-period comparison ────────────────────────────
        # Fetch enough games to cover this session + the preceding window
        fetch_n = min(2 * delta + 10, 200)
        games = recent_games(name, fetch_n)
        prev_block: list[dict] = []
        trend_arrow = ""
        prev_summary = ""
        avg_opp = ""
        avg_opp_prev = ""
        pace_str = ""

        if games and delta > 1:
            # Most recent `delta` games = this session
            this_block = games[:delta]
            # Next `delta` games = prior period
            prev_block = games[delta:min(2 * delta, len(games))]

            if prev_block:
                pw, pl, pd = wld_summary(prev_block)
                score_prev = score_pct(pw, pl, pd)
                diff = score_this - score_prev
                if diff >= 5:
                    trend_arrow = " ↑"
                elif diff <= -5:
                    trend_arrow = " ↓"
                else:
                    trend_arrow = " →"
                prev_summary = f"  Prev {len(prev_block)}: {pw}W {pl}L {pd}D ({score_prev:.0f}%)"

            # Avg opponent rating this session
            opp_ratings = [g["opp_rating"] for g in this_block if isinstance(g["opp_rating"], int)]
            if opp_ratings:
                avg_this = sum(opp_ratings) / len(opp_ratings)
                avg_opp = f"  Avg opp: {avg_this:.0f}"

            # Avg opponent rating previous period
            if prev_block:
                opp_ratings_prev = [g["opp_rating"] for g in prev_block if isinstance(g["opp_rating"], int)]
                if opp_ratings_prev:
                    avg_that = sum(opp_ratings_prev) / len(opp_ratings_prev)
                    avg_opp_prev = f" (prev: {avg_that:.0f})"

            # Session pace from game timestamps (includes matchmaking gaps)
            timestamps = [g["created_at"] for g in this_block if g.get("created_at")]
            if len(timestamps) >= 2:
                active_hours = (max(timestamps) - min(timestamps)) / 3600
                if active_hours > 0:
                    pace_str = f"Session: {delta / active_hours:.1f}g/h"

        # ── Game length (from Lichess play_time) ────────────────────
        game_len_str = ""
        if prev and delta > 0:
            prev_play = prev.get("play_time_min", 0)
            cur_play = s.get("play_time_min", 0)
            play_delta = cur_play - prev_play
            if play_delta > 0:
                avg_len = play_delta / delta
                game_len_str = f"Avg game: {avg_len:.1f}m"

        # ── Build lines ───────────────────────────────────────────
        lines.append(header)

        # Session line
        lines.append(f"  {delta_str}{trend_arrow}{'' if playing else ''}")

        # Rating changes
        rating_parts = []
        for fmt_key, fmt_label in [("bullet", "bullet"), ("blitz", "blitz")]:
            ch = rating_change(prev_perfs.get(fmt_key), p[fmt_key])
            if ch:
                rating_parts.append(f"{fmt_label}: {p[fmt_key]['rating']} ({ch})")
        if rating_parts:
            lines.append(f"  {'  '.join(rating_parts)}")
        elif delta > 0:
            # Provisional — show raw ratings with game count
            rat_parts = []
            for fmt_key in ["bullet", "blitz"]:
                r = p[fmt_key]
                if r["games"] > 0:
                    rat_parts.append(f"{fmt_key}: {r['rating']} ({r['games']}g)")
            if rat_parts:
                lines.append(f"  {'  '.join(rat_parts)}")
            if any(p[f]["prov"] for f in ["bullet", "blitz"] if p[f]["games"] > 0):
                lines.append(f"  ⚠ rating provisional")

        # Previous-period comparison
        if prev_summary:
            lines.append(prev_summary)

        # Avg opponent rating
        if avg_opp:
            lines.append(f"{avg_opp}{avg_opp_prev}")

        # Game length & session pace
        timing_parts = [p for p in [game_len_str, pace_str] if p]
        if timing_parts:
            lines.append(f"  {'  ·  '.join(timing_parts)}")

        # Noteworthy
        notes = []
        # New peaks
        for fmt_key in ["bullet", "blitz"]:
            r = p[fmt_key]
            if isinstance(r["rating"], int) and prev_perfs.get(fmt_key, {}).get("rating"):
                prev_r = prev_perfs[fmt_key]["rating"]
                if isinstance(prev_r, int) and r["rating"] > prev_r:
                    notes.append(f"✦ new peak ({fmt_key}: {r['rating']})")
        # Best streak
        if prev_block and this_block:
            # Longest win streak across all fetched games (for display)
            all_games = this_block + prev_block  # newest first
            best = cur = 0
            for g in all_games:
                if g["result"] == "W":
                    cur += 1
                    best = max(best, cur)
                else:
                    cur = 0
            if best >= 4:
                notes.append(f"Best streak: {best}W")

        if notes:
            lines.append(f"  {' · '.join(notes)}")

        lines.append("")

    # Idle bots
    if idle_names:
        lines.append(f"Idle: {' · '.join(idle_names)}")
        lines.append("")

    # Play time
    total_play = sum(
        s.get("play_time_min", 0) for s in current_stats.values()
        if isinstance(s, dict) and "error" not in s
    )
    hr = total_play // 60
    min_ = total_play % 60
    lines.append(f"Total play time: {hr}h {min_}m")

    return "\n".join(lines)


# ── CLI ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Patzer bot daily report — session-vs-previous comparison"
    )
    ap.add_argument("bots", nargs="*", metavar="BOT", help="Bot names (default: all v1–v8)")
    ap.add_argument("--json", action="store_true", help="Output raw JSON snapshot (for cron)")
    ap.add_argument("--since", type=Path, help="Compare against previous snapshot file")
    args = ap.parse_args()

    bots = [f"patzer_{b}" if not b.startswith("patzer_") else b for b in (args.bots or [])]
    if not bots:
        bots = BOTS

    # Fetch all bot stats
    current_stats: dict[str, dict] = {}
    for name in bots:
        current_stats[name] = user_stats(name)

    # ── --json mode ────────────────────────────────────────────────
    if args.json:
        print(json.dumps(compute_snapshot(current_stats), indent=2))
        return

    # ── --since mode (cron) ────────────────────────────────────────
    if args.since:
        prev = load_snapshot(args.since)
        prev_total = sum(
            b.get("total_games", 0) for b in prev.get("bots", {}).values()
        )
        cur_total = sum(
            s["count"]["all"] for s in current_stats.values()
            if isinstance(s, dict) and "error" not in s
        )
        new_games = cur_total - prev_total

        # Save snapshot (always advances baseline)
        args.since.write_text(json.dumps(compute_snapshot(current_stats), indent=2))

        if new_games == 0:
            last_date = datetime.fromtimestamp(
                prev.get("_timestamp", 0), tz=timezone.utc
            )
            print(f"No new games since {last_date.strftime('%b %d at %H:%M')} UTC.")
            return

        print(
            generate_report(
                current_stats,
                prev,
            )
        )
        return

    # ── One-off mode ───────────────────────────────────────────────
    print(generate_report(current_stats, {"bots": {}, "_timestamp": 0}))


if __name__ == "__main__":
    main()