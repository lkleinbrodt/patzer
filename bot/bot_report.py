#!/usr/bin/env python3
"""Patzer bot daily report — per-bot deltas, trends, and highlights.

Shows only bots that played since the last check, with:
- Games played, W/L/D, and ELO change since last snapshot
- Trend split over last 50 games (recent 25 vs prior 25)
- Compact result sequences per speed
- Idle bots collapsed into one line
"""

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
# Most follow the version ID, overrides handle signup mismatches.
_LICHESS_USERNAME: dict[str, str] = {
    "patzer_v2": "patzer_v2b",
}


def lichess_username(version: str) -> str:
    """Resolve a patzer version id to its Lichess account username."""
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


def recent_games(username: str, n: int = 50) -> list[dict]:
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
        ts = datetime.fromtimestamp(g["createdAt"] // 1000, tz=timezone.utc)
        results.append({
            "id": g["id"],
            "result": result,
            "speed": speed,
            "opponent": opp,
            "opp_rating": opp_rating,
            "my_rating": my_rating,
            "date": ts.strftime("%Y-%m-%d %H:%M"),
        })
    return results  # newest first


# ── Snapshot system ────────────────────────────────────────────────────


def compute_snapshot(stats: dict[str, dict]) -> dict:
    """Build a snapshot dict from fetched bot stats."""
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


# ── Trend / streak analysis ────────────────────────────────────────────


def split_trend(games: list[dict]) -> dict:
    """Split recent games into earlier half vs recent half for trend comparison.

    Games arrive newest-first; we reverse to chronological order then split.
    Returns an info dict or None if fewer than 4 games.
    """
    if len(games) < 4:
        return None
    chrono = list(reversed(games))  # oldest → newest
    mid = len(chrono) // 2
    early = chrono[:mid]
    late = chrono[mid:]

    def score(gs):
        w = sum(1 for g in gs if g["result"] == "W")
        d = sum(1 for g in gs if g["result"] == "½")
        return f"{w + d/2:.0f}/{len(gs)}"

    early_score = sum(1 for g in early if g["result"] == "W") + 0.5 * sum(1 for g in early if g["result"] == "½")
    late_score = sum(1 for g in late if g["result"] == "W") + 0.5 * sum(1 for g in late if g["result"] == "½")
    early_pct = early_score / len(early) * 100
    late_pct = late_score / len(late) * 100

    diff = late_pct - early_pct
    if diff >= 8:
        arrow = "↗"  # climbing
    elif diff >= 3:
        arrow = "↗"  # slight up
    elif diff <= -8:
        arrow = "↘"  # slipping
    elif diff <= -3:
        arrow = "↘"  # slight down
    else:
        arrow = "→"  # flat

    return {
        "early_score": f"{early_score:.1f}/{len(early)}",
        "late_score": f"{late_score:.1f}/{len(late)}",
        "early_pct": f"{early_pct:.0f}%",
        "late_pct": f"{late_pct:.0f}%",
        "arrow": arrow,
    }


def longest_streak(games: list[dict], result: str = "W") -> int:
    """Count longest consecutive streak of a given result in newest-first order."""
    best = cur = 0
    for g in games:
        if g["result"] == result:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def format_rating_change(old: dict, new: dict) -> str:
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


# ── Report formatting ──────────────────────────────────────────────────


def fmt_rating(r: dict) -> str:
    if r.get("prov"):
        return "   ?"
    return f"{r['rating']:>4d}"


def compact_sequence(games: list[dict], speed: str, max_len: int = 60) -> str:
    """Build a compact W/L/½ string for a speed, truncated."""
    gs = [g for g in games if g["speed"] == speed]
    if not gs:
        return ""
    seq = "".join(g["result"] for g in gs)
    if len(seq) > max_len:
        seq = seq[:max_len] + "…"
    return seq


def generate_report(
    current_stats: dict[str, dict],
    prev_snapshot: dict,
    prev_timestamp: int,
    show_recent: bool = True,
) -> str:
    """Generate the daily report, only including bots with new games."""
    prev_bots = prev_snapshot.get("bots", {})
    prev_time = datetime.fromtimestamp(prev_timestamp, tz=timezone.utc)
    now = datetime.now(timezone.utc)

    # Classify bots
    active = []  # (name, stats, delta_info)
    idle_names = []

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
        since = prev_time.strftime("%b %d")
        return f"No bot activity since {since}."

    lines = []
    date_str = now.strftime("%a %b %d")
    total_new = sum(d for _, _, d, _ in active)
    lines.append(f"Patzer Daily · {date_str}")
    lines.append(f"─── {len(active)} of {len(BOTS)} bots active · {total_new} new games ───")
    lines.append("")

    for name, s, delta, prev in active:
        c = s["count"]
        p = s["perfs"]
        playing = f"♪ game/{s['game_id'][:8]}" if s["currently_playing"] else ""

        # Delta W/L/D
        if prev:
            dw = c["win"] - prev["total_win"]
            dl = c["loss"] - prev["total_loss"]
            dd = c["draw"] - prev["total_draw"]
            # Sanity: if counts are off, recompute from delta
            if dw + dl + dd != delta and delta > 0:
                # Lichess counts might not sum perfectly; fallback
                pass
        else:
            dw, dl, dd = c["win"], c["loss"], c["draw"]

        score_net = dw + dd / 2
        score_pct = score_net / delta * 100 if delta > 0 else 0

        # Per-format rating changes
        prev_perfs = prev.get("perfs", {}) if prev else {}
        bullet_change = format_rating_change(prev_perfs.get("bullet"), p["bullet"])
        blitz_change = format_rating_change(prev_perfs.get("blitz"), p["blitz"])

        # Header line
        bullet_str = f"{fmt_rating(p['bullet'])}"
        blitz_str = f"{fmt_rating(p['blitz'])}"
        header = f"── {name} ──  bullet {bullet_str}  blitz {blitz_str}"
        if s.get("currently_playing"):
            header += f"  {playing}"
        lines.append(header)

        # Delta line
        delta_stats = f"+{delta} games · {dw}W {dl}L {dd}D ({score_net:.0f}/{delta} · {score_pct:.0f}%)"
        lines.append(f"  {delta_stats}")

        # Rating changes
        changes = []
        for fmt_key, fmt_label in [("bullet", "bullet"), ("blitz", "blitz")]:
            ch = format_rating_change(prev_perfs.get(fmt_key), p[fmt_key])
            if ch:
                changes.append(f"{fmt_label}: {p[fmt_key]['rating']} ({ch})")
        if changes:
            lines.append(f"  {'  '.join(changes)}")
        elif delta > 0:
            # Provisional bot — show raw ratings
            rat_parts = []
            for fmt_key in ["bullet", "blitz"]:
                r = p[fmt_key]
                if r["games"] > 0:
                    rat_parts.append(f"{fmt_key}: {r['rating']} ({r['games']}g)")
            if rat_parts:
                lines.append(f"  {'  '.join(rat_parts)}")
            if any(p[f]["prov"] for f in ["bullet", "blitz"] if p[f]["games"] > 0):
                lines.append(f"  ⚠ rating provisional")

        # Recent games and trends
        if show_recent:
            games = recent_games(name, 50)
            if games:
                w = sum(1 for g in games if g["result"] == "W")
                l = sum(1 for g in games if g["result"] == "L")
                d = sum(1 for g in games if g["result"] == "½")
                score = w + 0.5 * d

                # Trend split
                trend = split_trend(games)
                trend_str = ""
                if trend:
                    trend_str = f"  recent 25: {trend['late_score']} {trend['arrow']} vs {trend['early_score']}"

                lines.append(f"  Last {len(games)}: {w}W {l}L {d}D ({score:.0f}/{len(games)} · {score/len(games)*100:.0f}%){trend_str}")

                # Compact sequences per speed (compact, one per line)
                for sp in ["bullet", "blitz"]:
                    seq = compact_sequence(games, sp)
                    if seq:
                        # rating range: first (newest) → last (oldest)
                        sp_games = [g for g in games if g["speed"] == sp]
                        if sp_games:
                            newest_rating = sp_games[0]["my_rating"]
                            oldest_rating = sp_games[-1]["my_rating"]
                            lines.append(f"  {sp:<7} {seq}  ({oldest_rating}→{newest_rating})")

                # Streak
                ws = longest_streak(games, "W")
                if ws >= 4:
                    lines.append(f"  Best streak: {ws}W")

                # Noteworthy
                for fmt_key in ["bullet", "blitz"]:
                    r = p[fmt_key]
                    if isinstance(r["rating"], int) and prev_perfs.get(fmt_key, {}).get("rating"):
                        prev_r = prev_perfs[fmt_key]["rating"]
                        if isinstance(prev_r, int):
                            # New peak
                            if r["rating"] > prev_r:
                                lines.append(f"  ✦ new peak ({fmt_key}: {r['rating']})")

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
    ap = argparse.ArgumentParser(description="Patzer bot daily report with delta tracking")
    ap.add_argument("bots", nargs="*", metavar="BOT", help="Bot names (default: all v1-v8)")
    ap.add_argument("--no-recent", action="store_true", help="Skip recent games section")
    ap.add_argument("--json", action="store_true", help="Output raw JSON snapshot (for cron)")
    ap.add_argument("--since", type=Path, help="Compare against previous snapshot file")
    args = ap.parse_args()

    bots = [f"patzer_{b}" if not b.startswith("patzer_") else b for b in (args.bots or [])]
    if not bots:
        bots = BOTS

    # Fetch all bot stats (once per bot)
    current_stats: dict[str, dict] = {}
    for name in bots:
        s = user_stats(name)
        current_stats[name] = s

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

        # Save snapshot (always, so baseline advances even on quiet days)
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
                prev.get("_timestamp", 0),
                show_recent=not args.no_recent,
            )
        )
        return

    # ── One-off mode ───────────────────────────────────────────────
    print(generate_report(current_stats, {"bots": {}, "_timestamp": 0}, 0, show_recent=not args.no_recent))


if __name__ == "__main__":
    main()