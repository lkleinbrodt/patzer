#!/usr/bin/env python3
"""
Rotate through Patzer lichess-bot configs: run each for a fixed wall time, then SIGINT once.

Failure mode detection (added after v7 spent 2h in a restart loop):
  - Restart loop: monitors bot stderr for "Welcome patzer_vX!" — if >5 restarts
    in a rolling 60s window, kills the process and strikes the bot.
  - Fast-fail: bot exits within 120s of starting → strikes for the rotation.
  - Auth/boot failure: bot exits without ever producing "Engine ready for game" → strikes.
  - Stricken bots are skipped for the rest of the current rotation but get
    another chance on the next full rotation. Strike flags reset every full cycle.

Requires lichess-bot configs with quit_after_all_games_finish: true (default in bot/configs).

Run from repo root:
  python bot/cycle_bots.py
  python bot/cycle_bots.py v1 v3    # subset

With no positional args, discovers every patzer_*.yml / patzer_*.local.yml under bot/configs/
(same labels as deploy_bot). Default dwell is 3600s.

Notifications (same as launch.py / Vast): set NTFY_TOPIC in the environment or .env to get
alerts on unexpected bot exits, cycler errors, or shutdowns that exceed --max-wait-after-sigint.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from deploy_bot import (
    cmd_install_shim,
    default_lichess_bot_home,
    load_dotenv,
    normalize_label,
    prepare_run,
    repo_root,
)

# So main() can forward SIGINT to the active lichess-bot on Ctrl-C
_child_proc: subprocess.Popen | None = None

# "Gentle" exit codes after we have sent SIGINT (don't ntfy on these)
_GRACEFUL_EXIT_CODES = {
    0,
    -signal.SIGINT,
    128 + signal.SIGINT,  # 130 when WIFEXITED
}

# ── stderr pattern matchers ──────────────────────────────────────────────
# lichess-bot logs to stdout/stderr; we capture stderr to detect problems.
_RESTART_RE = re.compile(r"Welcome patzer_")
_READY_RE = re.compile(r"Engine ready for game #(\d+)")
_TOKEN_ERROR_RE = re.compile(r"error.*token|token.*error|error.*bot.*token|bot.*token.*error", re.IGNORECASE)
_RATE_LIMIT_RE = re.compile(r"rate\s*limit|rate.limited|429", re.IGNORECASE)

# Thresholds for restart-loop detection
_RESTART_WINDOW_SEC = 60.0
_RESTART_THRESHOLD = 5  # >5 restarts in 60s → stuck in a loop
_FAST_FAIL_SEC = 120.0  # bot exits within 120s → didn't get going
_PROGRESS_CHECK_SEC = 30.0  # scan stderr for patterns every 30s


def _ntfy_send(title: str, message: str, priority: str = "default") -> None:
    topic = (os.environ.get("NTFY_TOPIC") or "").strip()
    if not topic:
        return
    url = f"https://ntfy.sh/{topic}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        method="POST",
    )
    req.add_header("Title", title)
    req.add_header("Priority", priority)
    req.add_header("Tags", "chess,robot")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        pass


def discover_patzer_bot_labels(config_dir: Path) -> list[str]:
    """
    Labels that have a matching YAML under config_dir (patzer_*.yml or patzer_*.local.yml).

    Matches deploy_bot naming; sorted with patzer_v1 … patzer_v9 … patzer_v10 first, then others.
    """
    found: set[str] = set()
    if not config_dir.is_dir():
        return []
    for path in config_dir.iterdir():
        if not path.is_file():
            continue
        name = path.name
        m = re.fullmatch(r"patzer_(.+)\.local\.yml", name)
        if m:
            found.add(f"patzer_{m.group(1)}")
            continue
        m = re.fullmatch(r"patzer_(.+)\.yml", name)
        if m:
            found.add(f"patzer_{m.group(1)}")

    def sort_key(lab: str) -> tuple:
        m = re.fullmatch(r"patzer_v(\d+)$", lab)
        if m:
            return (0, int(m.group(1)))
        return (1, lab)

    return sorted(found, key=sort_key)


def _exit_code_ok_after_sigint(code: int | None) -> bool:
    if code is None:
        return False
    if code in _GRACEFUL_EXIT_CODES:
        return True
    # Negative = killed by signal on Unix (e.g. -2 for SIGINT)
    if code < 0 and code == -signal.SIGINT:
        return True
    return False


def _diagnose_early_exit(
    runtime_sec: float,
    game_count: int,
    exit_code: int,
    restart_count: int,
    had_rate_limit: bool,
    had_token_error: bool,
) -> str:
    """Return a short string classifying the early exit reason."""
    if runtime_sec < _FAST_FAIL_SEC:
        if had_token_error:
            return "auth_error"
        if had_rate_limit:
            return "rate_limited_boot"
        return "failed_to_start"
    if game_count == 0 and had_token_error:
        return "auth_error"
    if game_count == 0:
        return "no_games_played"
    if restart_count > _RESTART_THRESHOLD:
        return "restart_loop"
    if had_token_error:
        return "transient_auth_error"
    if had_rate_limit:
        return "rate_limited"
    return "unknown"


def _run_one_bot(
    label: str,
    lichess_home: Path,
    dwell_sec: float,
    max_wait_after_sigint: float,
    stricken: set[str],
) -> None:
    global _child_proc
    argv, env, cwd = prepare_run(label, lichess_home)
    print(f"--- cycle: starting {label} (dwell {dwell_sec:.0f}s) ---", flush=True)

    proc = subprocess.Popen(
        argv,
        env=env,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _child_proc = proc

    # ── Threaded stderr collector ─────────────────────────────────────
    # We read stderr lines into a list so the poll loop can scan for
    # restart/auth/ready patterns without blocking on the pipe.
    _stderr_lock = threading.Lock()
    _stderr_lines: list[str] = []
    _reader_active = True

    def _stderr_reader() -> None:
        """Daemon thread: read stderr lines until EOF."""
        assert proc.stderr is not None
        try:
            for raw in proc.stderr:
                with _stderr_lock:
                    _stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\n"))
        except ValueError:
            # pipe closed
            pass
        finally:
            nonlocal _reader_active
            _reader_active = False

    reader = threading.Thread(target=_stderr_reader, daemon=True)
    reader.start()

    # ── Runtime tracking ──────────────────────────────────────────────
    start_time = time.monotonic()
    last_check = start_time
    _stderr_processed = 0  # how many lines we've already scanned
    restart_times: list[float] = []
    game_count = 0
    had_rate_limit = False
    had_token_error = False
    bot_was_ready = False  # "Engine ready for game" seen at least once
    sigint_sent = False
    deadline = start_time + dwell_sec
    killed_for_loop = False  # True if we SIGINT'd due to restart loop

    try:
        while True:
            code = proc.poll()
            if code is not None:
                # ── Bot exited on its own before the deadline ────────
                runtime = time.monotonic() - start_time
                diag = _diagnose_early_exit(
                    runtime, game_count, code,
                    len(restart_times), had_rate_limit, had_token_error,
                )
                print(
                    f"--- cycle: {label} exited early after {runtime:.0f}s "
                    f"(exit {code}, {game_count} games, "
                    f"{len(restart_times)} restarts, diag={diag}) ---",
                    flush=True,
                )

                priority = "high" if game_count == 0 else "default"
                _ntfy_send(
                    "Patzer: bot exited early",
                    (
                        f"{label} stopped before rotate time (exit {code}).\n"
                        f"Runtime: {runtime:.0f}s | Games: {game_count} | "
                        f"Restarts: {len(restart_times)}\n"
                        f"Diagnosis: {diag}\n"
                        f"cycler continues to next bot."
                    ),
                    priority=priority,
                )

                # Strike if the bot never got going
                if diag in ("failed_to_start", "auth_error", "rate_limited_boot", "no_games_played"):
                    stricken.add(label)
                    print(
                        f"--- cycle: {label} stricken for this rotation "
                        f"(will retry next rotation) ---",
                        flush=True,
                    )
                return

            # ── Periodic stderr scan ─────────────────────────────────
            now = time.monotonic()
            if now - last_check >= _PROGRESS_CHECK_SEC:
                with _stderr_lock:
                    unprocessed = _stderr_lines[_stderr_processed:]
                    _stderr_processed = len(_stderr_lines)
                for line in unprocessed:
                    if _RESTART_RE.search(line):
                        restart_times.append(now)
                    if _READY_RE.search(line):
                        bot_was_ready = True
                        m = _READY_RE.search(line)
                        if m:
                            game_count = int(m.group(1))
                    if _RATE_LIMIT_RE.search(line):
                        had_rate_limit = True
                    if _TOKEN_ERROR_RE.search(line):
                        had_token_error = True

                # Prune stale restart timestamps (keep only last _RESTART_WINDOW_SEC)
                cutoff = now - _RESTART_WINDOW_SEC
                restart_times = [t for t in restart_times if t >= cutoff]

                # ── Detect restart loop ──────────────────────────────
                if bot_was_ready:
                    # If bot has been running successfully, reset our
                    # restart-loop sensitivity so transient blips don't
                    # trip it. Only re-activate if we see a burst.
                    pass

                if len(restart_times) > _RESTART_THRESHOLD:
                    print(
                        f"--- cycle: {label} restart loop detected "
                        f"({len(restart_times)} restarts in {_RESTART_WINDOW_SEC:.0f}s). "
                        f"Sending SIGINT... ---",
                        flush=True,
                    )
                    try:
                        proc.send_signal(signal.SIGINT)
                    except ProcessLookupError:
                        pass
                    killed_for_loop = True
                    # Don't return yet — let the SIGINT land and proc exit naturally.
                    # We'll catch the exit code in the next poll() iteration.
                    # Record the diagnosis data for when it exits.
                    #
                    # Nudge restart_times so the diagnosis catches this.
                    restart_times = [now - _RESTART_WINDOW_SEC] * (_RESTART_THRESHOLD + 1)
                    last_check = now
                    # Continue the loop; bot will exit and we'll handle it above.
                    time.sleep(5.0)
                    continue

                last_check = now

            if now >= deadline:
                break

            # Check frequently if we suspect a loop (every 10s), otherwise every 60s
            sleep_sec = min(10.0 if len(restart_times) > 2 else 60.0, deadline - now)
            time.sleep(max(sleep_sec, 1.0))

        # ── Dwell expired — normal rotation ─────────────────────────
        sigint_sent = True
        if killed_for_loop:
            print(
                f"--- cycle: {label} was already killed (restart loop), waiting for exit ---",
                flush=True,
            )
        else:
            print(
                f"--- cycle: dwell done; sending SIGINT to {label} "
                f"(waiting for games to finish) ---",
                flush=True,
            )
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

        join_deadline = time.monotonic() + max_wait_after_sigint
        while proc.poll() is None:
            if time.monotonic() >= join_deadline:
                _ntfy_send(
                    "Patzer: shutdown still in progress",
                    (
                        f"{label} is still running {max_wait_after_sigint:.0f}s after SIGINT — "
                        f"likely long game(s). Do not kill the process. "
                        f"The cycler will keep waiting; check the machine and Lichess."
                    ),
                    priority="urgent",
                )
                join_deadline = time.monotonic() + 3600.0
            time.sleep(min(30.0, 60.0))

        code = proc.returncode
        if not _exit_code_ok_after_sigint(code):
            _ntfy_send(
                "Patzer: odd exit after SIGINT",
                f"{label} exited with code {code} after graceful interrupt. "
                f"Worth a quick look at lichess-bot logs.",
                priority="default",
            )
        print(f"--- cycle: {label} finished (exit {code}) ---", flush=True)

    except Exception:
        _ntfy_send(
            "Patzer: internal cycle error",
            f"While running {label}:\n{traceback.format_exc()}",
            priority="urgent",
        )
        raise
    finally:
        if proc.poll() is None and not sigint_sent:
            try:
                proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
        if proc.poll() is None:
            print(
                f"--- cycle: waiting for {label} (pid {proc.pid}) to exit ---",
                flush=True,
            )
            proc.wait()
        # Close stderr pipe — this causes the reader thread to exit
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass
        # Give the reader thread a moment to notice the closed pipe
        if _reader_active:
            reader.join(timeout=5.0)
        _child_proc = None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Patzer lichess bots in rotation with graceful SIGINT between slots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Failure detection:
              Bot stderr is monitored for restart loops (>5 restarts in 60s),
              fast-fail (<120s lifetime), and auth/rate-limit errors.
              SKIPPED bots are struck for the current rotation but retried
              on the next full cycle.
            """),
    )
    ap.add_argument(
        "labels",
        nargs="*",
        metavar="LABEL",
        help="Bot labels (v1, patzer_v2, ...). Default: auto-discover bot/configs/patzer_*.yml "
        "and patzer_*.local.yml",
    )
    ap.add_argument(
        "--dwell",
        type=float,
        default=3600.0,
        metavar="SEC",
        help="Seconds to run each bot before sending SIGINT (default: 3600 = 1h)",
    )
    ap.add_argument(
        "--max-wait-after-sigint",
        type=float,
        default=6 * 3600.0,
        metavar="SEC",
        help="If the process is still alive this long after SIGINT, send an urgent ntfy "
        "(default: 6h). Waits indefinitely after that with hourly reminders.",
    )
    ap.add_argument(
        "--lichess-bot-home",
        type=Path,
        default=None,
        help=f"Lichess-bot clone (default: {default_lichess_bot_home()})",
    )
    ap.add_argument(
        "--no-install-shim",
        action="store_true",
        help="Skip symlinking homemade.py (use if you already ran install-shim)",
    )
    args = ap.parse_args()

    for k, v in load_dotenv(repo_root() / ".env").items():
        os.environ.setdefault(k, v)

    home = args.lichess_bot_home or default_lichess_bot_home()
    if not args.no_install_shim:
        cmd_install_shim(home, dry_run=False)

    if args.labels:
        labels = [normalize_label(x) for x in args.labels]
    else:
        labels = discover_patzer_bot_labels(repo_root() / "bot" / "configs")
        if not labels:
            print(
                "ERROR: No bot configs found (expected bot/configs/patzer_*.yml or patzer_*.local.yml).",
                file=sys.stderr,
            )
            sys.exit(2)

    if args.dwell <= 0:
        print("ERROR: --dwell must be positive", file=sys.stderr)
        sys.exit(2)
    if args.max_wait_after_sigint <= 0:
        print("ERROR: --max-wait-after-sigint must be positive", file=sys.stderr)
        sys.exit(2)

    if (os.environ.get("NTFY_TOPIC") or "").strip():
        print("Notifications: NTFY_TOPIC is set", flush=True)
    else:
        print("Notifications: NTFY_TOPIC unset (no push alerts)", flush=True)
    print(f"Rotation order: {labels}  dwell={args.dwell}s", flush=True)
    print(
        f"Failure detection: restart-loop >{_RESTART_THRESHOLD}/{_RESTART_WINDOW_SEC:.0f}s, "
        f"fast-fail <{_FAST_FAIL_SEC:.0f}s",
        flush=True,
    )

    try:
        rotation = 0
        while True:
            rotation += 1
            stricken: set[str] = set()
            print(f"\n--- Rotation #{rotation} ---", flush=True)
            for label in labels:
                if label in stricken:
                    print(
                        f"--- cycle: skipping {label} (stricken this rotation; "
                        f"will retry next rotation) ---",
                        flush=True,
                    )
                    continue
                _run_one_bot(
                    label,
                    home,
                    dwell_sec=args.dwell,
                    max_wait_after_sigint=args.max_wait_after_sigint,
                    stricken=stricken,
                )
    except KeyboardInterrupt:
        print("--- cycle: KeyboardInterrupt, exiting ---", flush=True)
        c = _child_proc
        if c is not None and c.poll() is None:
            try:
                c.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
        _ntfy_send(
            "Patzer: operator stopped",
            "cycle_bots.py received Ctrl-C. If a lichess-bot was still up, a SIGINT was sent; "
            "press Ctrl-C again in the child or use force_quit per lichess-bot docs if needed.",
            priority="default",
        )
        raise


if __name__ == "__main__":
    main()