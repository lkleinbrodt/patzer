# Rate Limit Death Spiral — Analysis

**Date:** 2026-05-18 ~01:35 AM PT (08:35 UTC)
**Affected bots:** patzer_v1 through patzer_v5 (all cycling bots)
**Status:** Stalled — zero games played in ~3 hours

---

## Symptoms

Bot accepts challenges and plays fine for a while, then hits Lichess's `/api/challenge/{}` rate limit and **cannot escape**. Every challenge attempt returns:

```
WARNING  Endpoint /api/challenge/{} is rate limited. Waiting 120 seconds until next request.
ERROR    {'error': 'Too many requests. Try again later.',
         'bot_is_rate_limited': True,
         'rate_limit_timeout': datetime.timedelta(seconds=120)}
```

The 120s backoff expires, the bot tries again with a different opponent, and immediately gets the same error. This repeats **indefinitely** — across bot rotations, across different accounts.

## Timeline (UTC, 2026-05-18)

| Time | Event |
|---|---|
| 03:56 | Scrollback begins — patzer_v5 already stuck in rate limit loop |
| ~04:00–05:00 | v5 trying every 2 min: Humaia, turochamp-2ply, Demolito_L3, maia9, etc. — all rate limited |
| 05:28:19 | **patzer_v5 won!** (game kKWQM3qb, by checkmate) — one game squeezed through |
| 05:29:20 | Next challenge → immediately rate limited again |
| 05:31:36 | **mochi_bot won!** (game 6tJf3F2Y, against patzer_v5) |
| 05:32:44 | Next challenge → immediately rate limited again |
| 05:32–07:26 | v5 stuck in rate limit loop for ~2 hours |
| 07:26:59 | cycle: v5 finished (exit 0), starting v1 |
| 07:27–07:28 | v1 loads checkpoint — first challenge immediately rate limited |
| 07:28–08:27 | v1 stuck for ~1 hour |
| 08:27:29 | cycle: v1 finished, starting v2 |
| 08:27–08:28 | v2 loads checkpoint — first challenge immediately rate limited |
| 08:28–08:35+ | v2 stuck (current) |

**Every single bot** across 3+ rotations hit the rate limit on their very first challenge. This confirms the rate limit is **per-IP**, not per-bot-account.

## Root Cause

### 1. IP-level rate limiting from Lichess

All 8 patzer accounts run behind the same home IP (`wlp2s0`, Cloudflare tunnel out). Lichess's bot challenge API enforces a per-IP rate limit (likely tied to the "100 games per day against other bots" rule mentioned in `config.py:76`). Once the combined challenge volume from all bots exceeds this, every subsequent challenge from any bot gets rejected.

### 2. The death spiral is self-sustaining

The bot's architecture makes it impossible to recover:

- `challenge_timeout: 0` in the config means **no delay between failed challenges** beyond the 120s Lichess mandates
- When the rate limit clears (if it does), the bot floods another request instantly → re-triggers the limit
- The `ready_for_challenge()` → `is_suitable_opponent()` loop in `matchmaking.py` cycles through opponents every 2 minutes, burning through the rate limit budget
- Lichess's rate limit bucket refill rate is apparently slower than the bot's retry cadence

### 3. cycle_bots doesn't help

`cycle_bots.py` rotates through bots, which would help against per-account limits. But since the limit is per-IP, switching accounts just gives each new bot the same cold shoulder. The cycle also resets the `challenge_filter` blocklist, but the filter is irrelevant when no challenges go through.

## Log Snippets

### A working game (last one, ~05:28 UTC)

```
[05/18/26 05:28:19] INFO     patzer_v5 won!
                    INFO     Game won by checkmate.
                    INFO     *** https://lichess.org/kKWQM3qb/black [player] patzer_v5: Good game!
                    INFO     --- https://lichess.org/kKWQM3qb/black Game over
                    INFO     Next challenge will be created after Mon May 18 05:29:19 2026
```

### The death spiral (immediately after that game)

```
[05/18/26 05:29:20] INFO     Challenging a random bot
                    INFO     Using the default matchmaking configuration.
                    INFO     Seeking bullet game with opponent rating in [1266, 2066] ...
                    INFO     Will challenge melsh_bot for a standard game.
                    WARNING  Endpoint /api/challenge/{} is rate limited. Waiting 120 seconds...
                    ERROR    {'error': 'Too many requests. Try again later.', ...}
                    INFO     Next challenge will be created after Mon May 18 05:31:44 2026
                    INFO     Challenge id is None.
```

### Repetition across bots (v1 → v2 → v3)

Same pattern, each after cycle rotation:

```
--- cycle: dwell done; sending SIGINT to patzer_v5 (wait for games to finish) ---
--- cycle: patzer_v5 finished (exit 0) ---
--- cycle: starting patzer_v1 (dwell 3600s) ---
... (loads checkpoint, connects) ...
[05/18/26 07:28:34] INFO     Will challenge bernstein-2ply for a standard game.
                    WARNING  Endpoint /api/challenge/{} is rate limited. Waiting 120 seconds...
```

### The "100 games per day" warning (fires every bot rotation)

```
WARNING  A bot is only allowed to play 100 games per day against other bots.
         Please check your config file to make sure your bot won't use up all
         its allotted games quickly.                                 config.py:76
```

### Config (`challenge_timeout: 0`)

From the logs:
```
challenge_timeout: 0  → immediate retry after failed challenge
```

## What Needs to Change (Code)

### In `cycle_bots.py` or bot config:

1. **Add a per-IP rate limit guard.** Check the rate limit error, and if `bot_is_rate_limited` is true, wait significantly longer (5-10 minutes) instead of 120 seconds. Even better: detect IP-level rate limiting and pause ALL bots.

2. **Increase backoff on consecutive rate limits.** The current `rate_limit_timeout` (120s) is static — it doesn't grow. Exponential backoff (120s → 240s → 480s ... capped at 30 min) would let the limit cool off.

3. **Track rate limit state across bot rotations.** cycle_bots currently starts each bot with a clean slate — no memory that the last 3 bots were all rate limited. Each new bot immediately requests a challenge and gets smacked down. Store the rate limit state and skip challenge attempts if it's still hot.

### In `bot/configs/patzer_v*.yml`:

4. **Increase `challenge_timeout`** from 0 to something sane like 10-30 seconds. Zero is too aggressive for Lichess's API limits.

5. **Consider adding `abort_time: 45`** to match the earlier abort-time issue mitigation (already documented in patzer-bot-operations skill).

### In lichess-bot integration:

6. **Intercept the rate limit warning at the `matchmaking.py:110` error handler.** Instead of just logging and waiting 120s, escalate to cycle_bots so it can pause the entire cycle.

## Environment

```
Memory: 7.6Gi total, 2.3Gi used (fine, no memory pressure)
Swap:   7.8Gi, 1.5Gi used (moderate)
Network: home IP via wlp2s0, Cloudflare tunnel
Bots:   8 patzer accounts cycling on one machine
```
