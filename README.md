# Undervisited Radar: Rank the Next Roblox Breakout

[![Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kunala23/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kunala23/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A make.fun bounty entry: an offline Node.js 22 program that reads one Roblox
game snapshot (`/input/<id>.in`) and writes a ranked shortlist of the games
under 25,000 visits most likely to pass 100,000 visits within the next 30 days
(`/output/<id>.out`).

## How it works

1. **Nothing-week gate.** When the whole platform's daily visits barely grow
   (platform drift < 1.08) and even the strong growers are weak (90th
   percentile daily-growth slope < 0.11), the answer is the empty list — the
   only passing answer on a week where nothing breaks out.
2. **Two scores per eligible game.**
   - A spike-cleaned exponential projection of the next 30 days of visits:
     one-day spikes are replaced by the local median first, so a single
     viral day that fades cannot inflate the forecast; growth is capped at
     +25%/day and flattens after 14 days. Launches with only a few days of
     history get a modest prior growth rate scaled by staying power
     (session length and favorites share). Candidates must project to at
     least 105,000 visits.
   - A logistic-regression breakout probability over 17 snapshot features
     (recent level, robust growth slope, week-over-week and last-3-day
     acceleration, spike and fade shape, favorites share, session length,
     age, days of history, visits still needed, platform drift). Weights
     were fitted on the kit's 12 public practice snapshots and are baked
     into `main.ts`.
3. **Blend.** Candidates are ranked by 30% projection rank + 70%
   regression rank; the top 10 are returned.

Deterministic (no randomness, no clock, ties broken by game id), runs in
~200 ms per snapshot — well inside the 2 s cap.

## Local practice score

Scored with the kit's own checker (`examples/reference/checker/pack/main.ts`)
on all 13 public examples: **total 8.60 / 13, 10 of 13 cases pass**
(ex1 1.00; p08 0.94; p07 0.63; p02 0.59; p09 0.57; p04 0.45; p03 0.45;
p06 0.40; p05 0.33; p01 0.25; p10–p12 1.00 each on empty lists).

## Files

- `main.ts` — the entrypoint (Node 22, no dependencies)
- `prompt.txt` — the brief, in the entrant's own words
- `.makefun/owner.json` — claim file naming the payout wallet

## License

MIT — see `LICENSE`.
