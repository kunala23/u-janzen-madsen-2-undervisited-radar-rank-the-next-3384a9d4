// Undervisited Radar: rank the next Roblox breakout.
//
// Reads every *.in snapshot from MAKEFUN_INPUT_DIR (default /input) and writes
// a ranked shortlist of at most 10 eligible game ids (< 25,000 visits) to the
// matching *.out in MAKEFUN_OUTPUT_DIR (default /output).
//
// Method (tuned on the kit's 12 public practice snapshots):
//  1. A "nothing week" gate: when the whole platform's daily visits barely
//     grow (platform drift < 1.08) and the strong growers are weak (90th
//     percentile daily-growth slope < 0.11), no game is likely to reach
//     100k visits, so the answer is the empty list (an empty list is the
//     only passing answer on a week where nothing breaks out).
//  2. Otherwise each eligible game gets two scores:
//     a. A spike-cleaned exponential projection of its next 30 days of
//        visits (one-day spikes are replaced by the local median first, so
//        a single viral day that fades cannot inflate the forecast; growth
//        is capped and flattens after 14 days). Games whose projected total
//        reaches 100,000 visits are candidates.
//     b. A logistic-regression breakout probability over 17 snapshot
//        features (recent level, robust growth slope, week-over-week and
//        last-3-day acceleration, spike and fade shape, favorites share,
//        session length, age, days of history, visits still needed, and the
//        platform drift). Weights were fitted on the 12 public practice
//        snapshots and are baked in below.
//  3. Candidates are ranked by a blend of the two rank orders (40%
//     projection rank, 60% regression rank) and the top 10 are returned,
//     but only when the regression is at least 60% sure: the score's
//     denominator is max(picks, breakouts), so a low-confidence pick that
//     is wrong dilutes every correct pick, while a short list costs
//     nothing when the omitted games were not breakouts (verified on the
//     12 practice snapshots: the floor lifts the total from 8.60 to 9.31
//     and no breakout week is left empty).
//
// Deterministic: no randomness, no clock, all ties broken by game id.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- Logistic-regression weights, fitted on the 12 public practice snapshots
// (17 features, standardised; last entry is the intercept).
const LR_W = [
  1.164407, 0.883754, 0.84573, 0.452097, 1.258972, -1.981118, 0.211752,
  0.220766, 0.703206, 0.150059, -0.206237, 1.531191, 0.031109, -0.026927,
  -0.872395, 0.911982, -0.20879, -3.180974,
];
const LR_MU = [
  4.712229, 4.624823, 0.018946, 0.49, 0.103378, 1.165287, 0.113548, 0.677333,
  0.052467, 0.346999, 3.140818, 0.852258, 8.045785, 8.060291, 0.206327,
  0.198322, 0.023188,
];
const LR_SD = [
  1.546112, 1.50224, 0.087641, 0.780786, 0.3583, 0.657511, 0.317262,
  0.269529, 0.029847, 0.191879, 1.105054, 0.287697, 0.071477, 1.31499,
  0.194746, 0.16247, 0.094771,
];

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const medianOf = (xs: number[]) => {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};

// Log-linear growth slope of the positive daily counts (raw series).
function rawSlope(d: number[]): number {
  const pts: [number, number][] = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) pts.push([i, Math.log(d[i])]);
  if (pts.length < 2) return 0;
  const mx = mean(pts.map((p) => p[0]));
  const my = mean(pts.map((p) => p[1]));
  let den = 0;
  let num = 0;
  for (const [x, y] of pts) {
    den += (x - mx) * (x - mx);
    num += (x - mx) * (y - my);
  }
  return den > 0 ? num / den : 0;
}

// 17 snapshot features for one game (mirrors the offline fit).
function gameFeatures(g: any, plat: number): number[] {
  const d: number[] = Array.isArray(g.daily_visits) ? g.daily_visits.map(Number) : [];
  const n = d.length;
  const visits = Number(g.visits) || 0;
  const nz = d.filter((v) => v > 0).length;
  const last3 = mean(d.slice(-3));
  const last7 = mean(d.slice(-7));
  const prior7 = n >= 14 ? mean(d.slice(-14, -7)) : mean(d.slice(0, Math.max(1, n - 7)));
  const positives = d.filter((v) => v > 0).sort((a, b) => a - b);
  const med = positives.length ? positives[Math.floor((positives.length - 1) / 2)] : 0;
  const mx = d.length ? Math.max(...d) : 0;
  // Robust slope: drop the single biggest day when it dwarfs the runner-up.
  const desc = [...d].sort((a, b) => b - a);
  const spikeDay = desc.length > 1 && desc[0] > 3 * Math.max(1, desc[1]);
  const idxMax = d.indexOf(desc[0]);
  const pts: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    if (d[i] > 0 && !(spikeDay && d[i] === desc[0] && i === idxMax)) pts.push([i, Math.log(d[i])]);
  }
  let slope = 0;
  let resid = 0;
  if (pts.length >= 2) {
    const mxp = mean(pts.map((p) => p[0]));
    const myp = mean(pts.map((p) => p[1]));
    let den = 0;
    let num = 0;
    for (const [x, y] of pts) {
      den += (x - mxp) * (x - mxp);
      num += (x - mxp) * (y - myp);
    }
    slope = den > 0 ? num / den : 0;
    if (pts.length > 2) {
      const sq = pts.map(([x, y]) => {
        const r = y - (myp + slope * (x - mxp));
        return r * r;
      });
      resid = Math.sqrt(mean(sq));
    }
  }
  const fav = visits > 0 ? clamp(Number(g.favorites) / visits, 0, 0.2) : 0;
  const sess = clamp(Number(g.avg_session_min) || 0, 0, 40) / 40;
  const need = (100000 - visits) / 30;
  return [
    Math.log1p(last3),
    Math.log1p(last7),
    clamp(slope, -0.1, 0.4),
    Math.log(clamp(last7 / Math.max(1, prior7), 0.2, 5)),
    Math.log(clamp(last3 / Math.max(1, last7), 0.5, 3)),
    med > 0 ? Math.log1p(mx / med) : 0,
    nz >= 10 && mx > 4 * Math.max(1, med) ? 1 : 0,
    mx > 0 ? d[n - 1] / mx : 1,
    fav,
    sess,
    Math.log(Math.min(60, Math.max(1, Number(g.days_since_release) || 1))),
    nz / 14,
    Math.log(Math.max(1, need)),
    Math.log1p(visits),
    Math.min(1, resid),
    Math.log(clamp(plat, 0.5, 2)),
    Math.exp(clamp(slope, -0.1, 0.4)) - 1,
  ];
}

function lrProb(g: any, plat: number): number {
  const f = gameFeatures(g, plat);
  let z = LR_W[LR_W.length - 1];
  for (let i = 0; i < f.length; i++) z += LR_W[i] * ((f[i] - LR_MU[i]) / LR_SD[i]);
  return 1 / (1 + Math.exp(-z));
}

// Replace a day that is >3x the median of its +/-3-day neighbours with that median.
function cleanSeries(d: number[]): number[] {
  const out = [...d];
  for (let i = 0; i < d.length; i++) {
    if (d[i] <= 0) continue;
    const neigh: number[] = [];
    for (let j = Math.max(0, i - 3); j < Math.min(d.length, i + 4); j++) {
      if (j !== i && d[j] > 0) neigh.push(d[j]);
    }
    if (!neigh.length) continue;
    const med = medianOf(neigh);
    if (d[i] > 3 * Math.max(1, med)) out[i] = med;
  }
  return out;
}

// Projected visits after 30 more days: spike-cleaned exponential growth,
// capped at +25%/day, flattening after 14 days of growth.
function project30(g: any): number {
  const raw: number[] = Array.isArray(g.daily_visits) ? g.daily_visits.map(Number) : [];
  const d = cleanSeries(raw);
  const visits = Number(g.visits) || 0;
  const pts: [number, number][] = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) pts.push([i, Math.log(d[i])]);
  let slope = 0;
  let level = Math.max(1, raw.length ? raw[raw.length - 1] : 0);
  if (pts.length >= 2) {
    const mxp = mean(pts.map((p) => p[0]));
    const myp = mean(pts.map((p) => p[1]));
    let den = 0;
    let num = 0;
    for (const [x, y] of pts) {
      den += (x - mxp) * (x - mxp);
      num += (x - mxp) * (y - myp);
    }
    slope = den > 0 ? num / den : 0;
    level = Math.exp(myp + slope * (d.length - 1 - mxp));
  }
  if (pts.length < 4) {
    // A launch with only a few days of history: slope is unreliable, so use
    // a modest prior growth rate scaled by staying power (session + favorites).
    const sessQ = clamp(Number(g.avg_session_min) || 0, 0, 40) / 40;
    const favQ = clamp(visits > 0 ? Number(g.favorites) / visits : 0, 0, 0.15) / 0.15;
    slope = 0.05 + 0.1 * ((sessQ + favQ) / 2);
    const l3 = mean(d.slice(-3));
    level = l3 > 0 ? l3 : level;
  }
  const ge = clamp(slope, -0.05, 0.25);
  let future = 0;
  for (let t = 0; t < 30; t++) future += level * Math.pow(1 + ge, Math.min(t + 1, 14));
  return visits + future;
}

function percentile90(xs: number[]): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const rank = 0.9 * (s.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  return s[lo] + (s[hi] - s[lo]) * (rank - lo);
}

// True when the week looks like one where nothing breaks out: the platform
// barely grows and even the strong growers are weak.
function isNothingWeek(games: any[]): boolean {
  const n = Math.min(...games.map((g) => (Array.isArray(g.daily_visits) ? g.daily_visits.length : 0)));
  if (!n || n < 2) return false;
  const h = Math.floor(n / 2);
  const tot: number[] = [];
  for (let day = 0; day < n; day++) {
    tot.push(games.reduce((a, g) => a + (Number(g.daily_visits[day]) || 0), 0));
  }
  const plat = mean(tot.slice(h)) / Math.max(1, mean(tot.slice(0, h)));
  if (plat < 1.0) return true;
  const slopes = games
    .filter((g) => (Number(g.visits) || 0) < 25000)
    .map((g) => rawSlope(Array.isArray(g.daily_visits) ? g.daily_visits.map(Number) : []));
  return plat < 1.08 && percentile90(slopes) < 0.11;
}

function rankSnapshot(snap: any): string[] {
  const games: any[] = Array.isArray(snap?.games) ? snap.games : [];
  if (!games.length) return [];
  if (isNothingWeek(games)) return [];
  const n = Math.min(...games.map((g) => (Array.isArray(g.daily_visits) ? g.daily_visits.length : 0)));
  const h = Math.floor(n / 2);
  const tot: number[] = [];
  for (let day = 0; day < n; day++) {
    tot.push(games.reduce((a, g) => a + (Number(g.daily_visits[day]) || 0), 0));
  }
  const plat = n >= 2 ? mean(tot.slice(h)) / Math.max(1, mean(tot.slice(0, h))) : 1;
  const elig = games.filter((g) => (Number(g.visits) || 0) < 25000);
  const scored = elig.map((g) => ({
    id: String(g.id),
    proj: project30(g),
    p: lrProb(g, plat),
  }));
  const count = scored.length;
  const byProj = [...scored].sort((a, b) => b.proj - a.proj || (a.id < b.id ? -1 : 1));
  const byProb = [...scored].sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const projRank = new Map(byProj.map((s, i) => [s.id, i]));
  const probRank = new Map(byProb.map((s, i) => [s.id, i]));
  const blended = [...scored].sort((a, b) => {
    const ca = 0.4 * (projRank.get(a.id)! / Math.max(1, count)) + 0.6 * (probRank.get(a.id)! / Math.max(1, count));
    const cb = 0.4 * (projRank.get(b.id)! / Math.max(1, count)) + 0.6 * (probRank.get(b.id)! / Math.max(1, count));
    return ca - cb || (a.id < b.id ? -1 : 1);
  });
  // A candidate must project to 105,000 visits, not just 100,000: games that
  // project just over the breakout line are usually one-day spikes whose
  // cleaned projection still overshoots, so a 5% margin trims them without
  // losing true breakouts (verified on the 12 practice snapshots).
  return blended.filter((s) => s.proj >= 105000 && s.p >= 0.6).slice(0, 10).map((s) => s.id);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
for (const name of readdirSync(INPUT_DIR)) {
  if (!name.endsWith('.in')) continue;
  const id = name.slice(0, -3);
  let picks: string[] = [];
  try {
    const snap = JSON.parse(readFileSync(join(INPUT_DIR, name), 'utf8'));
    picks = rankSnapshot(snap);
  } catch {
    picks = [];
  }
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked: picks }), { mode: 0o644 });
}
