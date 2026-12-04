// Undervisited Radar: Rank the Next Roblox Breakout
//
// Reads one snapshot of Roblox game records from the input directory and
// writes a ranked list of at most 10 eligible game ids (visits under 25,000)
// expected to pass 100,000 visits within the 30 days after the snapshot.
//
// How it works (fitted on the 12 public practice snapshots):
//   1. For every eligible game, a ridge regression predicts the log ratio of
//      its average daily visits over the next 30 days to its recent daily
//      level, from growth slopes, momentum, spike shape, favorites share,
//      session length, age and history length.
//   2. The prediction is turned into a z-score against the daily rate the
//      game still needs to reach 100,000 visits, then into a breakout
//      probability with a Platt calibration.
//   3. The platform drift (median growth of established games) estimates the
//      week kind: a strongly negative drift means a week where nothing broke
//      out, so the answer is the empty list. Otherwise the list length is
//      set from the expected number of breakouts, blending a regression
//      estimate with the count of confident games.
//   4. Picks are the highest-probability games, most likely first.
//
// The program is deterministic: same input bytes give same output bytes.
// It reads only the input directory and writes only answer files inside the
// output directory. It never writes outside the output directory and never
// changes the output directory itself.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------------------------
// Fitted constants (ridge regression on the 12 public practice snapshots,
// Platt calibration of the resulting z-scores, and a small regression that
// estimates the number of breakouts in the snapshot).
// ---------------------------------------------------------------------------

// Ridge weights, one per feature below (index 0 is the intercept).
const WEIGHTS = [
  -0.074766, -0.304787, -0.251951, 0.322184, -0.333736, -0.053807, 0.329377,
  -0.349999, 0.064904, 0.062574, -0.18874, -0.367546, 0.115084, -0.065292,
  0.144646, 0.021328, -0.007097, -0.014467,
];
// Feature means (features 1..17) and standard deviations from the fit.
const MU = [
  0.179148, 0.123526, 0.015986, 0.012536, 0.6016, 0.014919, 0.540603,
  0.052467, 0.694935, 3.572775, 0.852258, 0.434624, 4.681772, -0.00191,
  0.019293, 0.986707, 0.316129,
];
const SD = [
  0.414739, 0.204319, 0.100175, 0.227281, 1.713467, 0.309001, 0.516917,
  0.029847, 0.387407, 1.581743, 0.287697, 0.189707, 1.589163, 0.019363,
  0.023365, 0.0613, 0.073931,
];
// Residual standard deviation of the log-ratio regression.
const SIGMA = 0.683872;
// Platt calibration: p = sigmoid(A * z + B).
const PLATT_A = 1.445572;
const PLATT_B = 0.611673;
// Breakout-count regression: T_hat = C0 + C1 * sum(p) + C2 * (estSlope * 100).
const THAT_COEF = [-4.230332, 1.771655, 0.796655];
// A week whose established games drift at or below this slope broke out
// nowhere in the practice data: answer with the empty list.
const NOTHING_SLOPE = -0.016;

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

function logSlope(values: number[]): number {
  const n = values.length;
  if (n < 2) return 0;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += i;
    sy += Math.log(Math.max(values[i], 0) + 1);
  }
  const mx = sx / n;
  const my = sy / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
    num += dx * (Math.log(Math.max(values[i], 0) + 1) - my);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid]!;
  return (sorted[mid - 1]! + sorted[mid]!) / 2;
}

function sigmoid(x: number): number {
  const c = Math.max(-30, Math.min(30, x));
  return 1 / (1 + Math.exp(-c));
}

// Round half to even, like Python's round(), so list lengths match the
// reference implementation exactly.
function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

// ---------------------------------------------------------------------------
// Snapshot types and features
// ---------------------------------------------------------------------------

interface Game {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  snapshot_date: string;
  games: Game[];
}

// Features, in the order the fitted weights expect:
//   0 intercept, 1 slope7, 2 slope14, 3 slope_nz, 4 slope4,
//   5 log(last3/prev3), 6 log(last/last3), 7 log(max/last3),
//   8 favorites share, 9 session/20, 10 log(age), 11 nonzero days/14,
//   12 up-days/6, 13 log(last3),
//   14 established-games median slope, 15 eligible median slope,
//   16 established median ratio, 17 fraction of eligible games growing.
function gameFeatures(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (d[i]! > 0) nzIdx.push(i);
  const nz = nzIdx.length;
  const last3 = (d[n - 3]! + d[n - 2]! + d[n - 1]!) / 3;
  const prev3 =
    n >= 6
      ? (d[n - 6]! + d[n - 5]! + d[n - 4]!) / 3
      : (d[0]! + d[1]! + d[2]!) / 3;
  const mx = Math.max(...d);
  const slope7 = logSlope(d.slice(-7));
  const slope14 = logSlope(d);
  const nzD = nzIdx.map((i) => d[i]!);
  const slopeNz = nzD.length >= 2 ? logSlope(nzD) : 0;
  const slope4 = nzD.length >= 2 ? logSlope(nzD.slice(-4)) : 0;
  const fav = g.favorites / Math.max(g.visits, 1);
  let ups = 0;
  for (let i = Math.max(1, n - 6); i < n; i++) {
    if (d[i]! > d[i - 1]!) ups++;
  }
  return [
    1,
    slope7,
    slope14,
    slopeNz,
    slope4,
    Math.log(Math.max(last3, 1) / Math.max(prev3, 1)),
    Math.log(Math.max(d[n - 1]!, 1) / Math.max(last3, 1)),
    Math.log(Math.max(mx, 1) / Math.max(last3, 1)),
    fav,
    g.avg_session_min / 20,
    Math.log(Math.max(g.days_since_release, 1)),
    nz / 14,
    ups / 6,
    Math.log(Math.max(last3, 1)),
  ];
}

function weekFeatures(games: Game[]): number[] {
  const est = games.filter(
    (g) => g.visits >= 25000 && g.days_since_release >= 30,
  );
  const elig = games.filter((g) => g.visits < 25000);
  const estSlope =
    est.length === 0
      ? 0
      : median(est.map((g) => logSlope(g.daily_visits.slice(-7))));
  const eligSlope =
    elig.length === 0
      ? 0
      : median(elig.map((g) => logSlope(g.daily_visits.slice(-7))));
  const estRatio =
    est.length === 0
      ? 1
      : median(
          est.map((g) => {
            const d = g.daily_visits;
            const n = d.length;
            const last3 = (d[n - 3]! + d[n - 2]! + d[n - 1]!) / 3;
            const prev3 =
              n >= 6
                ? (d[n - 6]! + d[n - 5]! + d[n - 4]!) / 3
                : (d[0]! + d[1]! + d[2]!) / 3;
            return last3 / Math.max(prev3, 1);
          }),
        );
  const fracGrow =
    elig.length === 0
      ? 0
      : elig.filter((g) => logSlope(g.daily_visits.slice(-7)) > 0.08)
          .length / elig.length;
  return [estSlope, eligSlope, estRatio, fracGrow];
}

// ---------------------------------------------------------------------------
// Ranking
// ---------------------------------------------------------------------------

function predict(snapshot: Snapshot): string[] {
  const games = snapshot.games ?? [];
  const wf = weekFeatures(games);
  const estSlope = wf[0]!;

  // A week where nothing broke out: the empty list is the only answer
  // that scores. The practice weeks with nothing breaking out all had
  // established-games drift at or below this slope.
  if (estSlope <= NOTHING_SLOPE) return [];

  const scored: { p: number; id: string }[] = [];
  for (const g of games) {
    if (!(g.visits < 25000)) continue;
    const d = g.daily_visits;
    const n = d.length;
    const last3 = (d[n - 3]! + d[n - 2]! + d[n - 1]!) / 3;
    let p: number;
    if (last3 <= 0) {
      p = sigmoid(PLATT_A * -99 + PLATT_B);
    } else {
      const feats = [...gameFeatures(g), ...wf];
      let lr = WEIGHTS[0]!;
      for (let i = 1; i < feats.length; i++) {
        lr += WEIGHTS[i]! * ((feats[i]! - MU[i - 1]!) / SD[i - 1]!);
      }
      const need = (100000 - g.visits) / 30;
      const z = (lr - Math.log(need / last3)) / SIGMA;
      p = sigmoid(PLATT_A * z + PLATT_B);
    }
    scored.push({ p, id: String(g.id) });
  }
  // Most likely first; break ties by id so the order is deterministic.
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const sumP = scored.reduce((acc, s) => acc + s.p, 0);
  const tHat =
    THAT_COEF[0]! + THAT_COEF[1]! * sumP + THAT_COEF[2]! * (estSlope * 100);
  const confident = scored.filter((s) => s.p > 0.25).length;
  let k = roundHalfEven(0.5 * tHat + 0.5 * confident);
  k = Math.max(1, Math.min(10, k));
  return scored.slice(0, k).map((s) => s.id);
}

// ---------------------------------------------------------------------------
// Entry point: read every <id>.in in the input directory, write <id>.out.
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
// MAKEFUN_BOT_DIR names this program's own tree; the program needs nothing
// from it, but reading the name keeps the entry honest about its inputs.
void process.env.MAKEFUN_BOT_DIR;

mkdirSync(OUTPUT_DIR, { recursive: true });
const inputs = readdirSync(INPUT_DIR)
  .filter((name) => name.endsWith(".in"))
  .sort();
for (const name of inputs) {
  const id = name.slice(0, -3);
  const raw = readFileSync(join(INPUT_DIR, name), "utf8");
  const text = raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw;
  const snapshot = JSON.parse(text) as Snapshot;
  const ranked = predict(snapshot);
  const outPath = join(OUTPUT_DIR, `${id}.out`);
  writeFileSync(outPath, `${JSON.stringify({ ranked })}\n`, { mode: 0o644 });
}
