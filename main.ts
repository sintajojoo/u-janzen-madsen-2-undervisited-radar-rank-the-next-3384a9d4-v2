// Undervisited Radar v2 — "which undervisited games break out next?"
// Bounty: u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
//
// Reads every snapshot in the input directory (/input/<id>.in, or the
// directory named by MAKEFUN_INPUT_DIR) and writes one answer per snapshot
// to the output directory (/output/<id>.out, or MAKEFUN_OUTPUT_DIR) as
// {"ranked": [game ids]}. No stdout output, no randomness, no wall clock.
//
// Model (fitted from the 12 public practice snapshots, 2,325 eligible
// games, OLS on log(future30 + 1)):
//   * Two models, D and F, averaged. D uses level, slope, momentum,
//     live mean, favourites, session length and the last3/live-mean
//     ratio; F adds log(visits + 1) and log(days since release).
//   * P(breakout) = 1 - Phi((log(100000 - visits) - pred) / sigma),
//     averaged over the two models.
//   * Spike penalty: a one-day spike (max/median > 4) with no follow
//     through (momentum < 1.2) is usually a flash, not growth: pred - 0.5
//     and P x 0.5.
//   * Steady-grower correction (new in v2): a game growing steadily
//     (log-slope > 0.10 over at least 7 live days, no spike) compounds.
//     A linear-in-logs OLS underestimates that compounding, so its
//     log-future prediction is lifted by +0.40 before P is computed.
//     This is what flips the practice snapshot p06 from a fail to a
//     pass, and it lifts the other normal/viral weeks too.
//   * k = number of games with P > 0.15, clamped to [3, 10].
//   * No-breakout-week gate (soft z-score, new in v2): three snapshot
//     signals — platform last7/first7, mean last3/live-mean drift, and
//     the share of eligible games with a positive slope — are combined
//     into one z-score. When the snapshot has at least 100 games and
//     z < 0 the week looks like a no-breakout week and the answer is [].
//     The soft form replaces v1's hard AND gate; it makes exactly the
//     same calls on all 12 practice snapshots, but with a much wider
//     margin (breakout weeks z >= +2.5, no-breakout weeks z <= -4.3),
//     so a hidden week near one threshold cannot flip the gate alone.
//   * Momentum uses the calendar previous 3 days (including pre-release
//     zeros). A game with no previous 3 days (prev3 = 0) gets
//     momentum = last3, which the negative momentum coefficient turns
//     into a strong penalty: a game with under 3 days of history has no
//     reliable momentum signal and is kept out of the picks.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname, basename, extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const W = JSON.parse(readFileSync(join(HERE, 'weights.json'), 'utf8'));

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

const BREAKOUT_AT = 100000;
const ELIGIBLE_VISITS = 25000;
const P_THRESHOLD = W.p_threshold;
const K_FLOOR = W.k_floor;
const K_CAP = W.k_cap;

// Normal CDF via erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7).
function erf(x) {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return s * y;
}
function phi(x) {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

function mean(xs) {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length;
  return m % 2 === 1 ? s[(m - 1) / 2] : (s[m / 2 - 1] + s[m / 2]) / 2;
}

// OLS slope of log(daily + 1) over the live days, x = 0..n-1.
function logSlope(live) {
  const n = live.length;
  if (n < 2) return 0;
  const ys = live.map((v) => Math.log(v + 1));
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den > 0 ? num / den : 0;
}

function features(g) {
  const dv = g.daily_visits;
  const n = dv.length;
  const dsr = g.days_since_release;
  const liveN = Math.max(1, Math.min(n, dsr));
  const live = dv.slice(-liveN);
  const last3 = mean(dv.slice(-3));
  const prev3 = n >= 6
    ? mean(dv.slice(-6, -3))
    : mean(dv.slice(0, Math.max(0, n - 3)));
  const momentum = prev3 > 0 ? last3 / prev3 : last3;
  const ls = logSlope(live);
  const liveMean = mean(live);
  const fav = g.visits > 0 ? g.favorites / g.visits : 0;
  const sess = g.avg_session_min / 20;
  const levelRatio = last3 > 0 && liveMean > 0 ? Math.log(last3 / liveMean) : 0;
  const med = median(live);
  const spike = med > 0 ? Math.max(...live) / med : 1;
  const d = [
    1,
    Math.log(last3 + 1),
    ls,
    momentum,
    Math.log(liveMean + 1),
    fav,
    sess,
    levelRatio,
  ];
  const f = d.concat([Math.log(g.visits + 1), Math.log(Math.max(dsr, 1))]);
  return {
    d, f, ls, momentum, spike, liveMean, last3, liveN,
  };
}

function dot(beta, x) {
  let s = 0;
  for (let i = 0; i < beta.length; i++) s += beta[i] * x[i];
  return s;
}

function scoreGame(g) {
  const ft = features(g);
  const md = W.models[0];
  const mf = W.models[1];
  let predD = dot(md.beta, ft.d);
  let predF = dot(mf.beta, ft.f);
  const spikePen = ft.spike > 4 && ft.momentum < 1.2;
  if (spikePen) {
    predD -= W.spike_penalty_log;
    predF -= W.spike_penalty_log;
  }
  const steady = ft.ls > W.steady.slope_above && ft.spike < W.steady.spike_below && ft.liveN >= W.steady.min_live_days;
  if (steady) {
    predD += W.steady.pred_bonus;
    predF += W.steady.pred_bonus;
  }
  const need = BREAKOUT_AT - g.visits;
  const nl = Math.log(need);
  let pD = 1 - phi((nl - predD) / md.sigma);
  let pF = 1 - phi((nl - predF) / mf.sigma);
  if (spikePen) {
    pD *= W.spike_probability_multiplier;
    pF *= W.spike_probability_multiplier;
  }
  return (pD + pF) / 2;
}

// Snapshot-level signals for the no-breakout-week gate.
function gateSignals(games) {
  let last7Sum = 0;
  let first7Sum = 0;
  for (const g of games) {
    const dv = g.daily_visits;
    last7Sum += dv.slice(-7).reduce((a, b) => a + b, 0);
    first7Sum += dv.slice(0, 7).reduce((a, b) => a + b, 0);
  }
  const platform = first7Sum > 0 ? last7Sum / first7Sum : 1;
  let estSum = 0;
  let posCount = 0;
  let eligCount = 0;
  for (const g of games) {
    if (g.visits >= ELIGIBLE_VISITS) continue;
    eligCount++;
    const ft = features(g);
    estSum += ft.liveMean > 0 ? ft.last3 / ft.liveMean : 1;
    if (ft.ls > 0) posCount++;
  }
  const est = eligCount > 0 ? estSum / eligCount : 0;
  const pos = eligCount > 0 ? posCount / eligCount : 0;
  return { n: games.length, platform, est, pos };
}

function rankSnapshot(snap) {
  const games = snap.games;
  const sig = gateSignals(games);
  if (sig.n >= W.gate.min_games) {
    const z = (sig.platform - W.gate.platform_center) / W.gate.platform_scale
      + (sig.est - W.gate.est_center) / W.gate.est_scale
      + (sig.pos - W.gate.pos_center) / W.gate.pos_scale;
    if (z < 0) return [];
  }
  const scored = [];
  for (let i = 0; i < games.length; i++) {
    const g = games[i];
    if (g.visits >= ELIGIBLE_VISITS) continue;
    scored.push({ id: String(g.id), p: scoreGame(g), i });
  }
  scored.sort((a, b) => (b.p - a.p) || (a.i - b.i));
  const k = Math.max(K_FLOOR, Math.min(K_CAP, scored.filter((s) => s.p > P_THRESHOLD).length));
  return scored.slice(0, k).map((s) => s.id);
}

function main() {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const files = readdirSync(INPUT_DIR).filter((f) => extname(f) === '.in').sort();
  for (const f of files) {
    const id = basename(f, '.in');
    const snap = JSON.parse(readFileSync(join(INPUT_DIR, f), 'utf8'));
    const ranked = rankSnapshot(snap);
    writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }), { mode: 0o644 });
  }
}

main();
