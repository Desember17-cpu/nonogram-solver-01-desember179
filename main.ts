// Row Placement Search — nonogram solver, written from scratch in this session.
// Concept: exact line solver (DP over block placements) to a fixed point, then
// DFS branching on WHOLE lines: pick the line with the fewest consistent
// placements (>= 2) and try each placement as a full-line assignment, ordered
// by "most constraining on the cross lines". When no line can be enumerated
// (fewest placements still too many), full probing runs as a fallback
// propagator only: each unknown cell tried both ways, a value that
// contradicts is ruled out, cells both trials agree on are forced. Variant A
// branches on rows, variant B (BRANCH_COLS = true) branches on columns
// (transposed strategy). The decision mechanism is whole-line branching;
// probing only settles cells, it never picks a branch.
// Propagation is queue-based (only lines touching a changed cell are
// re-analysed) and all DP tables reuse scratch buffers.
// Fully deterministic: fixed iteration order, node budget (never wall clock),
// no randomness, no network, no dependencies. Node 22 erasable syntax only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const BRANCH_COLS = true; // false = variant A (rows), true = variant B (columns)
const COUNT_CAP = 512; // placement counts above this are reported as "big"
const ENUM_CAP = 128; // only branch on a line when it has at most this many placements
const MAX_PROBE_PASSES = 3; // probe passes per stuck-node call
const PROBE_CALL_CAP = 20000; // max analyse work spent probing in one settle call
const UNKNOWN = -1;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

interface Budget {
  n: number;
  max: number;
}

// Reusable DP scratch, sized to the largest line of the current puzzle.
interface Scratch {
  F: Uint8Array;
  B: Uint8Array;
  C: Uint16Array;
  zeroPref: Int32Array;
  forced: Int8Array;
}

function makeScratch(maxN: number, maxK: number): Scratch {
  const size = (maxN + 1) * (maxK + 1);
  return {
    F: new Uint8Array(size),
    B: new Uint8Array(size),
    C: new Uint16Array(size),
    zeroPref: new Int32Array(maxN + 1),
    forced: new Int8Array(maxN),
  };
}

// Exact analysis of one line: consistency, placement count (capped), forced cells.
// cells: Int8Array length n, -1 unknown / 0 empty / 1 filled.
// mode 'count': only the placement count is computed (cheaper).
// mode 'full': count + forced cells.
function lineAnalyze(
  n: number,
  clues: number[],
  cells: Int8Array,
  cap: number,
  sc: Scratch,
  mode: string,
): { ok: boolean; count: number; forced: Int8Array } {
  const k = clues.length;
  const W = k + 1;
  const F = sc.F;
  const B = sc.B;
  const C = sc.C;
  const zeroPref = sc.zeroPref;
  const forced = sc.forced;
  for (let i = 0; i < n; i++) forced[i] = -1;
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i] + (cells[i] === 0 ? 1 : 0);
  const blockOk = (s: number, L: number): boolean => zeroPref[s + L] - zeroPref[s] === 0;

  // Placement count (capped at cap+1).
  const cap1 = cap + 1;
  for (let i = 0; i <= n; i++) C[i * W] = 0;
  C[0] = 1;
  for (let j = 1; j <= k; j++) C[j] = 0;
  for (let i = 1; i <= n; i++) C[i * W] = cells[i - 1] !== 1 ? C[(i - 1) * W] : 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let c = cells[i - 1] !== 1 ? C[(i - 1) * W + j] : 0;
      const L = clues[j - 1];
      if (i >= L && blockOk(i - L, L)) {
        if (i - L === 0) {
          if (j === 1) c += 1;
        } else if (cells[i - L - 1] !== 1) c += C[(i - L - 1) * W + (j - 1)];
      }
      C[i * W + j] = c > cap1 ? cap1 : c;
    }
  }
  const count = C[n * W + k];
  if (count === 0) return { ok: false, count: 0, forced };
  if (mode === 'count') return { ok: true, count, forced };

  // Forward feasibility: F[i][j] = first j blocks fit in the first i cells.
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) F[i * W + j] = 0;
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * W] = cells[i - 1] !== 1 && F[(i - 1) * W] ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (cells[i - 1] !== 1 && F[(i - 1) * W + j]) v = 1;
      else {
        const L = clues[j - 1];
        if (i >= L && blockOk(i - L, L)) {
          if (i - L === 0) {
            if (j === 1) v = 1;
          } else if (cells[i - L - 1] !== 1 && F[(i - L - 1) * W + (j - 1)]) v = 1;
        }
      }
      F[i * W + j] = v;
    }
  }
  // Backward feasibility: B[i][j] = blocks j.. fit in cells [i, n).
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) B[i * W + j] = 0;
  B[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * W + k] = cells[i] !== 1 && B[(i + 1) * W + k] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== 1 && B[(i + 1) * W + j]) v = 1;
      else {
        const L = clues[j];
        if (i + L <= n && blockOk(i, L)) {
          if (i + L === n) {
            if (j === k - 1) v = 1;
          } else if (cells[i + L] !== 1 && B[(i + L + 1) * W + (j + 1)]) v = 1;
        }
      }
      B[i * W + j] = v;
    }
  }
  if (F[n * W + k] !== 1) return { ok: false, count: 0, forced };

  const possF = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (!blockOk(s, L)) continue;
      const pre = s === 0 ? j === 0 : cells[s - 1] !== 1 && F[(s - 1) * W + j] === 1;
      if (!pre) continue;
      const suf = s + L === n ? j === k - 1 : cells[s + L] !== 1 && B[(s + L + 1) * W + (j + 1)] === 1;
      if (!suf) continue;
      for (let p = s; p < s + L; p++) possF[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    if (cells[p] === 1) continue;
    let pe = 0;
    for (let j = 0; j <= k; j++) {
      if (F[p * W + j] === 1 && B[(p + 1) * W + j] === 1) {
        pe = 1;
        break;
      }
    }
    if (possF[p] === 1 && pe === 0) forced[p] = 1;
    else if (possF[p] === 0 && pe === 1) forced[p] = 0;
    else if (possF[p] === 0 && pe === 0) return { ok: false, count: 0, forced };
  }
  return { ok: true, count, forced };
}

// Enumerate every placement of one line consistent with its known cells.
// Caller guarantees the count is small (<= ENUM_CAP).
function enumPlacements(n: number, clues: number[], cells: Int8Array): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const k = clues.length;
  const rec = (j: number, pos: number): void => {
    if (j > 0 && pos > 0 && cells[pos - 1] === 1) return; // separator cell must be empty
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === 1) return;
      out.push(Int8Array.from(cur));
      return;
    }
    const L = clues[j];
    let rest = 0;
    for (let t = j; t < k; t++) rest += clues[t];
    rest += k - j - 1;
    for (let s = pos; s + L <= n; s++) {
      if (s + rest > n) break;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === 1) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      let blok = true;
      for (let i = s; i < s + L; i++) {
        if (cells[i] === 0) {
          blok = false;
          break;
        }
      }
      if (!blok) continue;
      for (let i = s; i < s + L; i++) cur[i] = 1;
      rec(j + 1, s + L + 1);
      for (let i = s; i < s + L; i++) cur[i] = 0;
    }
  };
  rec(0, 0);
  return out;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const first = lines[0].trim().split(/\s+/).map(Number);
  const w = first[0];
  const h = first[1];
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

function isComplete(g: Int8Array): boolean {
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return false;
  return true;
}

function determinedCount(g: Int8Array): number {
  let c = 0;
  for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) c++;
  return c;
}

interface SolverState {
  puz: Puzzle;
  work: Budget;
  best: Int8Array;
  bestN: number;
  sc: Scratch;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  probeWork: number;
  probeCap: number;
}

function trackBest(st: SolverState, g: Int8Array): void {
  const n = determinedCount(g);
  if (n > st.bestN) {
    st.bestN = n;
    st.best.set(g);
  }
}

function freshDirty(puz: Puzzle): { r: Uint8Array; c: Uint8Array } {
  return { r: new Uint8Array(puz.h).fill(1), c: new Uint8Array(puz.w).fill(1) };
}

// Queue-based propagation: only lines touching a changed cell are re-analysed.
// Returns 'done' | 'ok' | 'bad'.
function propagate(st: SolverState, g: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): string {
  const puz = st.puz;
  const sc = st.sc;
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let y = 0; y < puz.h; y++) {
      if (dirtyR[y] !== 1) continue;
      dirtyR[y] = 0;
      for (let x = 0; x < puz.w; x++) st.rowBuf[x] = g[y * puz.w + x];
      const r = lineAnalyze(puz.w, puz.rows[y], st.rowBuf, COUNT_CAP, sc, 'full');
      st.work.n++;
      if (!r.ok) return 'bad';
      for (let x = 0; x < puz.w; x++) {
        if (r.forced[x] !== -1 && g[y * puz.w + x] === UNKNOWN) {
          g[y * puz.w + x] = r.forced[x];
          dirtyC[x] = 1;
          anyDirty = true;
        }
      }
    }
    for (let x = 0; x < puz.w; x++) {
      if (dirtyC[x] !== 1) continue;
      dirtyC[x] = 0;
      for (let y = 0; y < puz.h; y++) st.colBuf[y] = g[y * puz.w + x];
      const r = lineAnalyze(puz.h, puz.cols[x], st.colBuf, COUNT_CAP, sc, 'full');
      st.work.n++;
      if (!r.ok) return 'bad';
      for (let y = 0; y < puz.h; y++) {
        if (r.forced[y] !== -1 && g[y * puz.w + x] === UNKNOWN) {
          g[y * puz.w + x] = r.forced[y];
          dirtyR[y] = 1;
          anyDirty = true;
        }
      }
    }
  }
  return isComplete(g) ? 'done' : 'ok';
}

// One trial: set cell to value on a copy, propagate from its row+column.
// Returns the propagated copy and its status.
function trial(st: SolverState, g: Int8Array, cell: number, value: number): {
  status: string;
  grid: Int8Array;
} {
  const puz = st.puz;
  const g2 = Int8Array.from(g);
  g2[cell] = value;
  const d = freshDirty(puz);
  for (let y = 0; y < puz.h; y++) d.r[y] = 0;
  for (let x = 0; x < puz.w; x++) d.c[x] = 0;
  d.r[(cell / puz.w) | 0] = 1;
  d.c[cell % puz.w] = 1;
  const s = propagate(st, g2, d.r, d.c);
  return { status: s, grid: g2 };
}

// Copy newly determined cells from src into g; report dirty rows/cols of changes.
function absorb(st: SolverState, g: Int8Array, src: Int8Array): { r: Uint8Array; c: Uint8Array; changed: boolean } {
  const puz = st.puz;
  const d = freshDirty(puz);
  for (let y = 0; y < puz.h; y++) d.r[y] = 0;
  for (let x = 0; x < puz.w; x++) d.c[x] = 0;
  let changed = false;
  for (let i = 0; i < g.length; i++) {
    if (g[i] === UNKNOWN && src[i] !== UNKNOWN) {
      g[i] = src[i];
      d.r[(i / puz.w) | 0] = 1;
      d.c[i % puz.w] = 1;
      changed = true;
    }
  }
  return { r: d.r, c: d.c, changed };
}

// Settle a grid: propagate, then bounded probe passes. Probing never branches:
// it only writes cells forced by contradiction or by agreement of both trials.
// Probe work is capped per call and per instance, so an unproductive probe
// can never eat the search budget. Returns 'done' | 'ok' | 'bad'.
function settle(st: SolverState, g: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): string {
  const s = propagate(st, g, dirtyR, dirtyC);
  if (s !== 'ok') return s;
  const pr = probePasses(st, g);
  if (pr.status === 'done') return 'done';
  if (pr.status === 'bad') return 'bad';
  return isComplete(g) ? 'done' : 'ok';
}

// Probe passes over the whole grid, bounded by a work cap.
// Probing never branches: it only writes cells forced by contradiction or by
// agreement of both trials. Returns { status: 'done' | 'ok' | 'bad', moved }.
function probePasses(st: SolverState, g: Int8Array): { status: string; moved: boolean } {
  const puz = st.puz;
  const startWork = st.work.n;
  let anyMoved = false;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    let moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== UNKNOWN) continue;
      if (st.work.n > st.work.max) return { status: 'ok', moved: anyMoved };
      if (st.work.n - startWork > PROBE_CALL_CAP) return { status: 'ok', moved: anyMoved };
      if (st.probeWork > st.probeCap) return { status: 'ok', moved: anyMoved };
      const wBefore = st.work.n;
      const a = trial(st, g, cell, 1);
      if (a.status === 'done') {
        g.set(a.grid);
        st.probeWork += st.work.n - wBefore;
        return { status: 'done', moved: true };
      }
      const b = trial(st, g, cell, 0);
      if (b.status === 'done') {
        g.set(b.grid);
        st.probeWork += st.work.n - wBefore;
        return { status: 'done', moved: true };
      }
      st.probeWork += st.work.n - wBefore;
      if (a.status === 'bad' && b.status === 'bad') return { status: 'bad', moved: anyMoved };
      if (a.status === 'bad') {
        const ab = absorb(st, g, b.grid);
        if (ab.changed) {
          moved = true;
          anyMoved = true;
          const s2 = propagate(st, g, ab.r, ab.c);
          if (s2 !== 'ok') return { status: s2, moved: true };
        }
      } else if (b.status === 'bad') {
        const ab = absorb(st, g, a.grid);
        if (ab.changed) {
          moved = true;
          anyMoved = true;
          const s2 = propagate(st, g, ab.r, ab.c);
          if (s2 !== 'ok') return { status: s2, moved: true };
        }
      } else {
        // Agreement: cells both trials settle the same way are forced.
        let changed = false;
        const d = freshDirty(puz);
        for (let y = 0; y < puz.h; y++) d.r[y] = 0;
        for (let x = 0; x < puz.w; x++) d.c[x] = 0;
        for (let i = 0; i < g.length; i++) {
          if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            g[i] = a.grid[i];
            d.r[(i / puz.w) | 0] = 1;
            d.c[i % puz.w] = 1;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          anyMoved = true;
          const s2 = propagate(st, g, d.r, d.c);
          if (s2 !== 'ok') return { status: s2, moved: true };
        }
      }
    }
    if (!moved) break;
    if (isComplete(g)) return { status: 'done', moved: true };
  }
  return { status: isComplete(g) ? 'done' : 'ok', moved: anyMoved };
}

// Cross-line placement counts (count-only), used to score placements by
// "most constraining on the cross lines".
function crossCounts(st: SolverState, g: Int8Array, branchIsRow: boolean): number[] {
  const puz = st.puz;
  const out: number[] = [];
  if (branchIsRow) {
    for (let x = 0; x < puz.w; x++) {
      for (let y = 0; y < puz.h; y++) st.colBuf[y] = g[y * puz.w + x];
      const r = lineAnalyze(puz.h, puz.cols[x], st.colBuf, COUNT_CAP, st.sc, 'count');
      st.work.n++;
      out.push(r.ok ? r.count : 0);
    }
  } else {
    for (let y = 0; y < puz.h; y++) {
      for (let x = 0; x < puz.w; x++) st.rowBuf[x] = g[y * puz.w + x];
      const r = lineAnalyze(puz.w, puz.rows[y], st.rowBuf, COUNT_CAP, st.sc, 'count');
      st.work.n++;
      out.push(r.ok ? r.count : 0);
    }
  }
  return out;
}

function tightness(c: number): number {
  if (c <= 0) return 0;
  if (c <= 2) return 4;
  if (c <= 8) return 2;
  if (c <= 32) return 1;
  return 0;
}

function placementScore(pl: Int8Array, cross: number[]): number {
  let s = 0;
  for (let i = 0; i < pl.length; i++) s += (pl[i] === 1 ? 2 : 1) * tightness(cross[i]);
  return s;
}

function placementKey(pl: Int8Array): string {
  let s = '';
  for (let i = 0; i < pl.length; i++) s += pl[i] === 1 ? '1' : '0';
  return s;
}

function dfs(st: SolverState, g: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): Int8Array | null {
  const puz = st.puz;
  const stt = settle(st, g, dirtyR, dirtyC);
  if (stt === 'bad') return null;
  if (stt === 'done') return g;
  if (st.work.n > st.work.max) return null;
  trackBest(st, g);

  const branchIsRow = !BRANCH_COLS;
  const lineCount = branchIsRow ? puz.h : puz.w;
  const lineLen = branchIsRow ? puz.w : puz.h;
  const buf = new Int8Array(lineLen);
  let bestIdx = -1;
  let bestCount = Infinity;
  for (let li = 0; li < lineCount; li++) {
    let hasUnknown = false;
    for (let i = 0; i < lineLen; i++) {
      const v = branchIsRow ? g[li * puz.w + i] : g[i * puz.w + li];
      buf[i] = v;
      if (v === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    const clues = branchIsRow ? puz.rows[li] : puz.cols[li];
    const r = lineAnalyze(lineLen, clues, buf, COUNT_CAP, st.sc, 'count');
    st.work.n++;
    if (!r.ok) return null;
    if (r.count < bestCount) {
      bestCount = r.count;
      bestIdx = li;
    }
  }
  if (bestIdx === -1) return g;
  const clues = branchIsRow ? puz.rows[bestIdx] : puz.cols[bestIdx];
  for (let i = 0; i < lineLen; i++) {
    buf[i] = branchIsRow ? g[bestIdx * puz.w + i] : g[i * puz.w + bestIdx];
  }

  if (bestCount <= ENUM_CAP) {
    const placements = enumPlacements(lineLen, clues, buf);
    if (placements.length === 0) return null;
    const cross = crossCounts(st, g, branchIsRow);
    const scored = placements.map((pl) => ({ pl, score: placementScore(pl, cross), key: placementKey(pl) }));
    scored.sort((a, b) => b.score - a.score || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
    for (const s of scored) {
      const g2 = Int8Array.from(g);
      for (let i = 0; i < lineLen; i++) {
        if (branchIsRow) g2[bestIdx * puz.w + i] = s.pl[i];
        else g2[i * puz.w + bestIdx] = s.pl[i];
      }
      const d = freshDirty(puz);
      if (branchIsRow) {
        for (let x = 0; x < puz.w; x++) d.c[x] = 0;
        d.r[bestIdx] = 1;
        for (let i = 0; i < lineLen; i++) d.c[i] = 1;
      } else {
        for (let y = 0; y < puz.h; y++) d.r[y] = 0;
        d.c[bestIdx] = 1;
        for (let i = 0; i < lineLen; i++) d.r[i] = 1;
      }
      const r = dfs(st, g2, d.r, d.c);
      if (r !== null) return r;
      if (st.work.n > st.work.max) return null;
    }
    return null;
  }

  // Whole-line branching is stuck (too many placements): probing already ran
  // inside settle, so fall back to branching on one cell of the stuck line.
  if (st.work.n > st.work.max) return null;
  // Cell fallback on the first unknown cell of the stuck line.
  let firstUnknown = -1;
  for (let i = 0; i < lineLen; i++) {
    if (buf[i] === UNKNOWN) {
      firstUnknown = i;
      break;
    }
  }
  if (firstUnknown === -1) return null;
  for (const v of [1, 0]) {
    const g2 = Int8Array.from(g);
    if (branchIsRow) g2[bestIdx * puz.w + firstUnknown] = v;
    else g2[firstUnknown * puz.w + bestIdx] = v;
    const d = freshDirty(puz);
    if (branchIsRow) {
      for (let x = 0; x < puz.w; x++) d.c[x] = 0;
      d.r[bestIdx] = 1;
      d.c[firstUnknown] = 1;
    } else {
      for (let y = 0; y < puz.h; y++) d.r[y] = 0;
      d.c[bestIdx] = 1;
      d.r[firstUnknown] = 1;
    }
    const r = dfs(st, g2, d.r, d.c);
    if (r !== null) return r;
    if (st.work.n > st.work.max) return null;
  }
  return null;
}

function budgetFor(cells: number): number {
  if (cells <= 900) return 8000;
  if (cells <= 2500) return 150000;
  return 60000;
}

function solveOne(puz: Puzzle): { grid: Int8Array; solved: boolean; work: number; det: number; probe: number } {
  const g = new Int8Array(puz.w * puz.h).fill(UNKNOWN);
  const maxBudget = budgetFor(puz.w * puz.h);
  const work: Budget = { n: 0, max: maxBudget };
  let maxK = 0;
  for (const r of puz.rows) maxK = Math.max(maxK, r.length);
  for (const c of puz.cols) maxK = Math.max(maxK, c.length);
  const st: SolverState = {
    puz,
    work,
    best: Int8Array.from(g),
    bestN: 0,
    sc: makeScratch(Math.max(puz.w, puz.h), maxK),
    rowBuf: new Int8Array(puz.w),
    colBuf: new Int8Array(puz.h),
    probeWork: 0,
    probeCap: Math.min(120000, (maxBudget * 4) / 5),
  };
  const d = freshDirty(puz);
  const r = dfs(st, g, d.r, d.c);
  if (r !== null) return { grid: r, solved: true, work: work.n, det: puz.w * puz.h, probe: st.probeWork };
  return { grid: st.best, solved: false, work: work.n, det: st.bestN, probe: st.probeWork };
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const puz = parsePuzzle(text);
    const res = solveOne(puz);
    const lines: string[] = [];
    for (let y = 0; y < puz.h; y++) {
      let s = '';
      for (let x = 0; x < puz.w; x++) s += res.grid[y * puz.w + x] === 1 ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
    // eslint-disable-next-line no-console
    console.log(id + ' ' + puz.w + 'x' + puz.h + ' solved=' + res.solved + ' det=' + res.det + '/' + puz.w * puz.h + ' work=' + res.work + ' probe=' + res.probe);
  }
}

main();
