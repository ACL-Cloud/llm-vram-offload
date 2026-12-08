// Calculator state <-> URL hash. Pure functions, tested in tests/calc.test.js.

export const DEFAULT_STATE = {
  model: 'gpt-oss-120b',
  gpu: 'rtx4090',
  vram: 24,
  gpus: 1,
  gpubw: 1008,
  ram: 64,
  ramtype: 'ddr5-2ch',
  reserve: 2,
  disk: 500,
  disktype: 'nvme',
  ctx: 32768,
  kv: 'q8_0',
  // custom model
  cp: 70,
  ca: 0,
  cq: 'Q4_K_M',
  cl: 80,
  ce: 0,
  cu: 0,
  ckh: 8,
  chd: 128,
};

const SHORT = {
  model: 'm', gpu: 'g', vram: 'v', gpus: 'n', gpubw: 'b', ram: 'r', ramtype: 'rt', reserve: 'os',
  disk: 'd', disktype: 'dt', ctx: 'c', kv: 'k', cp: 'cp', ca: 'ca', cq: 'cq', cl: 'cl', ce: 'ce',
  cu: 'cu', ckh: 'kh', chd: 'hd',
};
const LONG = Object.fromEntries(Object.entries(SHORT).map(([k, v]) => [v, k]));
const NUMERIC = new Set(['vram', 'gpus', 'gpubw', 'ram', 'reserve', 'disk', 'ctx', 'cp', 'ca', 'cl', 'ce', 'cu', 'ckh', 'chd']);
const CUSTOM_KEYS = ['cp', 'ca', 'cq', 'cl', 'ce', 'cu', 'ckh', 'chd'];

/** Only values that differ from the defaults go into the hash. */
export function encodeState(state) {
  const p = new URLSearchParams();
  for (const [k, short] of Object.entries(SHORT)) {
    if (CUSTOM_KEYS.includes(k) && state.model !== 'custom') continue;
    const v = state[k];
    if (v === undefined || v === null || v === DEFAULT_STATE[k]) continue;
    p.set(short, String(v));
  }
  return p.toString();
}

export function decodeState(hash) {
  const s = { ...DEFAULT_STATE };
  const p = new URLSearchParams(String(hash || '').replace(/^#/, ''));
  for (const [short, raw] of p) {
    const k = LONG[short];
    if (!k) continue;
    if (NUMERIC.has(k)) {
      const n = Number(raw);
      if (Number.isFinite(n) && n >= 0 && n < 1e7) s[k] = n;
    } else if (/^[\w.:-]{1,64}$/.test(raw)) {
      s[k] = raw;
    }
  }
  return s;
}
