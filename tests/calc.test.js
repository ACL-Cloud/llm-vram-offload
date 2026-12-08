// node --test: the JS calculation, URL state and translations.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  plan, customSpec, kvBytes, llamaArgs, otEquivalent, ollamaNumGpu, ollamaModelfile,
  linuxSwapCommands, windowsPagefilePs, shellJoin, GIB,
} from '../src/calc.js';
import { encodeState, decodeState, DEFAULT_STATE } from '../src/state.js';
import { STRINGS, t } from '../src/i18n.js';

const root = new URL('../', import.meta.url);
const HW = JSON.parse(readFileSync(new URL('data/hardware.json', root)));
const CAT = JSON.parse(readFileSync(new URL('data/models.json', root)));
const VEC = JSON.parse(readFileSync(new URL('tests/vectors.json', root))).vectors;
const byId = (id) => CAT.models.find((m) => m.id === id);
const hw0 = { gpus: 1, vram_gib: 24, gpu_gbs: 1000, ram_gib: 64, ram_gbs: 80, disk_free_gib: 500, disk: 'nvme', ctx: 8192, kv_type: 'f16' };

function close(got, want, path) {
  if (want === null || typeof want !== 'object') {
    if (typeof want === 'number') {
      assert.ok(Math.abs(got - want) <= Math.max(1e-6, Math.abs(want) * 1e-9), `${path}: ${got} != ${want}`);
    } else {
      assert.equal(got, want, path);
    }
    return;
  }
  assert.equal(typeof got, 'object', path);
  assert.deepEqual(Object.keys(got).sort(), Object.keys(want).sort(), path);
  for (const k of Object.keys(want)) close(got[k], want[k], `${path}.${k}`);
}

test('shared vectors (same file as the Python tests)', () => {
  assert.ok(VEC.length >= 15);
  for (const v of VEC) {
    const spec = v.model.id ? byId(v.model.id) : customSpec(HW, v.model.custom);
    const r = plan(HW, spec, v.hw);
    const got = {
      weights_bytes: r.weights_bytes, kv_bytes: r.kv_bytes, compute_bytes: r.compute_bytes,
      vram_usable_bytes: r.vram_usable_bytes, best: r.best, swap_suggest_gib: r.swap_suggest_gib,
      disk_ok: r.disk_ok, warnings: r.warnings, dense: r.dense, moe: r.moe,
      llama_args: llamaArgs(HW, spec, r, v.hw, 'model.gguf'), ot: otEquivalent(spec, r),
      ollama_num_gpu: ollamaNumGpu(spec, r),
    };
    close(got, v.expect, v.name);
  }
});

test('KV cache: known value and sliding-window cap', () => {
  assert.equal(kvBytes(HW, byId('qwen3-32b'), 32768, 'f16', 512), 8 * GIB);
  assert.equal(kvBytes(HW, byId('qwen3-32b'), 32768, 'q8_0', 512), 8 * GIB * 1.0625 / 2);
  const g = byId('gpt-oss-120b');
  assert.equal(kvBytes(HW, g, 16384, 'f16', 512) - kvBytes(HW, g, 8192, 'f16', 512), 18 * 1024 * 2 * 8192);
  // MLA stores the 576-wide latent only (no V cache)
  const d = byId('deepseek-r1-671b');
  assert.equal(kvBytes(HW, d, 1024, 'f16', 512), 61 * 576 * 1024 * 2);
});

test('more VRAM or RAM never makes it slower', () => {
  for (const m of CAT.models) {
    let last = 0;
    for (const vram of [0, 8, 12, 16, 24, 32, 48, 96]) {
      const r = plan(HW, m, { ...hw0, vram_gib: vram });
      const x = r[r.best].tps_low;
      assert.ok(x + 1e-9 >= last, `${m.id} ${vram}`);
      last = x;
    }
    last = 0;
    for (const ram of [8, 16, 32, 64, 128, 256, 512]) {
      const r = plan(HW, m, { ...hw0, ram_gib: ram });
      const x = r[r.best].tps_low;
      assert.ok(x + 1e-9 >= last, `${m.id} ${ram}`);
      last = x;
    }
  }
});

test('placement never exceeds usable VRAM', () => {
  for (const m of CAT.models) {
    for (const vram of [6, 12, 24, 80]) {
      const r = plan(HW, m, { ...hw0, vram_gib: vram, ctx: 65536 });
      for (const p of [r.dense, r.moe]) {
        if (!p) continue;
        assert.ok(p.gpu_weight_bytes + p.gpu_kv_bytes <= r.vram_usable_bytes + 1, `${m.id} ${vram}`);
      }
    }
  }
});

test('MoE expert offload beats whole-layer split for gpt-oss 120B on 24 GiB', () => {
  const m = byId('gpt-oss-120b');
  const r = plan(HW, m, { ...hw0, ctx: 32768, kv_type: 'q8_0' });
  assert.equal(r.best, 'moe');
  assert.ok(r.moe.tps_low > 1.5 * r.dense.tps_low);
  const a = llamaArgs(HW, m, r, hw0, 'x.gguf');
  assert.deepEqual(a.slice(0, 7), ['llama-server', '-m', 'x.gguf', '-c', '8192', '-ngl', 'all']);
  assert.ok(a.includes('--n-cpu-moe'));
  assert.match(otEquivalent(m, r), /^blk\\\.\(0\|1\|/);
});

test('no GPU: everything on CPU, Ollama num_gpu 0', () => {
  const m = byId('llama3.2-3b');
  const h = { ...hw0, gpus: 0, vram_gib: 0 };
  const r = plan(HW, m, h);
  assert.equal(r.moe, null);
  assert.equal(r.dense.ngl, 0);
  assert.equal(ollamaNumGpu(m, r), 0);
  assert.ok(llamaArgs(HW, m, r, h).join(' ').includes('-ngl 0'));
});

test('full offload prints -ngl all and num_gpu 999', () => {
  const m = byId('qwen3-8b');
  const r = plan(HW, m, hw0);
  assert.equal(r.dense.full_gpu, true);
  assert.equal(ollamaNumGpu(m, r), 999);
  assert.match(ollamaModelfile(HW, m, r, hw0), /^FROM qwen3:8b\nPARAMETER num_ctx 8192\nPARAMETER num_gpu 999\n$/);
});

test('disk paging, swap size and a too small disk', () => {
  const m = byId('deepseek-r1-70b');
  const r = plan(HW, m, { ...hw0, vram_gib: 8, ram_gib: 16, disk_free_gib: 5 });
  assert.ok(r.warnings.includes('disk_paging'));
  assert.ok(r.warnings.includes('disk_too_small'));
  assert.equal(r.disk_ok, false);
  const p = r[r.best];
  assert.equal(r.swap_suggest_gib, Math.ceil((p.overflow_bytes * 1.1) / GIB));
  assert.ok(p.tps_low < 0.5);
});

test('bad inputs throw', () => {
  assert.throws(() => plan(HW, byId('qwen3-8b'), { ...hw0, kv_type: 'q5' }));
  assert.throws(() => plan(HW, byId('qwen3-8b'), { ...hw0, gpu_gbs: 0 }));
  assert.throws(() => customSpec(HW, { paramsB: 7, quant: 'Q9' }));
});

test('commands', () => {
  const lines = linuxSwapCommands(32);
  assert.match(lines[0], /^sudo fallocate -l 32G \/swapfile/);
  assert.ok(lines.includes('sudo mkswap /swapfile'));
  assert.ok(lines.some((l) => l.includes('/etc/fstab')));
  assert.match(windowsPagefilePs(16), /InitialSize=\[uint32\]16384/);
  assert.equal(shellJoin(['a', 'b c', "it's"]), "a 'b c' 'it'\\''s'");
});

test('URL state round trip, defaults stay out of the hash', () => {
  assert.equal(encodeState(DEFAULT_STATE), '');
  const s = { ...DEFAULT_STATE, model: 'custom', cp: 123, gpu: 'none', kv: 'f16', ctx: 4096 };
  const enc = encodeState(s);
  assert.deepEqual(decodeState(`#${enc}`), s);
  // custom fields are dropped when a catalogue model is chosen
  assert.ok(!encodeState({ ...DEFAULT_STATE, cp: 5 }).includes('cp'));
  // garbage is ignored
  const bad = decodeState('#m=<script>&v=-3&r=abc&zz=1');
  assert.equal(bad.model, DEFAULT_STATE.model);
  assert.equal(bad.vram, DEFAULT_STATE.vram);
  assert.equal(bad.ram, DEFAULT_STATE.ram);
});

test('translations: same keys and placeholders in every language', () => {
  const en = STRINGS.en;
  for (const [lang, dict] of Object.entries(STRINGS)) {
    assert.deepEqual(Object.keys(dict).sort(), Object.keys(en).sort(), lang);
    for (const k of Object.keys(en)) {
      const ph = (s) => (s.match(/\{\w+\}/g) || []).sort().join();
      assert.equal(ph(dict[k]), ph(en[k]), `${lang}.${k}`);
    }
  }
  assert.equal(t('fr', 'speed_line', { lo: 1, hi: 2 }), '1 à 2 tokens/s');
});

test('catalogue: every model has the fields the calculator uses', () => {
  assert.match(CAT.updated, /^\d{4}-\d{2}-\d{2}$/);
  for (const m of CAT.models) {
    for (const k of ['id', 'name', 'ollama', 'n_layer', 'n_embd', 'n_vocab', 'bytes', 'kv', 'file_bytes']) {
      assert.ok(m[k] !== undefined, `${m.id}.${k}`);
    }
    assert.equal(!!m.moe, m.bytes.experts > 0, m.id);
  }
});
