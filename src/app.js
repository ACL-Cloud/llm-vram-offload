// Web calculator: wires the form in index.html to src/calc.js.
import {
  GIB, plan, customSpec, llamaArgs, otEquivalent, ollamaNumGpu, ollamaModelfile,
  linuxSwapCommands, windowsPagefilePs,
} from './calc.js';
import { t as tr } from './i18n.js';
import { DEFAULT_STATE, encodeState, decodeState } from './state.js';

const lang = document.documentElement.lang === 'fr' ? 'fr' : 'en';
const t = (k, v) => tr(lang, k, v);
const $ = (id) => document.getElementById(id);
const nf1 = new Intl.NumberFormat(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf0 = new Intl.NumberFormat(lang, { maximumFractionDigits: 0 });
const gib = (b) => `${nf1.format(b / GIB)} ${lang === 'fr' ? 'Gio' : 'GiB'}`;
const tps = (x) => {
  const d = x >= 10 ? 0 : x >= 1 ? 1 : x >= 0.1 ? 2 : 3;
  return new Intl.NumberFormat(lang, { minimumFractionDigits: d, maximumFractionDigits: d }).format(x);
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

let HW;
let CAT;
let state;

const FIELDS = {
  model: 'f-model', gpu: 'f-gpu', vram: 'f-vram', gpus: 'f-gpus', gpubw: 'f-gpubw', ram: 'f-ram',
  ramtype: 'f-ramtype', reserve: 'f-reserve', disk: 'f-disk', disktype: 'f-disktype', ctx: 'f-ctx',
  cp: 'f-cp', ca: 'f-ca', cq: 'f-cq', cl: 'f-cl', ce: 'f-ce', cu: 'f-cu', ckh: 'f-ckh', chd: 'f-chd',
};
const NUMERIC = new Set(['vram', 'gpus', 'gpubw', 'ram', 'reserve', 'disk', 'ctx', 'cp', 'ca', 'cl', 'ce', 'cu', 'ckh', 'chd']);

function fillSelects() {
  const sel = $('f-model');
  const groups = [
    [t('model_group_moe'), CAT.models.filter((m) => m.moe)],
    [t('model_group_dense'), CAT.models.filter((m) => !m.moe)],
  ];
  sel.innerHTML = groups
    .map(([label, ms]) => `<optgroup label="${esc(label)}">${ms
      .map((m) => `<option value="${esc(m.id)}">${esc(m.name)} · ${nf1.format(m.file_bytes / 1e9)} GB</option>`)
      .join('')}</optgroup>`)
    .join('') + `<option value="custom">${esc(t('model_custom'))}</option>`;
  $('f-gpu').innerHTML = `<option value="none">${esc(t('gpu_none'))}</option>${HW.gpus
    .map((g) => `<option value="${esc(g.id)}">${esc(g.label)}</option>`).join('')}<option value="custom">${esc(t('gpu_custom'))}</option>`;
  $('f-ramtype').innerHTML = HW.ram_types
    .map((r) => `<option value="${esc(r.id)}">${esc(r.label)} · ${nf1.format(r.gbs)} GB/s</option>`).join('');
  $('f-cq').innerHTML = Object.keys(HW.quant_bpw)
    .map((q) => `<option value="${q}">${q} · ${nf1.format(HW.quant_bpw[q])} bpw</option>`).join('');
}

function writeForm() {
  for (const [k, id] of Object.entries(FIELDS)) {
    const el = $(id);
    if (el) el.value = String(state[k]);
  }
  for (const r of document.querySelectorAll('input[name="kv"]')) r.checked = r.value === state.kv;
  if (!CAT.models.some((m) => m.id === state.model) && state.model !== 'custom') state.model = DEFAULT_STATE.model;
  $('f-model').value = state.model;
  if (![...$('f-gpu').options].some((o) => o.value === state.gpu)) state.gpu = 'custom';
  $('f-gpu').value = state.gpu;
  if (!HW.ram_types.some((r) => r.id === state.ramtype)) state.ramtype = DEFAULT_STATE.ramtype;
  $('f-ramtype').value = state.ramtype;
  syncVisibility();
}

function readForm() {
  for (const [k, id] of Object.entries(FIELDS)) {
    const el = $(id);
    if (!el) continue;
    if (NUMERIC.has(k)) {
      const n = Number(el.value);
      state[k] = Number.isFinite(n) && el.value !== '' ? n : DEFAULT_STATE[k];
    } else {
      state[k] = el.value;
    }
  }
  const kv = document.querySelector('input[name="kv"]:checked');
  state.kv = kv ? kv.value : 'f16';
}

function syncVisibility() {
  $('custom-fields').hidden = state.model !== 'custom';
  const noGpu = state.gpu === 'none';
  for (const id of ['f-vram', 'f-gpus', 'f-gpubw']) $(id).disabled = noGpu;
  $('gpu-extra').classList.toggle('is-off', noGpu);
}

function currentSpec() {
  if (state.model !== 'custom') return CAT.models.find((m) => m.id === state.model);
  const moe = state.ce > 0 && state.cu > 0 && state.ca > 0;
  return customSpec(HW, {
    paramsB: Math.max(0.1, state.cp), quant: state.cq, nLayer: Math.max(1, Math.round(state.cl)),
    activeB: moe ? state.ca : null, experts: moe ? Math.round(state.ce) : 0, used: moe ? Math.round(state.cu) : 0,
    kvHeads: Math.max(1, Math.round(state.ckh)), headDim: Math.max(1, Math.round(state.chd)),
  });
}

function hwInput() {
  const noGpu = state.gpu === 'none';
  const rt = HW.ram_types.find((r) => r.id === state.ramtype) || HW.ram_types[0];
  return {
    gpus: noGpu ? 0 : Math.max(1, Math.round(state.gpus)),
    vram_gib: noGpu ? 0 : state.vram,
    gpu_gbs: noGpu ? 0 : Math.max(1, state.gpubw),
    ram_gib: state.ram,
    ram_gbs: rt.gbs,
    os_reserve_gib: state.reserve,
    disk_free_gib: state.disk,
    disk: state.disktype,
    ctx: state.ctx,
    kv_type: state.kv,
  };
}

// --- rendering ------------------------------------------------------------

function segBar(label, capacity, parts, extra = '') {
  const used = parts.reduce((a, p) => a + p.v, 0);
  const total = Math.max(capacity, used, 1);
  const free = Math.max(0, capacity - used);
  const all = [...parts, { k: 'free', name: t('seg_free'), v: free }].filter((p) => p.v > total * 0.0005);
  const aria = `${label}: ${all.map((p) => `${p.name} ${gib(p.v)}`).join(', ')}`;
  const blocks = all
    .map((p) => {
      const pct = (p.v / total) * 100;
      const txt = pct > 13 ? `<span>${esc(gib(p.v))}</span>` : '';
      return `<div class="seg seg-${p.k}" style="flex-basis:${pct.toFixed(3)}%" title="${esc(`${p.name}: ${gib(p.v)}`)}">${txt}</div>`;
    })
    .join('');
  return `<div class="bar-row">
    <div class="bar-head"><span class="bar-name">${esc(label)}</span><span class="bar-cap num">${esc(gib(used))} ${esc(t('of'))} ${esc(gib(capacity))}</span></div>
    <div class="bar" role="img" aria-label="${esc(aria)}">${blocks}</div>${extra}
  </div>`;
}

function render() {
  const spec = currentSpec();
  const hw = hwInput();
  let r;
  try {
    r = plan(HW, spec, hw);
  } catch (e) {
    $('verdict').textContent = String(e.message || e);
    return;
  }
  const p = r[r.best];
  const L = spec.n_layer;
  const B = spec.bytes;

  // model info
  const info = [
    spec.arch,
    `${nf1.format(spec.params_b)}B ${lang === 'fr' ? 'paramètres' : 'params'}${spec.moe ? `, ${nf1.format(spec.active_b)}B ${lang === 'fr' ? 'actifs' : 'active'}` : ''}`,
    spec.quant,
    `${nf1.format(spec.file_bytes / 1e9)} GB`,
    `${L} ${lang === 'fr' ? 'couches' : 'layers'}`,
  ];
  if (spec.moe) info.push(`${spec.moe.experts} experts, ${spec.moe.used} ${lang === 'fr' ? 'par token' : 'per token'}`);
  $('model-info').textContent = info.join(' · ');

  // verdict
  let verdict;
  let tone = 'ok';
  if (!r.disk_ok) { verdict = t('verdict_nodisk'); tone = 'bad'; }
  else if (p.overflow_bytes > 0) { verdict = t('verdict_disk'); tone = 'warn'; }
  else if (p.full_gpu) verdict = t('verdict_vram');
  else if (hw.gpus === 0 || p.gpu_layers === 0) verdict = t('verdict_cpu');
  else verdict = t('verdict_split');
  const v = $('verdict');
  v.textContent = verdict;
  v.dataset.tone = tone;
  $('speed').textContent = t('speed_line', { lo: tps(p.tps_low), hi: tps(p.tps_high) });

  let strat;
  if (hw.gpus === 0) strat = t('strategy_cpu', { L });
  else if (p.mode === 'moe' && p.gpu_layers < L) strat = t('strategy_moe_partial', { g: p.gpu_layers, L });
  else if (p.mode === 'moe' && p.n_cpu_moe === L) strat = t('strategy_moe_all');
  else if (p.mode === 'moe' && p.n_cpu_moe > 0) strat = t('strategy_moe', { n: p.n_cpu_moe, L });
  else if (p.full_gpu) strat = t('strategy_full', { L });
  else if (p.output_on_gpu && p.gpu_layers === 0) strat = t('strategy_out_only', { L });
  else if (p.gpu_layers > 0) strat = t('strategy_layers', { g: p.gpu_layers, L });
  else strat = t('strategy_cpu', { L });
  $('strategy').textContent = strat;
  const cmp = $('ollama-compare');
  if (r.best === 'moe' && r.moe.n_cpu_moe > 0) {
    cmp.hidden = false;
    cmp.textContent = t('ollama_compare', { lo: tps(r.dense.tps_low), hi: tps(r.dense.tps_high), n: ollamaNumGpu(spec, r) });
  } else {
    cmp.hidden = true;
  }

  // bars
  const bars = [];
  if (hw.gpus > 0) {
    const margin = hw.gpus * HW.gpu_margin_gib * GIB;
    bars.push(segBar(`${t('bar_vram')}${hw.gpus > 1 ? ` (${hw.gpus} × ${nf0.format(hw.vram_gib)})` : ''}`, r.vram_total_bytes, [
      { k: 'weights', name: t('seg_weights'), v: p.gpu_weight_bytes },
      { k: 'kv', name: t('seg_kv'), v: p.gpu_kv_bytes },
      { k: 'compute', name: t('seg_compute'), v: p.gpu_compute_bytes },
      { k: 'reserve', name: t('seg_reserve'), v: Math.min(margin, r.vram_total_bytes) },
    ]));
  }
  const ramCap = hw.ram_gib * GIB;
  const reserve = Math.min(ramCap, hw.os_reserve_gib * GIB);
  const ramAvail = r.ram_avail_bytes;
  const anon = p.cpu_kv_bytes + p.cpu_compute_bytes;
  const kvIn = Math.min(p.cpu_kv_bytes, ramAvail);
  const compIn = Math.min(p.cpu_compute_bytes, ramAvail - kvIn);
  const wIn = Math.max(0, Math.min(p.cpu_weight_bytes, ramAvail - Math.min(anon, ramAvail)));
  const overflowNote = p.overflow_bytes > 0
    ? `<p class="bar-over"><span class="swatch seg-overflow"></span>+ ${esc(gib(p.overflow_bytes))} ${esc(t('seg_overflow').toLowerCase())}</p>`
    : '';
  bars.push(segBar(t('bar_ram'), ramCap, [
    { k: 'weights', name: t('seg_weights'), v: wIn },
    { k: 'kv', name: t('seg_kv'), v: kvIn },
    { k: 'compute', name: t('seg_compute'), v: compIn },
    { k: 'reserve', name: t('seg_reserve'), v: reserve },
  ], overflowNote));
  if (r.swap_suggest_gib > 0) {
    bars.push(segBar(t('bar_disk'), hw.disk_free_gib * GIB, [
      { k: 'swap', name: t('seg_swap'), v: r.swap_suggest_gib * GIB },
    ]));
  }
  $('bars').innerHTML = bars.join('');
  $('legend-swap').hidden = r.swap_suggest_gib === 0;

  // table view
  const rows = [
    [t('seg_weights'), t('bar_vram'), p.gpu_weight_bytes],
    [t('seg_kv'), t('bar_vram'), p.gpu_kv_bytes],
    [t('seg_compute'), t('bar_vram'), p.gpu_compute_bytes],
    [t('seg_weights'), t('bar_ram'), p.cpu_weight_bytes],
    [t('seg_kv'), t('bar_ram'), p.cpu_kv_bytes],
    [t('seg_compute'), t('bar_ram'), p.cpu_compute_bytes],
    [t('seg_overflow'), t('bar_disk'), p.overflow_bytes],
  ].filter((x) => x[2] > 0);
  $('table-body').innerHTML = rows
    .map(([a, b, c]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td><td class="num">${esc(gib(c))}</td></tr>`).join('');

  // key figures
  const ngl = hw.gpus === 0 ? '0' : p.ngl === L + 1 ? `all (${L + 1})` : String(p.ngl);
  const figs = [
    [t('fig_ngl'), ngl],
    ...(p.mode === 'moe' ? [[t('fig_ncmoe'), p.n_cpu_moe === L ? '--cpu-moe' : String(p.n_cpu_moe)]] : []),
    [t('fig_numgpu'), String(hw.gpus === 0 ? 0 : ollamaNumGpu(spec, r))],
    [t('fig_weights'), gib(r.weights_bytes)],
    [t('fig_kv'), gib(r.kv_bytes)],
    [t('fig_swap'), r.swap_suggest_gib ? `${r.swap_suggest_gib} ${lang === 'fr' ? 'Gio' : 'GiB'}` : t('fig_none')],
  ];
  $('figures').innerHTML = figs.map(([k, val]) => `<div><dt>${esc(k)}</dt><dd class="num">${esc(val)}</dd></div>`).join('');

  // warnings
  const warns = r.warnings.map((w) => t(`w_${w}`, {
    max: nf0.format(spec.ctx_max), ovf: gib(p.overflow_bytes), swap: r.swap_suggest_gib,
  }));
  if (spec.approximate) warns.push(t('w_custom'));
  $('warnings').innerHTML = warns.map((w) => `<li>${esc(w)}</li>`).join('');
  $('warnings').hidden = warns.length === 0;

  renderCommands(spec, r, hw);
  const enc = encodeState(state);
  history.replaceState(null, '', enc ? `#${enc}` : location.pathname + location.search);
}

function code(text) {
  return `<div class="code"><pre><code>${esc(text)}</code></pre><button type="button" class="copy" data-copy>${esc(t('copy'))}</button></div>`;
}

function renderCommands(spec, r, hw) {
  const path = `/path/to/${spec.id}.gguf`;
  const args = llamaArgs(HW, spec, r, hw, path);
  // one flag per line for reading; the CLI prints the same command on one line
  const lines = [args[0]];
  for (let i = 1; i < args.length; i++) {
    if (args[i].startsWith('-') && i + 1 < args.length && !args[i + 1].startsWith('-')) {
      lines.push(`${args[i]} ${args[i + 1]}`);
      i++;
    } else {
      lines.push(args[i]);
    }
  }
  const llama = lines.map((l, i) => (i === 0 ? l : `  ${l}`)).join(' \\\n');
  const ot = otEquivalent(spec, r);
  $('cmd-llama').innerHTML = code(llama)
    + `<p class="note">${esc(t('llama_path'))} ${esc(t('llama_note'))}</p>`
    + (ot ? `<p class="note">${esc(t('llama_ot'))}</p>${code(`-ot '${ot}'`)}` : '');

  const id = spec.id === 'custom' ? 'my-model' : spec.id;
  const kvEnv = hw.kv_type !== 'f16' ? `\nEnvironment="OLLAMA_KV_CACHE_TYPE=${hw.kv_type}"` : '';
  const modelfile = `cat > Modelfile <<'EOF'\n${ollamaModelfile(HW, spec, r, hw)}EOF\nollama create ${id}-offload -f Modelfile\nollama run ${id}-offload`;
  $('cmd-ollama').innerHTML = code(modelfile)
    + `<p class="note">${esc(t('ollama_note'))}</p><p class="note">${esc(t('ollama_env'))}</p>`
    + code(`sudo systemctl edit ollama\n# add these lines:\n[Service]\nEnvironment="OLLAMA_FLASH_ATTENTION=1"${kvEnv}\n# then:\nsudo systemctl daemon-reload && sudo systemctl restart ollama`)
    + `<p class="note">${esc(t('ollama_env_other'))}</p>`;

  const swap = r.swap_suggest_gib;
  if (swap > 0) {
    $('cmd-linux').innerHTML = code(linuxSwapCommands(swap).join('\n')) + `<p class="note">${esc(t('swap_linux_note', { swap }))}</p>`;
    $('cmd-windows').innerHTML = `<p class="note">${esc(t('swap_windows_steps', { mb: nf0.format(swap * 1024) }))}</p>${code(windowsPagefilePs(swap))}`;
    $('cmd-macos').innerHTML = `<p class="note">${esc(t('swap_macos', { swap }))}</p>${code('sysctl vm.swapusage')}`;
  } else {
    for (const id2 of ['cmd-linux', 'cmd-windows']) $(id2).innerHTML = `<p class="note">${esc(t('swap_none'))}</p>`;
    $('cmd-macos').innerHTML = `<p class="note">${esc(t('swap_none'))}</p>`;
  }
}

// --- events -----------------------------------------------------------------

async function copyText(text, btn, doneLabel) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.append(ta);
    ta.select();
    try { document.execCommand('copy'); } catch { /* nothing else to try */ }
    ta.remove();
  }
  const old = btn.textContent;
  btn.textContent = doneLabel;
  setTimeout(() => { btn.textContent = old; }, 1400);
}

function bind() {
  const form = $('calc');
  form.addEventListener('input', (e) => {
    const id = e.target.id;
    readForm();
    if (id === 'f-vram' || id === 'f-gpubw') {
      state.gpu = 'custom';
      $('f-gpu').value = 'custom';
    }
    render();
  });
  form.addEventListener('change', (e) => {
    if (e.target.id === 'f-gpu') {
      const g = HW.gpus.find((x) => x.id === e.target.value);
      if (g) {
        $('f-vram').value = g.vram_gib;
        $('f-gpubw').value = g.gbs;
      }
      readForm();
      syncVisibility();
      render();
    } else if (e.target.id === 'f-model') {
      readForm();
      syncVisibility();
      render();
    }
  });
  form.addEventListener('submit', (e) => e.preventDefault());

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const select = (tab) => {
    for (const x of tabs) {
      const on = x === tab;
      x.setAttribute('aria-selected', String(on));
      x.tabIndex = on ? 0 : -1;
      $(x.getAttribute('aria-controls')).hidden = !on;
    }
  };
  for (const tab of tabs) {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', (e) => {
      const i = tabs.indexOf(tab);
      const j = e.key === 'ArrowRight' ? (i + 1) % tabs.length : e.key === 'ArrowLeft' ? (i - 1 + tabs.length) % tabs.length : -1;
      if (j >= 0) {
        e.preventDefault();
        tabs[j].focus();
        select(tabs[j]);
      }
    });
  }

  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-copy]');
    if (btn) copyText(btn.parentElement.querySelector('code').textContent, btn, t('copied'));
  });
  $('share').addEventListener('click', (e) => copyText(location.href, e.currentTarget, t('share_done')));
  window.addEventListener('hashchange', () => {
    const next = decodeState(location.hash);
    if (encodeState(next) !== encodeState(state)) {
      state = next;
      writeForm();
      render();
    }
  });
}

async function main() {
  try {
    const [hw, cat] = await Promise.all([
      fetch(new URL('../data/hardware.json', import.meta.url)).then((x) => x.json()),
      fetch(new URL('../data/models.json', import.meta.url)).then((x) => x.json()),
    ]);
    HW = hw;
    CAT = cat;
  } catch {
    $('verdict').textContent = t('error_load');
    return;
  }
  state = decodeState(location.hash);
  fillSelects();
  writeForm();
  bind();
  render();
  document.body.classList.add('ready');
}

main();
