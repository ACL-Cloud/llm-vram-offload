// llm-vram-offload: placement and speed calculation.
// Pure functions, no DOM. Mirrors plan() in offload.py; tests/vectors.json
// checks that both give the same numbers.

export const GIB = 1024 ** 3;
export const MIB = 1024 ** 2;
export const GB = 1e9;

export const KV_TYPES = ['f16', 'q8_0', 'q4_0'];
export const DISK_TYPES = ['nvme', 'sata', 'hdd'];

const pad256 = (n) => Math.ceil(n / 256) * 256;

/** Approximate spec from a parameter count (custom model). Mirrors spec_from_params(). */
export function customSpec(HW, {
  paramsB, quant = 'Q4_K_M', nLayer = 32, activeB = null, experts = 0, used = 0,
  kvHeads = 8, headDim = 128, nVocab = 151936, nEmbd = 4096, ctxMax = 131072,
}) {
  const bpw = HW.quant_bpw[quant];
  if (bpw === undefined) throw new Error(`unknown quant ${quant}`);
  const total = paramsB * 1e9;
  const embdParams = nVocab * nEmbd;
  const embd = (embdParams * bpw) / 8;
  const output = embd;
  const layers = (Math.max(0, total - 2 * embdParams) * bpw) / 8;
  let expBytes = 0;
  let moe = null;
  if (experts && used && activeB !== null && activeB !== undefined && activeB < paramsB) {
    // active counts everything read per token except the input embedding:
    // total - embd = N + E and active = N + E*used/experts
    // =>  E = (total - embd - active) / (1 - used/experts)
    const expParams = Math.max(0, (paramsB - activeB) * 1e9 - embdParams) / (1 - used / experts);
    expBytes = Math.min(layers, (expParams * bpw) / 8);
    moe = { experts, used };
  }
  const kvw = kvHeads * headDim;
  return {
    id: 'custom', name: 'Custom model', arch: 'custom',
    params_b: paramsB, active_b: moe ? activeB : paramsB,
    quant, file_bytes: Math.trunc(embd + output + layers),
    n_layer: nLayer, n_embd: nEmbd, n_vocab: nVocab, ctx_max: ctxMax,
    bytes: {
      embd: Math.trunc(embd), output: Math.trunc(output), layers: Math.trunc(layers),
      experts: Math.trunc(expBytes), other: 0,
    },
    output_tied: false, moe,
    kv: { full_layers: nLayer, full_k: kvw, full_v: kvw, swa_layers: 0, swa_k: 0, swa_v: 0, swa_window: 0 },
    state_bytes: 0, approximate: true,
  };
}

/** KV cache bytes for ctx tokens, plus recurrent state. */
export function kvBytes(HW, spec, ctx, kvType, ubatch) {
  const kv = spec.kv;
  const per = HW.kv_bytes_per_elem[kvType];
  const cells = ctx > 0 ? pad256(ctx) : 0;
  const swaCells = kv.swa_layers && ctx > 0 ? Math.min(cells, pad256(kv.swa_window + ubatch)) : 0;
  const full = kv.full_layers * (kv.full_k + kv.full_v) * cells;
  const swa = kv.swa_layers * (kv.swa_k + kv.swa_v) * swaCells;
  return (full + swa) * per + (spec.state_bytes || 0);
}

/** Rough size of one backend's compute buffer (logits + activations). */
export function computeBufferBytes(spec, ubatch) {
  return 4 * ubatch * (spec.n_vocab + 16 * spec.n_embd) + 128 * MIB;
}

export function hwDefaults(HW, hw) {
  const h = {
    gpus: 0, vram_gib: 0, gpu_gbs: 0, ram_gib: 16, ram_gbs: 51.2,
    os_reserve_gib: HW.os_reserve_gib, disk_free_gib: 100, disk: 'nvme', ctx: 8192, kv_type: 'f16',
  };
  for (const [k, v] of Object.entries(hw)) if (v !== null && v !== undefined) h[k] = v;
  h.ctx = Math.max(256, Math.trunc(h.ctx));
  if (!KV_TYPES.includes(h.kv_type)) throw new Error(`kv_type must be one of ${KV_TYPES}`);
  if (!DISK_TYPES.includes(h.disk)) throw new Error(`disk must be one of ${DISK_TYPES}`);
  if (h.vram_gib <= 0 || h.gpus <= 0) {
    h.gpus = 0;
    h.vram_gib = 0;
  } else if (h.gpu_gbs <= 0) {
    throw new Error('gpu_gbs (GPU memory bandwidth) must be > 0 when a GPU is set');
  }
  if (h.ram_gbs <= 0) throw new Error('ram_gbs must be > 0');
  return h;
}

function placement(HW, spec, h, mode, vramUsable, compute, kvFull, kvEmpty) {
  const L = spec.n_layer;
  const b = spec.bytes;
  const tied = !!spec.output_tied;
  const moe = spec.moe;
  const ratio = moe ? moe.used / moe.experts : 1;
  const layerW = b.layers / L;
  const layerE = moe ? b.experts / L : 0;
  const layerN = layerW - layerE;
  const layerKv = kvFull / L;
  const outW = b.output;
  const hasGpu = h.gpus > 0;

  let gpuLayers = 0; // repeating layers whose attention/dense part is on GPU
  let gpuExpertLayers = 0; // of those, layers whose experts are also on GPU
  let outOnGpu = false;
  if (hasGpu && vramUsable >= outW) {
    outOnGpu = true;
    let free = vramUsable - outW;
    if (mode === 'moe') {
      gpuLayers = Math.min(L, layerN + layerKv > 0 ? Math.floor(free / (layerN + layerKv)) : L);
      if (gpuLayers === L) {
        free -= L * (layerN + layerKv);
        gpuExpertLayers = Math.min(L, layerE > 0 ? Math.floor(free / layerE) : L);
      }
    } else {
      gpuLayers = Math.min(L, layerW + layerKv > 0 ? Math.floor(free / (layerW + layerKv)) : L);
      gpuExpertLayers = gpuLayers;
    }
  }
  const ngl = outOnGpu ? gpuLayers + 1 : 0;
  // --n-cpu-moe value: layers whose experts stay in RAM (L means --cpu-moe)
  const nCpuMoe = mode === 'moe' ? L - gpuExpertLayers : null;

  const gpuW = (outOnGpu ? outW : 0) + gpuLayers * layerN + gpuExpertLayers * layerE;
  const totalW = b.embd + b.layers + b.other + (tied ? 0 : outW);
  // a tied output is a GPU copy of token_embd: it does not shrink the CPU side
  const cpuW = totalW - gpuW + (tied && outOnGpu ? outW : 0);
  const gpuKv = gpuLayers * layerKv;
  const cpuKv = kvFull - gpuKv;
  const computeGpu = hasGpu ? compute : 0;
  const fullGpu = outOnGpu && gpuLayers === L && gpuExpertLayers === L;
  const ub = HW.ubatch;
  const computeCpu = fullGpu ? 16 * ub * spec.n_embd + 64 * MIB : compute;

  const ramAvail = Math.max(0, (h.ram_gib - h.os_reserve_gib) * GIB);
  const anon = cpuKv + computeCpu;
  const anonInRam = Math.min(anon, ramAvail);
  const anonSwapped = anon - anonInRam;
  // the input embedding is only looked up (one row per token), so its pages go
  // cold, unless it also serves as the CPU output layer
  const embdCold = tied && !outOnGpu ? 0 : b.embd;
  const hotW = Math.max(0, cpuW - embdCold);
  const hotInRam = Math.min(hotW, ramAvail - anonInRam);
  const hotOnDisk = hotW - hotInRam;
  const overflow = Math.max(0, cpuW + anon - ramAvail);
  const diskFrac = hotW > 0 ? hotOnDisk / hotW : 0;
  const swapFrac = anon > 0 ? anonSwapped / anon : 0;

  // bytes read per generated token, per tier
  const gpuReadW = (outOnGpu ? outW : 0) + gpuLayers * layerN + gpuExpertLayers * layerE * ratio;
  // "other" (norms, vision encoder of multimodal files) is not read per token
  const cpuReadW = (outOnGpu ? 0 : outW) + (L - gpuLayers) * layerN + (L - gpuExpertLayers) * layerE * ratio;
  const gpuFracKv = gpuLayers / L;

  const tps = (kvRead, effg, effr, diskGbs) => {
    const g = gpuReadW + kvRead * gpuFracKv;
    const cKv = kvRead * (1 - gpuFracKv);
    const r = cpuReadW * (1 - diskFrac) + cKv * (1 - swapFrac);
    const d = cpuReadW * diskFrac + cKv * swapFrac;
    let t = 0;
    if (g > 0) t += g / (h.gpu_gbs * GB * effg);
    if (r > 0) t += r / (h.ram_gbs * GB * effr);
    if (d > 0) t += d / (diskGbs * GB);
    return t > 0 ? 1 / t : 0;
  };

  const [eg0, eg1] = HW.efficiency.gpu;
  const [er0, er1] = HW.efficiency.ram;
  const [dlo, dhi] = HW.disk_gbs[h.disk];
  return {
    mode,
    ngl,
    n_cpu_moe: nCpuMoe,
    gpu_layers: gpuLayers,
    gpu_expert_layers: gpuExpertLayers,
    output_on_gpu: outOnGpu,
    full_gpu: fullGpu,
    gpu_weight_bytes: gpuW,
    gpu_kv_bytes: gpuKv,
    gpu_compute_bytes: computeGpu,
    cpu_weight_bytes: cpuW,
    cpu_kv_bytes: cpuKv,
    cpu_compute_bytes: computeCpu,
    ram_need_bytes: cpuW + anon,
    overflow_bytes: overflow,
    disk_weight_bytes: hotOnDisk,
    swap_mmap_bytes: anonSwapped,
    read_gpu_bytes: gpuReadW,
    read_cpu_bytes: cpuReadW,
    disk_frac: diskFrac,
    tps_low: tps(kvFull, eg0, er0, dlo),
    tps_high: tps(kvEmpty, eg1, er1, dhi),
  };
}

/**
 * Compute the placement for a model spec and a machine.
 * hw: { gpus, vram_gib (per GPU), gpu_gbs, ram_gib, ram_gbs, os_reserve_gib,
 *       disk_free_gib, disk, ctx, kv_type }
 */
export function plan(HW, spec, hw) {
  const h = hwDefaults(HW, hw);
  const ub = HW.ubatch;
  const ctx = h.ctx;
  const kvFull = kvBytes(HW, spec, ctx, h.kv_type, ub);
  const kvEmpty = kvBytes(HW, spec, 0, h.kv_type, ub);
  const compute = computeBufferBytes(spec, ub);
  let vramUsable = 0;
  if (h.gpus > 0) vramUsable = Math.max(0, h.gpus * (h.vram_gib - HW.gpu_margin_gib) * GIB - compute);
  const dense = placement(HW, spec, h, 'dense', vramUsable, compute, kvFull, kvEmpty);
  const moe = spec.moe && h.gpus > 0 ? placement(HW, spec, h, 'moe', vramUsable, compute, kvFull, kvEmpty) : null;
  const best = moe !== null && moe.tps_low > dense.tps_low ? moe : dense;
  const overflow = best.overflow_bytes;
  const swapGib = overflow > 0 ? Math.ceil((overflow * 1.1) / GIB) : 0;
  const b = spec.bytes;
  const weights = b.embd + b.layers + b.other + (spec.output_tied ? 0 : b.output);
  const warnings = [];
  if (spec.ctx_max && ctx > spec.ctx_max) warnings.push('ctx_above_max');
  if (best.swap_mmap_bytes > 0) warnings.push('kv_in_swap');
  if (overflow > 0) warnings.push('disk_paging');
  if (swapGib > h.disk_free_gib) warnings.push('disk_too_small');
  if (h.kv_type !== 'f16') warnings.push('kv_quant_needs_fa');
  return {
    weights_bytes: weights,
    kv_bytes: kvFull,
    compute_bytes: compute,
    vram_total_bytes: h.gpus * h.vram_gib * GIB,
    vram_usable_bytes: vramUsable,
    ram_avail_bytes: Math.max(0, (h.ram_gib - h.os_reserve_gib) * GIB),
    dense,
    moe,
    best: best.mode,
    swap_suggest_gib: swapGib,
    disk_ok: swapGib <= h.disk_free_gib,
    warnings,
  };
}

// ---------------------------------------------------------------------------
// Commands. Mirrors llama_args() & co. in offload.py.
// ---------------------------------------------------------------------------
export function llamaArgs(HW, spec, result, hw, modelPath = 'model.gguf') {
  const h = hwDefaults(HW, hw);
  const p = result[result.best];
  const L = spec.n_layer;
  const args = ['llama-server', '-m', modelPath, '-c', String(h.ctx)];
  if (h.gpus === 0) {
    args.push('-ngl', '0');
  } else {
    args.push('-ngl', p.ngl === L + 1 ? 'all' : String(p.ngl));
    if (p.mode === 'moe') {
      if (p.n_cpu_moe === L) args.push('--cpu-moe');
      else if (p.n_cpu_moe) args.push('--n-cpu-moe', String(p.n_cpu_moe));
    }
  }
  args.push('-fa', 'on');
  if (h.kv_type !== 'f16') args.push('-ctk', h.kv_type, '-ctv', h.kv_type);
  args.push('--host', '127.0.0.1', '--port', '8080');
  return args;
}

/** The -ot (override-tensor) form of the MoE flags, for older llama.cpp builds. */
export function otEquivalent(spec, result) {
  const p = result[result.best];
  if (p.mode !== 'moe') return null;
  if (p.n_cpu_moe === spec.n_layer) return '\\.ffn_.*_exps\\.=CPU';
  if (p.n_cpu_moe) {
    const ids = Array.from({ length: p.n_cpu_moe }, (_, i) => i).join('|');
    return `blk\\.(${ids})\\.ffn_.*_exps\\.=CPU`;
  }
  return null;
}

export function ollamaNumGpu(spec, result) {
  const d = result.dense;
  return d.ngl === spec.n_layer + 1 ? 999 : d.ngl;
}

export function shellJoin(args) {
  return args
    .map((a) => (/^[A-Za-z0-9_./:=+,@%-]+$/.test(a) ? a : `'${a.replace(/'/g, "'\\''")}'`))
    .join(' ');
}

export function ollamaModelfile(HW, spec, result, hw) {
  const h = hwDefaults(HW, hw);
  const base = spec.ollama || 'your-model:tag';
  return `FROM ${base}\nPARAMETER num_ctx ${h.ctx}\nPARAMETER num_gpu ${ollamaNumGpu(spec, result)}\n`;
}

export function linuxSwapCommands(sizeGib, path = '/swapfile') {
  return [
    `sudo fallocate -l ${sizeGib}G ${path}   # or: sudo dd if=/dev/zero of=${path} bs=1M count=${sizeGib * 1024} status=progress`,
    `sudo chmod 600 ${path}`,
    `sudo mkswap ${path}`,
    `sudo swapon ${path}`,
    `echo '${path} none swap sw 0 0' | sudo tee -a /etc/fstab`,
    'sudo sysctl vm.swappiness=10',
    "echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-swappiness.conf",
  ];
}

export function windowsPagefilePs(sizeGib) {
  const mb = sizeGib * 1024;
  return [
    '# Run in PowerShell as Administrator, then reboot',
    '$cs = Get-CimInstance Win32_ComputerSystem',
    'Set-CimInstance -InputObject $cs -Property @{AutomaticManagedPagefile=$false}',
    "$pf = Get-CimInstance Win32_PageFileSetting | Where-Object { $_.Name -like 'C:*' }",
    `if ($pf) { Set-CimInstance -InputObject $pf -Property @{InitialSize=[uint32]${mb}; MaximumSize=[uint32]${mb}} }`,
    `else { New-CimInstance -ClassName Win32_PageFileSetting -Property @{Name='C:\\pagefile.sys'; InitialSize=[uint32]${mb}; MaximumSize=[uint32]${mb}} }`,
    'Restart-Computer',
  ].join('\n');
}
