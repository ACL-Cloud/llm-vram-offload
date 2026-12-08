// Writes index.html (English) and fr/index.html (French) from one template.
// Example figures in the article are computed with src/calc.js so the text
// never disagrees with the calculator.  Run:  node scripts/build-pages.mjs
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { plan } from '../src/calc.js';
import { STRINGS } from '../src/i18n.js';

const root = new URL('../', import.meta.url);
const HW = JSON.parse(readFileSync(new URL('data/hardware.json', root)));
const CAT = JSON.parse(readFileSync(new URL('data/models.json', root)));
const BASE = 'https://acl-cloud.github.io/llm-vram-offload/';
const REPO = 'https://github.com/acl-cloud/llm-vram-offload';
const model = (id) => CAT.models.find((m) => m.id === id);
const GIB = 1024 ** 3;

// ---- example numbers ------------------------------------------------------
const rig = { gpus: 1, vram_gib: 24, gpu_gbs: 1008, ram_gib: 64, ram_gbs: 89.6, disk_free_gib: 500, disk: 'nvme', ctx: 32768, kv_type: 'q8_0' };
const ex120 = plan(HW, model('gpt-oss-120b'), rig);
const ex235 = plan(HW, model('qwen3-235b-a22b'), { ...rig, ram_gib: 128 });
const ex671 = plan(HW, model('deepseek-r1-671b'), { ...rig, ram_gib: 128, ctx: 8192 });
const ex671s = plan(HW, model('deepseek-r1-671b'), { ...rig, ram_gib: 128, ctx: 8192, disk: 'sata' });
const q32f16 = plan(HW, model('qwen3-32b'), { ...rig, kv_type: 'f16' });
const q32q8 = plan(HW, model('qwen3-32b'), { ...rig, kv_type: 'q8_0' });

function fmt(lang, x, d = 0) {
  return new Intl.NumberFormat(lang, { minimumFractionDigits: d, maximumFractionDigits: d }).format(x);
}
const rng = (lang, p, d = 0) => `${fmt(lang, p.tps_low, d)}–${fmt(lang, p.tps_high, d)}`;
const E = (lang) => ({
  g120: model('gpt-oss-120b'),
  g120gb: fmt(lang, model('gpt-oss-120b').file_bytes / 1e9, 0),
  g120exp: fmt(lang, model('gpt-oss-120b').bytes.experts / model('gpt-oss-120b').bytes.layers * 100, 0),
  g120moe: rng(lang, ex120.moe),
  g120dense: rng(lang, ex120.dense),
  g120ncm: ex120.moe.n_cpu_moe,
  q235: rng(lang, ex235.moe, 1),
  d671: rng(lang, ex671.moe, 2),
  d671s: rng(lang, ex671s.moe, 2),
  d671ovf: fmt(lang, ex671.moe.overflow_bytes / GIB, 0),
  kvf16: fmt(lang, q32f16.kv_bytes / GIB, 1),
  kvq8: fmt(lang, q32q8.kv_bytes / GIB, 1),
  q32f16: rng(lang, q32f16.dense),
  q32q8: rng(lang, q32q8.dense),
});

// ---- page text ------------------------------------------------------------
const PAGE = {
  en: {
    path: '',
    title: 'LLM VRAM offload calculator: split a model across GPU, RAM and disk',
    desc: 'Run a local LLM bigger than your VRAM. Plan the GPU / RAM / disk split, get llama.cpp (-ngl, --n-cpu-moe) and Ollama settings, swap size and an honest tokens/s estimate.',
    h1: 'LLM VRAM offload calculator',
    lead: 'Run a model that is bigger than your graphics card, or even bigger than your RAM. Pick a model and your machine: you get the split between VRAM, RAM and disk, the llama.cpp and Ollama settings, the swap to add, and an honest speed estimate.',
    langSwitch: '<a href="fr/" hreflang="fr" lang="fr">Français</a>',
    share: STRINGS.en.share,
    updated: 'Model catalogue updated',
    source: 'Source code and CLI on GitHub (MIT)',
    server: 'Not enough hardware? LLM servers by ACLClouds',
    serverUrl: 'https://aclclouds.com/en/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>How offloading works</h2>
<p>A transformer is a stack of identical layers. To produce one token, the runtime reads every weight of every layer once, plus the KV cache (the attention memory of the conversation). Generation is therefore limited by <strong>memory bandwidth</strong>, not by compute: each token costs roughly “bytes of weights read” divided by “bytes per second the memory can deliver”.</p>
<p>llama.cpp and Ollama can keep some layers in VRAM and run the rest on the CPU from system RAM. In llama.cpp the number of layers on the GPU is <code>-ngl</code> (<code>--n-gpu-layers</code>); the output layer counts as one, so a model with 36 layers is fully offloaded at <code>-ngl 37</code> or <code>-ngl all</code>. In Ollama the same knob is the <code>num_gpu</code> parameter. Layers run one after the other, so the slowest memory dominates: a GPU reads at 300 to 1,800 GB/s, dual-channel DDR5 at about 90 GB/s, an NVMe SSD at 3 to 7 GB/s at best.</p>
<h2>Why MoE models offload so well</h2>
<p>In a mixture-of-experts model most of the weights sit in “experts”, and each token only uses a few of them. gpt-oss 120B has 128 experts per layer and uses 4; its experts are ${e.g120exp}&nbsp;% of the ${e.g120gb}&nbsp;GB file, yet a token reads only about 5 billion parameters.</p>
<p>So the best split is not by whole layers. Keep everything that every token needs on the GPU (attention, shared experts, router, KV cache) and move the expert tensors to RAM, where only the few selected experts are read. llama.cpp does this with <code>--cpu-moe</code> (all experts in RAM) or <code>--n-cpu-moe N</code> (experts of the first N layers in RAM, the rest on the GPU), or with the older <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. On a 24&nbsp;GB card with 64&nbsp;GB of DDR5, gpt-oss 120B is estimated at about <strong>${e.g120moe}&nbsp;tokens/s</strong> with <code>-ngl all --n-cpu-moe ${e.g120ncm}</code>, against ${e.g120dense}&nbsp;tokens/s when splitting by whole layers. Ollama only splits whole layers.</p>
<h2>When the model does not fit in RAM</h2>
<p>llama.cpp memory-maps the GGUF file by default. Weights that do not fit in RAM are not lost: the operating system reads them from the file again whenever they are needed, and evicts others to make room. It works, but every token now waits for the disk. For DeepSeek-R1 671B (404&nbsp;GB) on a 24&nbsp;GB GPU with 128&nbsp;GB of RAM, about ${e.d671ovf}&nbsp;GiB stays on disk: the estimate is ${e.d671s}&nbsp;tokens/s on a SATA SSD and ${e.d671}&nbsp;tokens/s on NVMe. Usable for a batch job, not for a chat.</p>
<p>Swap is a different thing: it holds memory that is not backed by a file, such as the KV cache, compute buffers, or weights loaded without mmap (<code>--load-mode none</code>, some Windows setups). The calculator suggests a swap size that covers the whole overflow so that the system does not kill the process, and warns when even the KV cache would end up in swap.</p>
<h2>The formula</h2>
<p>Tokens per second ≈ 1 / Σ (bytes read per token on a tier ÷ effective bandwidth of that tier), summed over GPU, RAM and disk. Bytes read per token are the non-expert weights, plus the expert weights × (experts used ÷ experts total), plus the KV cache up to the current context. Effective bandwidth is the spec-sheet figure × 55 to 80&nbsp;% for GPUs and 50 to 75&nbsp;% for RAM; for disks the range is 1.5 to 5&nbsp;GB/s (NVMe), 0.3 to 0.5 (SATA SSD) and 0.05 to 0.15 (hard disk). The low end of the range assumes a full context, the high end an empty one.</p>
<p>Tensor sizes come from the real GGUF headers of the Ollama library files (layer count, experts, attention shape, sliding-window layers, recurrent state), so the memory numbers are exact for those files. Compute buffers are estimated. The speed is an estimate: it ignores prompt processing, PCIe transfers, NUMA and CPU limits, so treat it as an order of magnitude.</p>
<h2>Frequently asked questions</h2>
`,
    faq: (e) => [
      ['Can I run a model that is bigger than my VRAM?', `Yes. llama.cpp and Ollama keep part of the model in VRAM and run the rest from system RAM on the CPU. Speed drops because RAM is 10 to 20 times slower than VRAM, but a mixture-of-experts model like gpt-oss 120B still reaches about ${e.g120moe} tokens/s on a 24 GB card with 64 GB of DDR5 when only its experts are moved to RAM.`],
      ['Can I run a model that is bigger than my RAM?', `Yes, from disk, slowly. llama.cpp memory-maps the model file, so the part that does not fit in RAM is read from the SSD again for every token. DeepSeek-R1 671B with 128 GB of RAM and an NVMe SSD is estimated at ${e.d671} tokens/s. Add swap only for memory that is not file-backed; the calculator tells you how much.`],
      ['What is the difference between -ngl and --n-cpu-moe?', '-ngl sets how many whole layers live on the GPU. --n-cpu-moe N keeps the expert weights of the first N layers in RAM while their attention stays on the GPU. For MoE models, -ngl all with --n-cpu-moe is usually much faster than a lower -ngl, because every token touches the attention weights but only a few experts.'],
      ['Does a quantized KV cache help?', `It halves (q8_0) or quarters (q4_0) the KV cache, which leaves room for more layers on the GPU. For Qwen3 32B at a 32K context on a 24 GB card, the f16 cache takes ${e.kvf16} GiB and the q8_0 cache ${e.kvq8} GiB, which moves the estimate from ${e.q32f16} to ${e.q32q8} tokens/s. It requires flash attention; q8_0 is close to lossless, q4_0 costs more quality.`],
      ['How accurate is the tokens/s estimate?', 'It is a bandwidth model, not a benchmark: usually within a factor of two for generation speed. It does not cover prompt processing, multi-user batching, PCIe-limited setups or CPUs too slow to use their RAM bandwidth. Memory sizes for catalogue models come from the real GGUF files and are much more precise.'],
      ['Is there a command-line version?', 'Yes: offload.py, one Python file with no dependencies. It runs the same calculation, reads your GPU, RAM and disk, parses a GGUF file to use its exact tensor sizes, and can create a Linux swap file after asking.'],
    ],
  },
  fr: {
    path: 'fr/',
    title: 'Calculateur de déchargement VRAM pour LLM : GPU, RAM et disque',
    desc: 'Faites tourner un LLM local plus gros que votre VRAM. Répartition GPU / RAM / disque, réglages llama.cpp (-ngl, --n-cpu-moe) et Ollama, taille de swap et vitesse estimée en tokens/s.',
    h1: 'Calculateur de déchargement VRAM pour LLM',
    lead: 'Faites tourner un modèle plus gros que votre carte graphique, voire plus gros que votre RAM. Choisissez un modèle et votre machine : vous obtenez la répartition entre VRAM, RAM et disque, les réglages llama.cpp et Ollama, le swap à ajouter et une estimation honnête de la vitesse.',
    langSwitch: '<a href="../" hreflang="en" lang="en">English</a>',
    share: STRINGS.fr.share,
    updated: 'Catalogue de modèles mis à jour le',
    source: 'Code source et CLI sur GitHub (MIT)',
    server: 'Pas assez de matériel ? Serveurs LLM ACLClouds',
    serverUrl: 'https://aclclouds.com/fr/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>Comment fonctionne le déchargement</h2>
<p>Un transformer est une pile de couches identiques. Pour produire un token, le moteur lit une fois chaque poids de chaque couche, plus le cache KV (la mémoire d’attention de la conversation). La génération est donc limitée par la <strong>bande passante mémoire</strong>, pas par le calcul : chaque token coûte à peu près « octets de poids lus » divisés par « octets par seconde que la mémoire fournit ».</p>
<p>llama.cpp et Ollama peuvent garder une partie des couches en VRAM et exécuter le reste sur le processeur, depuis la RAM. Dans llama.cpp, le nombre de couches sur le GPU est <code>-ngl</code> (<code>--n-gpu-layers</code>) ; la couche de sortie compte pour une, donc un modèle de 36 couches est entièrement sur le GPU avec <code>-ngl 37</code> ou <code>-ngl all</code>. Dans Ollama, c’est le paramètre <code>num_gpu</code>. Les couches s’exécutent l’une après l’autre, c’est donc la mémoire la plus lente qui domine : un GPU lit à 300 à 1 800 Go/s, la DDR5 double canal à environ 90 Go/s, un SSD NVMe à 3 à 7 Go/s au mieux.</p>
<h2>Pourquoi les modèles MoE se déchargent si bien</h2>
<p>Dans un modèle « mixture of experts », l’essentiel des poids est dans des « experts », et chaque token n’en utilise que quelques-uns. gpt-oss 120B a 128 experts par couche et en utilise 4 ; ses experts représentent ${e.g120exp}&nbsp;% du fichier de ${e.g120gb}&nbsp;Go, mais un token ne lit qu’environ 5 milliards de paramètres.</p>
<p>La meilleure répartition ne se fait donc pas par couches entières. On garde sur le GPU tout ce que chaque token utilise (attention, experts partagés, routeur, cache KV) et on place les tenseurs d’experts en RAM, où seuls les quelques experts choisis sont lus. llama.cpp le fait avec <code>--cpu-moe</code> (tous les experts en RAM) ou <code>--n-cpu-moe N</code> (experts des N premières couches en RAM, le reste sur le GPU), ou avec l’ancienne option <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. Avec une carte de 24&nbsp;Go et 64&nbsp;Go de DDR5, gpt-oss 120B est estimé à environ <strong>${e.g120moe}&nbsp;tokens/s</strong> avec <code>-ngl all --n-cpu-moe ${e.g120ncm}</code>, contre ${e.g120dense}&nbsp;tokens/s en découpant par couches entières. Ollama ne découpe que des couches entières.</p>
<h2>Quand le modèle ne tient pas en RAM</h2>
<p>Par défaut, llama.cpp projette le fichier GGUF en mémoire (mmap). Les poids qui ne tiennent pas en RAM ne sont pas perdus : le système les relit dans le fichier quand il en a besoin, et en évince d’autres pour faire de la place. Ça marche, mais chaque token attend le disque. Pour DeepSeek-R1 671B (404&nbsp;Go) avec un GPU de 24&nbsp;Go et 128&nbsp;Go de RAM, environ ${e.d671ovf}&nbsp;Gio restent sur le disque : l’estimation est de ${e.d671s}&nbsp;tokens/s sur un SSD SATA et ${e.d671}&nbsp;tokens/s sur NVMe. Utilisable pour un traitement par lots, pas pour discuter.</p>
<p>Le swap, c’est autre chose : il accueille la mémoire qui n’est pas adossée à un fichier, comme le cache KV, les tampons de calcul, ou des poids chargés sans mmap (<code>--load-mode none</code>, certaines configurations Windows). Le calculateur propose une taille de swap qui couvre tout le dépassement, pour que le système ne tue pas le processus, et prévient quand même le cache KV finirait dans le swap.</p>
<h2>La formule</h2>
<p>Tokens par seconde ≈ 1 / Σ (octets lus par token sur un niveau ÷ bande passante effective de ce niveau), sur le GPU, la RAM et le disque. Les octets lus par token sont les poids hors experts, plus les poids d’experts × (experts utilisés ÷ experts au total), plus le cache KV jusqu’au contexte courant. La bande passante effective est la valeur constructeur × 55 à 80&nbsp;% pour les GPU et 50 à 75&nbsp;% pour la RAM ; pour les disques, la fourchette est de 1,5 à 5&nbsp;Go/s (NVMe), 0,3 à 0,5 (SSD SATA) et 0,05 à 0,15 (disque dur). Le bas de la fourchette suppose un contexte plein, le haut un contexte vide.</p>
<p>Les tailles des tenseurs viennent des vrais en-têtes GGUF des fichiers de la bibliothèque Ollama (nombre de couches, experts, forme de l’attention, couches à fenêtre glissante, état récurrent) : les chiffres de mémoire sont exacts pour ces fichiers. Les tampons de calcul sont estimés. La vitesse est une estimation : elle ignore le traitement du prompt, les transferts PCIe, le NUMA et les limites du processeur. Prenez-la comme un ordre de grandeur.</p>
<h2>Questions fréquentes</h2>
`,
    faq: (e) => [
      ['Peut-on faire tourner un modèle plus gros que sa VRAM ?', `Oui. llama.cpp et Ollama gardent une partie du modèle en VRAM et exécutent le reste depuis la RAM sur le processeur. La vitesse baisse car la RAM est 10 à 20 fois plus lente que la VRAM, mais un modèle MoE comme gpt-oss 120B atteint encore environ ${e.g120moe} tokens/s avec une carte de 24 Go et 64 Go de DDR5 quand seuls ses experts passent en RAM.`],
      ['Peut-on faire tourner un modèle plus gros que sa RAM ?', `Oui, depuis le disque, lentement. llama.cpp projette le fichier du modèle en mémoire : la partie qui ne tient pas en RAM est relue sur le SSD à chaque token. DeepSeek-R1 671B avec 128 Go de RAM et un SSD NVMe est estimé à ${e.d671} tokens/s. Le swap ne sert que pour la mémoire qui n’est pas adossée à un fichier ; le calculateur indique combien en ajouter.`],
      ['Quelle différence entre -ngl et --n-cpu-moe ?', '-ngl fixe combien de couches entières sont sur le GPU. --n-cpu-moe N garde en RAM les poids d’experts des N premières couches, tandis que leur attention reste sur le GPU. Pour un modèle MoE, -ngl all avec --n-cpu-moe est en général bien plus rapide qu’un -ngl plus bas, car chaque token utilise l’attention mais seulement quelques experts.'],
      ['Un cache KV quantifié aide-t-il ?', `Il divise le cache KV par deux (q8_0) ou par quatre (q4_0), ce qui libère de la place pour plus de couches sur le GPU. Pour Qwen3 32B avec 32K de contexte sur une carte de 24 Go, le cache f16 prend ${e.kvf16} Gio et le cache q8_0 ${e.kvq8} Gio, ce qui fait passer l’estimation de ${e.q32f16} à ${e.q32q8} tokens/s. Il faut flash attention ; q8_0 est presque sans perte, q4_0 coûte davantage en qualité.`],
      ['Quelle est la précision de l’estimation en tokens/s ?', 'C’est un modèle de bande passante, pas une mesure : en général à un facteur deux près pour la génération. Il ne couvre pas le traitement du prompt, le traitement par lots multi-utilisateurs, les configurations limitées par le PCIe ni les processeurs trop lents pour exploiter leur bande passante RAM. Les tailles mémoire des modèles du catalogue viennent des vrais fichiers GGUF et sont bien plus précises.'],
      ['Existe-t-il une version en ligne de commande ?', 'Oui : offload.py, un seul fichier Python sans dépendance. Il fait le même calcul, lit votre GPU, votre RAM et votre disque, analyse un fichier GGUF pour utiliser la taille exacte de ses tenseurs, et peut créer un fichier d’échange Linux après confirmation.'],
    ],
  },
};

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function field(id, label, input) {
  return `<div class="field"><label for="${id}">${esc(label)}</label>${input}</div>`;
}
const num = (id, { min = 0, max = 100000, step = 'any' } = {}) =>
  `<input id="${id}" type="number" inputmode="decimal" min="${min}" max="${max}" step="${step}" required>`;

function page(lang) {
  const P = PAGE[lang];
  const S = STRINGS[lang];
  const e = E(lang);
  const url = BASE + P.path;
  const prefix = lang === 'en' ? '' : '../';
  const faq = P.faq(e);
  const jsonld = [
    {
      '@context': 'https://schema.org',
      '@type': 'SoftwareApplication',
      name: P.h1,
      description: P.desc,
      url,
      inLanguage: lang,
      applicationCategory: 'DeveloperApplication',
      operatingSystem: 'Web browser, Linux, macOS, Windows',
      license: 'https://opensource.org/licenses/MIT',
      codeRepository: REPO,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'EUR' },
      publisher: { '@type': 'Organization', name: 'ACLClouds', url: 'https://aclclouds.com/' },
      dateModified: CAT.updated,
    },
    {
      '@context': 'https://schema.org',
      '@type': 'FAQPage',
      inLanguage: lang,
      mainEntity: faq.map(([q, a]) => ({ '@type': 'Question', name: q, acceptedAnswer: { '@type': 'Answer', text: a } })),
    },
  ];
  const ctxOptions = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144].map((n) => `<option value="${n}"></option>`).join('');
  return `<!doctype html>
<html lang="${lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(P.title)}</title>
<meta name="description" content="${esc(P.desc)}">
<link rel="canonical" href="${url}">
<link rel="alternate" hreflang="en" href="${BASE}">
<link rel="alternate" hreflang="fr" href="${BASE}fr/">
<link rel="alternate" hreflang="x-default" href="${BASE}">
<meta property="og:type" content="website">
<meta property="og:title" content="${esc(P.h1)}">
<meta property="og:description" content="${esc(P.desc)}">
<meta property="og:url" content="${url}">
<meta property="og:image" content="${BASE}docs/screenshot.png">
<meta property="og:locale" content="${lang === 'fr' ? 'fr_FR' : 'en_US'}">
<meta name="twitter:card" content="summary_large_image">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect x='1' y='3' width='14' height='3' rx='1' fill='%23266ec4'/%3E%3Crect x='1' y='7' width='9' height='3' rx='1' fill='%23266ec4' opacity='.6'/%3E%3Crect x='1' y='11' width='5' height='3' rx='1' fill='%23266ec4' opacity='.35'/%3E%3C/svg%3E">
<link rel="stylesheet" href="${prefix}style.css">
<script type="application/ld+json">${JSON.stringify(jsonld)}</script>
<script type="module" src="${prefix}src/app.js"></script>
</head>
<body>
<header class="top">
  <div class="wrap top-in">
    <a class="brand" href="./">llm-vram-offload</a>
    <nav class="top-nav">${P.langSwitch}<a href="${REPO}">GitHub</a></nav>
  </div>
</header>
<main class="wrap">
  <section class="intro">
    <h1>${esc(P.h1)}</h1>
    <p class="lead">${esc(P.lead)}</p>
  </section>
  <div class="tool">
    <form id="calc" class="panel inputs" novalidate>
      <fieldset>
        <legend>${esc(S.model_legend)}</legend>
        ${field('f-model', S.model_label, '<select id="f-model"></select>')}
        <p id="model-info" class="hint num"></p>
        <div id="custom-fields" class="grid2" hidden>
          ${field('f-cp', S.custom_params, num('f-cp', { min: 0.1, max: 5000 }))}
          ${field('f-ca', S.custom_active, num('f-ca', { max: 5000 }))}
          ${field('f-cq', S.custom_quant, '<select id="f-cq"></select>')}
          ${field('f-cl', S.custom_layers, num('f-cl', { min: 1, max: 512, step: 1 }))}
          ${field('f-ce', S.custom_experts, num('f-ce', { max: 1024, step: 1 }))}
          ${field('f-cu', S.custom_used, num('f-cu', { max: 64, step: 1 }))}
          ${field('f-ckh', S.custom_kvheads, num('f-ckh', { min: 1, max: 256, step: 1 }))}
          ${field('f-chd', S.custom_headdim, num('f-chd', { min: 1, max: 1024, step: 1 }))}
          <p class="hint span2">${esc(S.custom_hint)}</p>
        </div>
      </fieldset>
      <fieldset>
        <legend>${esc(S.machine_legend)}</legend>
        ${field('f-gpu', S.gpu_label, '<select id="f-gpu"></select>')}
        <div id="gpu-extra" class="grid3">
          ${field('f-vram', S.vram_label, num('f-vram', { max: 1024 }))}
          ${field('f-gpus', S.gpus_label, num('f-gpus', { min: 1, max: 16, step: 1 }))}
          ${field('f-gpubw', S.gpubw_label, num('f-gpubw', { min: 1, max: 20000 }))}
        </div>
        <div class="grid2">
          ${field('f-ram', S.ram_label, num('f-ram', { min: 1, max: 16384 }))}
          ${field('f-reserve', S.reserve_label, num('f-reserve', { max: 1024 }))}
        </div>
        ${field('f-ramtype', S.ramtype_label, '<select id="f-ramtype"></select>')}
        <div class="grid2">
          ${field('f-disk', S.disk_label, num('f-disk', { max: 1000000 }))}
          ${field('f-disktype', S.disktype_label, `<select id="f-disktype"><option value="nvme">${esc(S.disk_nvme)}</option><option value="sata">${esc(S.disk_sata)}</option><option value="hdd">${esc(S.disk_hdd)}</option></select>`)}
        </div>
      </fieldset>
      <fieldset>
        <legend>${esc(S.run_legend)}</legend>
        ${field('f-ctx', S.ctx_label, `<input id="f-ctx" type="number" inputmode="numeric" min="256" max="1048576" step="256" list="ctx-list" required><datalist id="ctx-list">${ctxOptions}</datalist>`)}
        <div class="field"><span class="label" id="kv-label">${esc(S.kv_label)}</span>
          <div class="seg-control" role="radiogroup" aria-labelledby="kv-label">
            <label><input type="radio" name="kv" value="f16"><span>f16</span></label>
            <label><input type="radio" name="kv" value="q8_0"><span>q8_0</span></label>
            <label><input type="radio" name="kv" value="q4_0"><span>q4_0</span></label>
          </div>
        </div>
      </fieldset>
    </form>
    <section class="panel results" aria-labelledby="results-title" aria-live="polite">
      <h2 id="results-title" class="visually-hidden">${esc(S.results_title)}</h2>
      <p id="verdict" class="verdict" data-tone="ok">…</p>
      <p class="speed-label">${esc(S.speed_label)}</p>
      <p id="speed" class="speed num"></p>
      <p id="strategy" class="strategy"></p>
      <p id="ollama-compare" class="hint" hidden></p>
      <div id="bars" class="bars"></div>
      <ul class="legend" aria-hidden="true">
        <li><span class="swatch seg-weights"></span>${esc(S.seg_weights)}</li>
        <li><span class="swatch seg-kv"></span>${esc(S.seg_kv)}</li>
        <li><span class="swatch seg-compute"></span>${esc(S.seg_compute)}</li>
        <li><span class="swatch seg-reserve"></span>${esc(S.seg_reserve)}</li>
        <li id="legend-swap"><span class="swatch seg-swap"></span>${esc(S.seg_swap)}</li>
      </ul>
      <details class="table-view"><summary>${esc(S.table_toggle)}</summary>
        <table><thead><tr><th>${esc(S.table_part)}</th><th>${esc(S.table_where)}</th><th class="num">${esc(S.table_size)}</th></tr></thead><tbody id="table-body"></tbody></table>
      </details>
      <dl id="figures" class="figures"></dl>
      <ul id="warnings" class="warnings" hidden></ul>
      <p class="hint">${esc(S.speed_note)}</p>
      <button type="button" id="share" class="btn">${esc(P.share)}</button>
    </section>
  </div>
  <section class="panel commands" aria-labelledby="cmds-title">
    <h2 id="cmds-title">${esc(S.cmds_title)}</h2>
    <div class="tabs" role="tablist" aria-labelledby="cmds-title">
      <button type="button" role="tab" id="t-llama" aria-controls="cmd-llama" aria-selected="true">${esc(S.tab_llama)}</button>
      <button type="button" role="tab" id="t-ollama" aria-controls="cmd-ollama" aria-selected="false" tabindex="-1">${esc(S.tab_ollama)}</button>
      <button type="button" role="tab" id="t-linux" aria-controls="cmd-linux" aria-selected="false" tabindex="-1">${esc(S.tab_linux)}</button>
      <button type="button" role="tab" id="t-windows" aria-controls="cmd-windows" aria-selected="false" tabindex="-1">${esc(S.tab_windows)}</button>
      <button type="button" role="tab" id="t-macos" aria-controls="cmd-macos" aria-selected="false" tabindex="-1">${esc(S.tab_macos)}</button>
    </div>
    <div id="cmd-llama" role="tabpanel" aria-labelledby="t-llama" tabindex="0"></div>
    <div id="cmd-ollama" role="tabpanel" aria-labelledby="t-ollama" tabindex="0" hidden></div>
    <div id="cmd-linux" role="tabpanel" aria-labelledby="t-linux" tabindex="0" hidden></div>
    <div id="cmd-windows" role="tabpanel" aria-labelledby="t-windows" tabindex="0" hidden></div>
    <div id="cmd-macos" role="tabpanel" aria-labelledby="t-macos" tabindex="0" hidden></div>
  </section>
  <article class="article">
${P.article(e)}
${faq.map(([q, a]) => `<h3>${esc(q)}</h3>\n<p>${esc(a)}</p>`).join('\n')}
  </article>
</main>
<footer class="foot">
  <div class="wrap foot-in">
    <p>${esc(P.updated)} ${CAT.updated}. <a href="${REPO}">${esc(P.source)}</a></p>
    <p><a href="${P.serverUrl}">${esc(P.server)}</a></p>
  </div>
</footer>
</body>
</html>
`;
}

writeFileSync(new URL('index.html', root), page('en'));
mkdirSync(new URL('fr/', root), { recursive: true });
writeFileSync(new URL('fr/index.html', root), page('fr'));
console.log('wrote index.html and fr/index.html');
