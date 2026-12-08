// Writes index.html (English) and <lang>/index.html for every other language
// in PAGE (fr, de, es, it, pt, ru) from one template.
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
  de: {
    path: 'de/',
    title: 'LLM-VRAM-Offload-Rechner: Modell auf GPU, RAM und Festplatte aufteilen',
    desc: 'Ein lokales LLM betreiben, das größer ist als der VRAM. Plant die Aufteilung auf GPU, RAM und Festplatte, liefert Einstellungen für llama.cpp (-ngl, --n-cpu-moe) und Ollama, die Swap-Größe und eine ehrliche Schätzung in Tokens/s.',
    h1: 'LLM-VRAM-Offload-Rechner',
    lead: 'Betreiben Sie ein Modell, das größer ist als Ihre Grafikkarte oder sogar größer als Ihr RAM. Wählen Sie Modell und Rechner: Sie erhalten die Aufteilung zwischen VRAM, RAM und Festplatte, die Einstellungen für llama.cpp und Ollama, den nötigen Swap und eine ehrliche Geschwindigkeitsschätzung.',
    share: STRINGS.de.share,
    updated: 'Modellkatalog aktualisiert am',
    source: 'Quellcode und CLI auf GitHub (MIT)',
    server: 'Zu wenig Hardware? LLM-Server von ACLClouds',
    serverUrl: 'https://aclclouds.com/de/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>So funktioniert das Auslagern</h2>
<p>Ein Transformer ist ein Stapel gleichartiger Schichten. Für jedes Token liest die Laufzeitumgebung jedes Gewicht jeder Schicht einmal, dazu den KV-Cache (das Attention-Gedächtnis der Unterhaltung). Die Generierung ist daher durch die <strong>Speicherbandbreite</strong> begrenzt, nicht durch die Rechenleistung: Ein Token kostet ungefähr „gelesene Bytes an Gewichten“ geteilt durch „Bytes pro Sekunde, die der Speicher liefert“.</p>
<p>llama.cpp und Ollama können einen Teil der Schichten im VRAM halten und den Rest auf der CPU aus dem Arbeitsspeicher ausführen. In llama.cpp ist die Zahl der Schichten auf der GPU <code>-ngl</code> (<code>--n-gpu-layers</code>); die Ausgabeschicht zählt als eine, ein Modell mit 36 Schichten liegt also mit <code>-ngl 37</code> oder <code>-ngl all</code> komplett auf der GPU. In Ollama heißt derselbe Regler <code>num_gpu</code>. Die Schichten laufen nacheinander, also bestimmt der langsamste Speicher das Tempo: Eine GPU liest mit 300 bis 1.800 GB/s, DDR5 im Dual-Channel mit etwa 90 GB/s, eine NVMe-SSD bestenfalls mit 3 bis 7 GB/s.</p>
<h2>Warum sich MoE-Modelle so gut auslagern lassen</h2>
<p>In einem Mixture-of-Experts-Modell steckt der Großteil der Gewichte in „Experten“, und jedes Token nutzt nur wenige davon. gpt-oss 120B hat 128 Experten pro Schicht und nutzt 4; die Experten machen ${e.g120exp}&nbsp;% der Datei mit ${e.g120gb}&nbsp;GB aus, trotzdem liest ein Token nur etwa 5 Milliarden Parameter.</p>
<p>Die beste Aufteilung erfolgt deshalb nicht nach ganzen Schichten. Alles, was jedes Token braucht (Attention, gemeinsame Experten, Router, KV-Cache), bleibt auf der GPU, und die Experten-Tensoren wandern in den RAM, wo nur die wenigen ausgewählten Experten gelesen werden. llama.cpp macht das mit <code>--cpu-moe</code> (alle Experten im RAM) oder <code>--n-cpu-moe N</code> (Experten der ersten N Schichten im RAM, der Rest auf der GPU) oder mit dem älteren <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. Auf einer 24-GB-Karte mit 64&nbsp;GB DDR5 wird gpt-oss 120B mit <code>-ngl all --n-cpu-moe ${e.g120ncm}</code> auf etwa <strong>${e.g120moe}&nbsp;Tokens/s</strong> geschätzt, gegenüber ${e.g120dense}&nbsp;Tokens/s bei einer Aufteilung nach ganzen Schichten. Ollama teilt nur ganze Schichten auf.</p>
<h2>Wenn das Modell nicht in den RAM passt</h2>
<p>llama.cpp bindet die GGUF-Datei standardmäßig per mmap in den Speicher ein. Gewichte, die nicht in den RAM passen, gehen nicht verloren: Das Betriebssystem liest sie bei Bedarf erneut aus der Datei und verdrängt dafür andere. Das funktioniert, aber jedes Token wartet nun auf die Festplatte. Für DeepSeek-R1 671B (404&nbsp;GB) mit einer 24-GB-GPU und 128&nbsp;GB RAM bleiben etwa ${e.d671ovf}&nbsp;GiB auf der Festplatte: Die Schätzung liegt bei ${e.d671s}&nbsp;Tokens/s mit einer SATA-SSD und ${e.d671}&nbsp;Tokens/s mit NVMe. Brauchbar für Stapelverarbeitung, nicht für einen Chat.</p>
<p>Swap ist etwas anderes: Er nimmt Speicher auf, hinter dem keine Datei steht, etwa den KV-Cache, Rechenpuffer oder Gewichte, die ohne mmap geladen wurden (<code>--load-mode none</code>, manche Windows-Konfigurationen). Der Rechner schlägt eine Swap-Größe vor, die den gesamten Überlauf abdeckt, damit das System den Prozess nicht beendet, und warnt, wenn sogar der KV-Cache im Swap landen würde.</p>
<h2>Die Formel</h2>
<p>Tokens pro Sekunde ≈ 1 / Σ (pro Token gelesene Bytes auf einer Ebene ÷ effektive Bandbreite dieser Ebene), summiert über GPU, RAM und Festplatte. Die pro Token gelesenen Bytes sind die Gewichte außerhalb der Experten, plus die Experten-Gewichte × (genutzte Experten ÷ Experten insgesamt), plus der KV-Cache bis zum aktuellen Kontext. Die effektive Bandbreite ist der Datenblattwert × 55 bis 80&nbsp;% bei GPUs und 50 bis 75&nbsp;% bei RAM; bei Laufwerken liegt die Spanne bei 1,5 bis 5&nbsp;GB/s (NVMe), 0,3 bis 0,5 (SATA-SSD) und 0,05 bis 0,15 (Festplatte). Das untere Ende der Spanne geht von einem vollen Kontext aus, das obere von einem leeren.</p>
<p>Die Tensorgrößen stammen aus den echten GGUF-Headern der Dateien in der Ollama-Bibliothek (Zahl der Schichten, Experten, Form der Attention, Sliding-Window-Schichten, rekurrenter Zustand), daher sind die Speicherwerte für diese Dateien exakt. Rechenpuffer sind geschätzt. Die Geschwindigkeit ist eine Schätzung: Sie ignoriert die Prompt-Verarbeitung, PCIe-Transfers, NUMA und CPU-Grenzen, verstehen Sie sie also als Größenordnung.</p>
<h2>Häufige Fragen</h2>
`,
    faq: (e) => [
      ['Kann ich ein Modell betreiben, das größer ist als mein VRAM?', `Ja. llama.cpp und Ollama halten einen Teil des Modells im VRAM und führen den Rest auf der CPU aus dem Arbeitsspeicher aus. Das Tempo sinkt, weil RAM 10- bis 20-mal langsamer ist als VRAM, aber ein Mixture-of-Experts-Modell wie gpt-oss 120B erreicht auf einer 24-GB-Karte mit 64 GB DDR5 noch etwa ${e.g120moe} Tokens/s, wenn nur seine Experten in den RAM verschoben werden.`],
      ['Kann ich ein Modell betreiben, das größer ist als mein RAM?', `Ja, von der Festplatte, langsam. llama.cpp bindet die Modelldatei per mmap ein, also wird der Teil, der nicht in den RAM passt, für jedes Token erneut von der SSD gelesen. DeepSeek-R1 671B mit 128 GB RAM und einer NVMe-SSD wird auf ${e.d671} Tokens/s geschätzt. Swap brauchen Sie nur für Speicher ohne zugrunde liegende Datei; der Rechner sagt Ihnen, wie viel.`],
      ['Was ist der Unterschied zwischen -ngl und --n-cpu-moe?', '-ngl legt fest, wie viele ganze Schichten auf der GPU liegen. --n-cpu-moe N hält die Experten-Gewichte der ersten N Schichten im RAM, während ihre Attention auf der GPU bleibt. Bei MoE-Modellen ist -ngl all mit --n-cpu-moe meist deutlich schneller als ein niedrigeres -ngl, weil jedes Token die Attention-Gewichte braucht, aber nur wenige Experten.'],
      ['Hilft ein quantisierter KV-Cache?', `Er halbiert (q8_0) oder viertelt (q4_0) den KV-Cache und schafft so Platz für mehr Schichten auf der GPU. Für Qwen3 32B mit 32K Kontext auf einer 24-GB-Karte belegt der f16-Cache ${e.kvf16} GiB und der q8_0-Cache ${e.kvq8} GiB, wodurch die Schätzung von ${e.q32f16} auf ${e.q32q8} Tokens/s steigt. Dafür ist Flash Attention nötig; q8_0 ist nahezu verlustfrei, q4_0 kostet mehr Qualität.`],
      ['Wie genau ist die Schätzung in Tokens/s?', 'Es ist ein Bandbreitenmodell, kein Benchmark: Bei der Generierungsgeschwindigkeit liegt es meist innerhalb eines Faktors zwei. Es berücksichtigt weder die Prompt-Verarbeitung noch Batching mit mehreren Nutzern, durch PCIe begrenzte Systeme oder CPUs, die zu langsam sind, um ihre RAM-Bandbreite auszuschöpfen. Die Speichergrößen der Katalogmodelle stammen aus den echten GGUF-Dateien und sind viel genauer.'],
      ['Gibt es eine Version für die Kommandozeile?', 'Ja: offload.py, eine einzelne Python-Datei ohne Abhängigkeiten. Sie führt dieselbe Berechnung aus, liest GPU, RAM und Festplatte aus, analysiert eine GGUF-Datei für die exakten Tensorgrößen und kann nach Rückfrage eine Swap-Datei unter Linux anlegen.'],
    ],
  },
  es: {
    path: 'es/',
    title: 'Calculadora de offload de VRAM para LLM: reparte un modelo entre GPU, RAM y disco',
    desc: 'Ejecuta un LLM local más grande que tu VRAM. Planifica el reparto entre GPU, RAM y disco, obtén los ajustes de llama.cpp (-ngl, --n-cpu-moe) y Ollama, el tamaño de swap y una estimación honesta de tokens/s.',
    h1: 'Calculadora de offload de VRAM para LLM',
    lead: 'Ejecuta un modelo más grande que tu tarjeta gráfica, o incluso más grande que tu RAM. Elige un modelo y tu equipo: obtienes el reparto entre VRAM, RAM y disco, los ajustes de llama.cpp y Ollama, el swap que hay que añadir y una estimación honesta de la velocidad.',
    share: STRINGS.es.share,
    updated: 'Catálogo de modelos actualizado el',
    source: 'Código fuente y CLI en GitHub (MIT)',
    server: '¿No tienes suficiente hardware? Servidores LLM de ACLClouds',
    serverUrl: 'https://aclclouds.com/es/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>Cómo funciona el offload</h2>
<p>Un transformer es una pila de capas idénticas. Para producir un token, el motor lee una vez cada peso de cada capa, más la caché KV (la memoria de atención de la conversación). Por eso la generación está limitada por el <strong>ancho de banda de la memoria</strong>, no por el cálculo: cada token cuesta aproximadamente «bytes de pesos leídos» divididos entre «bytes por segundo que entrega la memoria».</p>
<p>llama.cpp y Ollama pueden mantener algunas capas en la VRAM y ejecutar el resto en la CPU desde la RAM del sistema. En llama.cpp el número de capas en la GPU es <code>-ngl</code> (<code>--n-gpu-layers</code>); la capa de salida cuenta como una, así que un modelo de 36 capas queda entero en la GPU con <code>-ngl 37</code> o <code>-ngl all</code>. En Ollama el mismo ajuste es el parámetro <code>num_gpu</code>. Las capas se ejecutan una tras otra, así que manda la memoria más lenta: una GPU lee a entre 300 y 1800 GB/s, la DDR5 de doble canal a unos 90 GB/s y un SSD NVMe a entre 3 y 7 GB/s como mucho.</p>
<h2>Por qué los modelos MoE se descargan tan bien</h2>
<p>En un modelo mixture of experts la mayoría de los pesos están en «expertos», y cada token solo usa unos pocos. gpt-oss 120B tiene 128 expertos por capa y usa 4; sus expertos son el ${e.g120exp}&nbsp;% del archivo de ${e.g120gb}&nbsp;GB, pero un token solo lee unos 5000 millones de parámetros.</p>
<p>Por eso el mejor reparto no es por capas enteras. Se deja en la GPU todo lo que necesita cada token (atención, expertos compartidos, router, caché KV) y se mueven los tensores de expertos a la RAM, donde solo se leen los pocos expertos elegidos. llama.cpp lo hace con <code>--cpu-moe</code> (todos los expertos en la RAM) o <code>--n-cpu-moe N</code> (expertos de las N primeras capas en la RAM, el resto en la GPU), o con el antiguo <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. En una tarjeta de 24&nbsp;GB con 64&nbsp;GB de DDR5, gpt-oss 120B se estima en unos <strong>${e.g120moe}&nbsp;tokens/s</strong> con <code>-ngl all --n-cpu-moe ${e.g120ncm}</code>, frente a ${e.g120dense}&nbsp;tokens/s repartiendo por capas enteras. Ollama solo reparte capas enteras.</p>
<h2>Cuando el modelo no cabe en la RAM</h2>
<p>llama.cpp mapea el archivo GGUF en memoria (mmap) por defecto. Los pesos que no caben en la RAM no se pierden: el sistema operativo los vuelve a leer del archivo cuando hacen falta y desaloja otros para hacer sitio. Funciona, pero cada token espera al disco. Para DeepSeek-R1 671B (404&nbsp;GB) con una GPU de 24&nbsp;GB y 128&nbsp;GB de RAM, unos ${e.d671ovf}&nbsp;GiB se quedan en el disco: la estimación es de ${e.d671s}&nbsp;tokens/s en un SSD SATA y ${e.d671}&nbsp;tokens/s en NVMe. Sirve para un trabajo por lotes, no para chatear.</p>
<p>El swap es otra cosa: guarda la memoria que no está respaldada por un archivo, como la caché KV, los búferes de cálculo o los pesos cargados sin mmap (<code>--load-mode none</code>, algunas configuraciones de Windows). La calculadora sugiere un tamaño de swap que cubre todo el desbordamiento para que el sistema no mate el proceso, y avisa cuando incluso la caché KV acabaría en el swap.</p>
<h2>La fórmula</h2>
<p>Tokens por segundo ≈ 1 / Σ (bytes leídos por token en un nivel ÷ ancho de banda efectivo de ese nivel), sumado sobre GPU, RAM y disco. Los bytes leídos por token son los pesos que no son de expertos, más los pesos de expertos × (expertos usados ÷ expertos totales), más la caché KV hasta el contexto actual. El ancho de banda efectivo es la cifra del fabricante × 55 a 80&nbsp;% para las GPU y 50 a 75&nbsp;% para la RAM; para los discos el rango es de 1,5 a 5&nbsp;GB/s (NVMe), 0,3 a 0,5 (SSD SATA) y 0,05 a 0,15 (disco duro). El extremo bajo del rango supone un contexto lleno y el alto uno vacío.</p>
<p>Los tamaños de los tensores salen de las cabeceras GGUF reales de los archivos de la biblioteca de Ollama (número de capas, expertos, forma de la atención, capas de ventana deslizante, estado recurrente), así que las cifras de memoria son exactas para esos archivos. Los búferes de cálculo son estimados. La velocidad es una estimación: ignora el procesamiento del prompt, las transferencias PCIe, NUMA y los límites de la CPU, así que tómala como un orden de magnitud.</p>
<h2>Preguntas frecuentes</h2>
`,
    faq: (e) => [
      ['¿Puedo ejecutar un modelo más grande que mi VRAM?', `Sí. llama.cpp y Ollama mantienen parte del modelo en la VRAM y ejecutan el resto desde la RAM del sistema en la CPU. La velocidad baja porque la RAM es entre 10 y 20 veces más lenta que la VRAM, pero un modelo mixture of experts como gpt-oss 120B sigue alcanzando unos ${e.g120moe} tokens/s en una tarjeta de 24 GB con 64 GB de DDR5 cuando solo se mueven sus expertos a la RAM.`],
      ['¿Puedo ejecutar un modelo más grande que mi RAM?', `Sí, desde el disco y despacio. llama.cpp mapea el archivo del modelo en memoria, así que la parte que no cabe en la RAM se vuelve a leer del SSD en cada token. DeepSeek-R1 671B con 128 GB de RAM y un SSD NVMe se estima en ${e.d671} tokens/s. Añade swap solo para la memoria que no está respaldada por un archivo; la calculadora te dice cuánto.`],
      ['¿Qué diferencia hay entre -ngl y --n-cpu-moe?', '-ngl fija cuántas capas enteras van en la GPU. --n-cpu-moe N mantiene en la RAM los pesos de expertos de las N primeras capas, mientras su atención se queda en la GPU. En los modelos MoE, -ngl all con --n-cpu-moe suele ser mucho más rápido que un -ngl más bajo, porque cada token usa los pesos de atención pero solo unos pocos expertos.'],
      ['¿Ayuda una caché KV cuantizada?', `Reduce la caché KV a la mitad (q8_0) o a la cuarta parte (q4_0), lo que deja sitio para más capas en la GPU. Para Qwen3 32B con un contexto de 32K en una tarjeta de 24 GB, la caché f16 ocupa ${e.kvf16} GiB y la q8_0 ${e.kvq8} GiB, lo que sube la estimación de ${e.q32f16} a ${e.q32q8} tokens/s. Requiere flash attention; q8_0 es casi sin pérdida, q4_0 cuesta más calidad.`],
      ['¿Qué precisión tiene la estimación de tokens/s?', 'Es un modelo de ancho de banda, no un benchmark: suele acertar dentro de un factor de dos en la velocidad de generación. No cubre el procesamiento del prompt, el procesamiento por lotes con varios usuarios, los equipos limitados por PCIe ni las CPU demasiado lentas para aprovechar el ancho de banda de su RAM. Los tamaños de memoria de los modelos del catálogo salen de los archivos GGUF reales y son mucho más precisos.'],
      ['¿Hay una versión de línea de comandos?', 'Sí: offload.py, un único archivo Python sin dependencias. Hace el mismo cálculo, lee tu GPU, tu RAM y tu disco, analiza un archivo GGUF para usar el tamaño exacto de sus tensores y puede crear un archivo de swap en Linux tras pedir confirmación.'],
    ],
  },
  it: {
    path: 'it/',
    title: 'Calcolatore di offload della VRAM per LLM: dividi un modello tra GPU, RAM e disco',
    desc: 'Esegui un LLM locale più grande della tua VRAM. Pianifica la divisione tra GPU, RAM e disco, ottieni le impostazioni di llama.cpp (-ngl, --n-cpu-moe) e Ollama, la dimensione dello swap e una stima onesta dei token/s.',
    h1: 'Calcolatore di offload della VRAM per LLM',
    lead: 'Esegui un modello più grande della tua scheda grafica, o persino più grande della tua RAM. Scegli un modello e il tuo computer: ottieni la divisione tra VRAM, RAM e disco, le impostazioni di llama.cpp e Ollama, lo swap da aggiungere e una stima onesta della velocità.',
    share: STRINGS.it.share,
    updated: 'Catalogo dei modelli aggiornato il',
    source: 'Codice sorgente e CLI su GitHub (MIT)',
    server: 'Hardware insufficiente? Server LLM di ACLClouds',
    serverUrl: 'https://aclclouds.com/it/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>Come funziona l’offload</h2>
<p>Un transformer è una pila di layer identici. Per produrre un token, il motore legge una volta ogni peso di ogni layer, più la cache KV (la memoria di attenzione della conversazione). La generazione è quindi limitata dalla <strong>banda della memoria</strong>, non dal calcolo: ogni token costa all’incirca «byte di pesi letti» diviso «byte al secondo che la memoria riesce a fornire».</p>
<p>llama.cpp e Ollama possono tenere alcuni layer nella VRAM ed eseguire il resto sulla CPU dalla RAM di sistema. In llama.cpp il numero di layer sulla GPU è <code>-ngl</code> (<code>--n-gpu-layers</code>); il layer di output conta come uno, quindi un modello con 36 layer è tutto sulla GPU con <code>-ngl 37</code> o <code>-ngl all</code>. In Ollama la stessa manopola è il parametro <code>num_gpu</code>. I layer vengono eseguiti uno dopo l’altro, quindi comanda la memoria più lenta: una GPU legge a 300-1.800 GB/s, la DDR5 dual channel a circa 90 GB/s, un SSD NVMe a 3-7 GB/s nel migliore dei casi.</p>
<h2>Perché i modelli MoE si scaricano così bene</h2>
<p>In un modello mixture of experts la maggior parte dei pesi sta negli «esperti», e ogni token ne usa solo pochi. gpt-oss 120B ha 128 esperti per layer e ne usa 4; i suoi esperti sono il ${e.g120exp}&nbsp;% del file da ${e.g120gb}&nbsp;GB, eppure un token legge solo circa 5 miliardi di parametri.</p>
<p>La divisione migliore quindi non è per layer interi. Si tiene sulla GPU tutto ciò che serve a ogni token (attenzione, esperti condivisi, router, cache KV) e si spostano i tensori degli esperti nella RAM, dove vengono letti solo i pochi esperti scelti. llama.cpp lo fa con <code>--cpu-moe</code> (tutti gli esperti nella RAM) o <code>--n-cpu-moe N</code> (esperti dei primi N layer nella RAM, il resto sulla GPU), oppure con il vecchio <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. Su una scheda da 24&nbsp;GB con 64&nbsp;GB di DDR5, gpt-oss 120B è stimato a circa <strong>${e.g120moe}&nbsp;token/s</strong> con <code>-ngl all --n-cpu-moe ${e.g120ncm}</code>, contro ${e.g120dense}&nbsp;token/s dividendo per layer interi. Ollama divide solo layer interi.</p>
<h2>Quando il modello non sta nella RAM</h2>
<p>Per impostazione predefinita llama.cpp mappa in memoria il file GGUF (mmap). I pesi che non stanno nella RAM non vanno persi: il sistema operativo li rilegge dal file quando servono e ne espelle altri per fare spazio. Funziona, ma ogni token ora aspetta il disco. Per DeepSeek-R1 671B (404&nbsp;GB) con una GPU da 24&nbsp;GB e 128&nbsp;GB di RAM, circa ${e.d671ovf}&nbsp;GiB restano sul disco: la stima è di ${e.d671s}&nbsp;token/s su un SSD SATA e ${e.d671}&nbsp;token/s su NVMe. Va bene per un lavoro batch, non per una chat.</p>
<p>Lo swap è un’altra cosa: contiene la memoria che non è legata a un file, come la cache KV, i buffer di calcolo o i pesi caricati senza mmap (<code>--load-mode none</code>, alcune configurazioni Windows). Il calcolatore suggerisce una dimensione dello swap che copre tutto l’eccesso, così il sistema non termina il processo, e avvisa quando persino la cache KV finirebbe nello swap.</p>
<h2>La formula</h2>
<p>Token al secondo ≈ 1 / Σ (byte letti per token su un livello ÷ banda effettiva di quel livello), sommato su GPU, RAM e disco. I byte letti per token sono i pesi non degli esperti, più i pesi degli esperti × (esperti usati ÷ esperti totali), più la cache KV fino al contesto attuale. La banda effettiva è il valore di targa × 55-80&nbsp;% per le GPU e 50-75&nbsp;% per la RAM; per i dischi l’intervallo è 1,5-5&nbsp;GB/s (NVMe), 0,3-0,5 (SSD SATA) e 0,05-0,15 (disco rigido). L’estremo basso dell’intervallo presuppone un contesto pieno, quello alto un contesto vuoto.</p>
<p>Le dimensioni dei tensori vengono dagli header GGUF reali dei file della libreria di Ollama (numero di layer, esperti, forma dell’attenzione, layer a finestra scorrevole, stato ricorrente), quindi i valori di memoria sono esatti per quei file. I buffer di calcolo sono stimati. La velocità è una stima: ignora l’elaborazione del prompt, i trasferimenti PCIe, NUMA e i limiti della CPU, quindi consideratela un ordine di grandezza.</p>
<h2>Domande frequenti</h2>
`,
    faq: (e) => [
      ['Posso eseguire un modello più grande della mia VRAM?', `Sì. llama.cpp e Ollama tengono parte del modello nella VRAM ed eseguono il resto dalla RAM di sistema sulla CPU. La velocità cala perché la RAM è da 10 a 20 volte più lenta della VRAM, ma un modello mixture of experts come gpt-oss 120B raggiunge ancora circa ${e.g120moe} token/s su una scheda da 24 GB con 64 GB di DDR5 quando si spostano nella RAM solo i suoi esperti.`],
      ['Posso eseguire un modello più grande della mia RAM?', `Sì, dal disco, lentamente. llama.cpp mappa in memoria il file del modello, quindi la parte che non sta nella RAM viene riletta dall’SSD a ogni token. DeepSeek-R1 671B con 128 GB di RAM e un SSD NVMe è stimato a ${e.d671} token/s. Aggiungi swap solo per la memoria non legata a un file; il calcolatore ti dice quanto.`],
      ['Che differenza c’è tra -ngl e --n-cpu-moe?', '-ngl imposta quanti layer interi stanno sulla GPU. --n-cpu-moe N tiene nella RAM i pesi degli esperti dei primi N layer, mentre la loro attenzione resta sulla GPU. Per i modelli MoE, -ngl all con --n-cpu-moe è di solito molto più veloce di un -ngl più basso, perché ogni token usa i pesi di attenzione ma solo pochi esperti.'],
      ['Una cache KV quantizzata aiuta?', `Dimezza (q8_0) o riduce a un quarto (q4_0) la cache KV, liberando spazio per più layer sulla GPU. Per Qwen3 32B con un contesto di 32K su una scheda da 24 GB, la cache f16 occupa ${e.kvf16} GiB e quella q8_0 ${e.kvq8} GiB, e la stima passa da ${e.q32f16} a ${e.q32q8} token/s. Richiede flash attention; q8_0 è quasi senza perdite, q4_0 costa più qualità.`],
      ['Quanto è precisa la stima dei token/s?', 'È un modello basato sulla banda, non un benchmark: di solito resta entro un fattore due per la velocità di generazione. Non copre l’elaborazione del prompt, il batching con più utenti, le configurazioni limitate dal PCIe né le CPU troppo lente per sfruttare la banda della loro RAM. Le dimensioni di memoria dei modelli del catalogo vengono dai file GGUF reali e sono molto più precise.'],
      ['Esiste una versione a riga di comando?', 'Sì: offload.py, un unico file Python senza dipendenze. Fa lo stesso calcolo, rileva GPU, RAM e disco, analizza un file GGUF per usare le dimensioni esatte dei tensori e può creare un file di swap su Linux dopo aver chiesto conferma.'],
    ],
  },
  pt: {
    path: 'pt/',
    title: 'Calculadora de offload de VRAM para LLM: divida um modelo entre GPU, RAM e disco',
    desc: 'Execute um LLM local maior do que a sua VRAM. Planeie a divisão entre GPU, RAM e disco, obtenha as definições do llama.cpp (-ngl, --n-cpu-moe) e do Ollama, o tamanho do swap e uma estimativa honesta de tokens/s.',
    h1: 'Calculadora de offload de VRAM para LLM',
    lead: 'Execute um modelo maior do que a sua placa gráfica, ou até maior do que a sua RAM. Escolha um modelo e a sua máquina: obtém a divisão entre VRAM, RAM e disco, as definições do llama.cpp e do Ollama, o swap a adicionar e uma estimativa honesta da velocidade.',
    share: STRINGS.pt.share,
    updated: 'Catálogo de modelos atualizado em',
    source: 'Código-fonte e CLI no GitHub (MIT)',
    server: 'Hardware insuficiente? Servidores LLM da ACLClouds',
    serverUrl: 'https://aclclouds.com/pt/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>Como funciona o offload</h2>
<p>Um transformer é uma pilha de camadas idênticas. Para produzir um token, o motor lê uma vez cada peso de cada camada, mais a cache KV (a memória de atenção da conversa). Por isso a geração é limitada pela <strong>largura de banda da memória</strong>, não pelo cálculo: cada token custa aproximadamente «bytes de pesos lidos» a dividir por «bytes por segundo que a memória consegue fornecer».</p>
<p>O llama.cpp e o Ollama podem manter algumas camadas na VRAM e executar o resto na CPU a partir da RAM do sistema. No llama.cpp o número de camadas na GPU é <code>-ngl</code> (<code>--n-gpu-layers</code>); a camada de saída conta como uma, por isso um modelo com 36 camadas fica todo na GPU com <code>-ngl 37</code> ou <code>-ngl all</code>. No Ollama o mesmo ajuste é o parâmetro <code>num_gpu</code>. As camadas correm uma após a outra, por isso é a memória mais lenta que manda: uma GPU lê a 300 a 1800 GB/s, a DDR5 em dual channel a cerca de 90 GB/s, um SSD NVMe a 3 a 7 GB/s no melhor dos casos.</p>
<h2>Porque é que os modelos MoE se descarregam tão bem</h2>
<p>Num modelo mixture of experts a maior parte dos pesos está em «especialistas», e cada token só usa alguns deles. O gpt-oss 120B tem 128 especialistas por camada e usa 4; os especialistas são ${e.g120exp}&nbsp;% do ficheiro de ${e.g120gb}&nbsp;GB, mas um token só lê cerca de 5 mil milhões de parâmetros.</p>
<p>Por isso a melhor divisão não é por camadas inteiras. Mantém-se na GPU tudo o que cada token precisa (atenção, especialistas partilhados, router, cache KV) e passam-se os tensores de especialistas para a RAM, onde só são lidos os poucos especialistas escolhidos. O llama.cpp faz isto com <code>--cpu-moe</code> (todos os especialistas na RAM) ou <code>--n-cpu-moe N</code> (especialistas das primeiras N camadas na RAM, o resto na GPU), ou com o antigo <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. Numa placa de 24&nbsp;GB com 64&nbsp;GB de DDR5, o gpt-oss 120B é estimado em cerca de <strong>${e.g120moe}&nbsp;tokens/s</strong> com <code>-ngl all --n-cpu-moe ${e.g120ncm}</code>, contra ${e.g120dense}&nbsp;tokens/s ao dividir por camadas inteiras. O Ollama só divide camadas inteiras.</p>
<h2>Quando o modelo não cabe na RAM</h2>
<p>Por predefinição, o llama.cpp mapeia o ficheiro GGUF em memória (mmap). Os pesos que não cabem na RAM não se perdem: o sistema operativo volta a lê-los do ficheiro quando são precisos e expulsa outros para abrir espaço. Funciona, mas cada token passa a esperar pelo disco. Para o DeepSeek-R1 671B (404&nbsp;GB) com uma GPU de 24&nbsp;GB e 128&nbsp;GB de RAM, cerca de ${e.d671ovf}&nbsp;GiB ficam no disco: a estimativa é de ${e.d671s}&nbsp;tokens/s num SSD SATA e ${e.d671}&nbsp;tokens/s em NVMe. Serve para um trabalho em lote, não para conversar.</p>
<p>O swap é outra coisa: guarda a memória que não está associada a um ficheiro, como a cache KV, os buffers de cálculo ou pesos carregados sem mmap (<code>--load-mode none</code>, algumas configurações Windows). A calculadora sugere um tamanho de swap que cobre todo o excesso, para que o sistema não termine o processo, e avisa quando até a cache KV iria parar ao swap.</p>
<h2>A fórmula</h2>
<p>Tokens por segundo ≈ 1 / Σ (bytes lidos por token num nível ÷ largura de banda efetiva desse nível), somado sobre GPU, RAM e disco. Os bytes lidos por token são os pesos fora dos especialistas, mais os pesos dos especialistas × (especialistas usados ÷ especialistas no total), mais a cache KV até ao contexto atual. A largura de banda efetiva é o valor do fabricante × 55 a 80&nbsp;% para GPUs e 50 a 75&nbsp;% para RAM; para discos o intervalo é de 1,5 a 5&nbsp;GB/s (NVMe), 0,3 a 0,5 (SSD SATA) e 0,05 a 0,15 (disco rígido). O limite inferior do intervalo assume um contexto cheio, o superior um contexto vazio.</p>
<p>Os tamanhos dos tensores vêm dos cabeçalhos GGUF reais dos ficheiros da biblioteca do Ollama (número de camadas, especialistas, forma da atenção, camadas de janela deslizante, estado recorrente), por isso os valores de memória são exatos para esses ficheiros. Os buffers de cálculo são estimados. A velocidade é uma estimativa: ignora o processamento do prompt, as transferências PCIe, NUMA e os limites da CPU, por isso trate-a como uma ordem de grandeza.</p>
<h2>Perguntas frequentes</h2>
`,
    faq: (e) => [
      ['Posso executar um modelo maior do que a minha VRAM?', `Sim. O llama.cpp e o Ollama mantêm parte do modelo na VRAM e executam o resto a partir da RAM do sistema, na CPU. A velocidade desce porque a RAM é 10 a 20 vezes mais lenta do que a VRAM, mas um modelo mixture of experts como o gpt-oss 120B ainda chega a cerca de ${e.g120moe} tokens/s numa placa de 24 GB com 64 GB de DDR5 quando só os especialistas passam para a RAM.`],
      ['Posso executar um modelo maior do que a minha RAM?', `Sim, a partir do disco, devagar. O llama.cpp mapeia o ficheiro do modelo em memória, por isso a parte que não cabe na RAM é relida do SSD a cada token. O DeepSeek-R1 671B com 128 GB de RAM e um SSD NVMe é estimado em ${e.d671} tokens/s. Adicione swap só para memória que não está associada a um ficheiro; a calculadora diz quanto.`],
      ['Qual é a diferença entre -ngl e --n-cpu-moe?', '-ngl define quantas camadas inteiras ficam na GPU. --n-cpu-moe N mantém na RAM os pesos dos especialistas das primeiras N camadas, enquanto a atenção delas fica na GPU. Em modelos MoE, -ngl all com --n-cpu-moe costuma ser muito mais rápido do que um -ngl mais baixo, porque cada token usa os pesos de atenção mas só alguns especialistas.'],
      ['Uma cache KV quantizada ajuda?', `Reduz a cache KV para metade (q8_0) ou para um quarto (q4_0), o que liberta espaço para mais camadas na GPU. Para o Qwen3 32B com um contexto de 32K numa placa de 24 GB, a cache f16 ocupa ${e.kvf16} GiB e a q8_0 ${e.kvq8} GiB, o que faz a estimativa passar de ${e.q32f16} para ${e.q32q8} tokens/s. Requer flash attention; q8_0 é quase sem perdas, q4_0 custa mais qualidade.`],
      ['Qual é a precisão da estimativa de tokens/s?', 'É um modelo de largura de banda, não um benchmark: normalmente fica dentro de um fator de dois para a velocidade de geração. Não cobre o processamento do prompt, o processamento em lote com vários utilizadores, configurações limitadas pelo PCIe nem CPUs demasiado lentas para aproveitar a largura de banda da RAM. Os tamanhos de memória dos modelos do catálogo vêm dos ficheiros GGUF reais e são muito mais precisos.'],
      ['Existe uma versão de linha de comandos?', 'Sim: offload.py, um único ficheiro Python sem dependências. Faz o mesmo cálculo, lê a sua GPU, RAM e disco, analisa um ficheiro GGUF para usar o tamanho exato dos tensores e pode criar um ficheiro de swap no Linux depois de pedir confirmação.'],
    ],
  },
  ru: {
    path: 'ru/',
    title: 'Калькулятор выгрузки LLM из VRAM: делим модель между GPU, RAM и диском',
    desc: 'Запустите локальную LLM, которая больше вашей VRAM. Расчёт разделения между GPU, RAM и диском, настройки llama.cpp (-ngl, --n-cpu-moe) и Ollama, размер swap и честная оценка скорости в токенах/с.',
    h1: 'Калькулятор выгрузки LLM из VRAM',
    lead: 'Запустите модель, которая больше вашей видеокарты или даже больше оперативной памяти. Выберите модель и свой компьютер: вы получите разделение между VRAM, RAM и диском, настройки llama.cpp и Ollama, нужный объём swap и честную оценку скорости.',
    share: STRINGS.ru.share,
    updated: 'Каталог моделей обновлён',
    source: 'Исходный код и CLI на GitHub (MIT)',
    server: 'Не хватает железа? LLM-серверы ACLClouds',
    serverUrl: 'https://aclclouds.com/ru/vps/llm?utm_source=github&utm_campaign=llm-vram-offload',
    article: (e) => `
<h2>Как работает выгрузка</h2>
<p>Трансформер — это стопка одинаковых слоёв. Чтобы выдать один токен, движок один раз читает каждый вес каждого слоя и ещё KV-кэш (память внимания для текущего диалога). Поэтому генерацию ограничивает <strong>пропускная способность памяти</strong>, а не вычисления: каждый токен стоит примерно «прочитанные байты весов», делённые на «байты в секунду, которые выдаёт память».</p>
<p>llama.cpp и Ollama умеют держать часть слоёв в VRAM, а остальные выполнять на CPU из оперативной памяти. В llama.cpp число слоёв на GPU задаёт <code>-ngl</code> (<code>--n-gpu-layers</code>); выходной слой считается за один, так что модель из 36 слоёв целиком попадает на GPU при <code>-ngl 37</code> или <code>-ngl all</code>. В Ollama за это отвечает параметр <code>num_gpu</code>. Слои выполняются по очереди, поэтому всё решает самая медленная память: GPU читает со скоростью от 300 до 1800 GB/s, двухканальная DDR5 — около 90 GB/s, NVMe SSD — в лучшем случае от 3 до 7 GB/s.</p>
<h2>Почему MoE-модели так хорошо выгружаются</h2>
<p>В модели mixture of experts большая часть весов находится в «экспертах», и каждый токен использует лишь несколько из них. У gpt-oss 120B 128 экспертов на слой, а используются 4; эксперты занимают ${e.g120exp}&nbsp;% файла размером ${e.g120gb}&nbsp;GB, но на один токен читается лишь около 5 миллиардов параметров.</p>
<p>Поэтому лучше делить модель не целыми слоями. Всё, что нужно каждому токену (attention, общие эксперты, роутер, KV-кэш), остаётся на GPU, а тензоры экспертов переезжают в RAM, где читаются только несколько выбранных экспертов. В llama.cpp для этого есть <code>--cpu-moe</code> (все эксперты в RAM) или <code>--n-cpu-moe N</code> (эксперты первых N слоёв в RAM, остальное на GPU), а также старый вариант <code>-ot "\\.ffn_.*_exps\\.=CPU"</code>. На карте с 24&nbsp;GB и 64&nbsp;GB DDR5 скорость gpt-oss 120B оценивается примерно в <strong>${e.g120moe}&nbsp;токенов/с</strong> с <code>-ngl all --n-cpu-moe ${e.g120ncm}</code> против ${e.g120dense}&nbsp;токенов/с при делении целыми слоями. Ollama делит только целыми слоями.</p>
<h2>Когда модель не помещается в RAM</h2>
<p>По умолчанию llama.cpp отображает файл GGUF в память (mmap). Веса, которые не поместились в RAM, не теряются: операционная система снова читает их из файла, когда они нужны, и вытесняет другие, чтобы освободить место. Это работает, но теперь каждый токен ждёт диск. Для DeepSeek-R1 671B (404&nbsp;GB) с GPU на 24&nbsp;GB и 128&nbsp;GB RAM на диске остаётся около ${e.d671ovf}&nbsp;GiB: оценка — ${e.d671s}&nbsp;токенов/с на SATA SSD и ${e.d671}&nbsp;токенов/с на NVMe. Годится для пакетной обработки, но не для чата.</p>
<p>Swap — это другое: в нём хранится память, не связанная с файлом, например KV-кэш, буферы вычислений или веса, загруженные без mmap (<code>--load-mode none</code>, некоторые конфигурации Windows). Калькулятор предлагает размер swap, покрывающий всё переполнение, чтобы система не завершила процесс, и предупреждает, если даже KV-кэш окажется в swap.</p>
<h2>Формула</h2>
<p>Токенов в секунду ≈ 1 / Σ (байты, читаемые на токен с уровня ÷ эффективная пропускная способность этого уровня), сумма по GPU, RAM и диску. Байты на токен — это веса вне экспертов, плюс веса экспертов × (используемые эксперты ÷ всего экспертов), плюс KV-кэш до текущей длины контекста. Эффективная пропускная способность — паспортное значение × 55–80&nbsp;% для GPU и 50–75&nbsp;% для RAM; для дисков диапазон от 1,5 до 5&nbsp;GB/s (NVMe), от 0,3 до 0,5 (SATA SSD) и от 0,05 до 0,15 (жёсткий диск). Нижняя граница диапазона соответствует полному контексту, верхняя — пустому.</p>
<p>Размеры тензоров взяты из настоящих заголовков GGUF файлов библиотеки Ollama (число слоёв, эксперты, форма attention, слои со скользящим окном, рекуррентное состояние), поэтому объёмы памяти для этих файлов точные. Буферы вычислений оценены. Скорость — это оценка: она не учитывает обработку промпта, передачу по PCIe, NUMA и ограничения CPU, так что воспринимайте её как порядок величины.</p>
<h2>Частые вопросы</h2>
`,
    faq: (e) => [
      ['Можно ли запустить модель больше моей VRAM?', `Да. llama.cpp и Ollama держат часть модели в VRAM, а остальное выполняют на CPU из оперативной памяти. Скорость падает, потому что RAM в 10–20 раз медленнее VRAM, но модель mixture of experts вроде gpt-oss 120B всё равно выдаёт около ${e.g120moe} токенов/с на карте с 24 GB и 64 GB DDR5, если в RAM вынести только её экспертов.`],
      ['Можно ли запустить модель больше моей RAM?', `Да, с диска и медленно. llama.cpp отображает файл модели в память, поэтому часть, которая не помещается в RAM, перечитывается с SSD на каждом токене. Для DeepSeek-R1 671B со 128 GB RAM и NVMe SSD оценка — ${e.d671} токенов/с. Swap нужен только для памяти, не связанной с файлом; калькулятор подскажет, сколько добавить.`],
      ['Чем -ngl отличается от --n-cpu-moe?', '-ngl задаёт, сколько целых слоёв находится на GPU. --n-cpu-moe N держит в RAM веса экспертов первых N слоёв, а их attention остаётся на GPU. Для MoE-моделей -ngl all вместе с --n-cpu-moe обычно намного быстрее, чем меньший -ngl, потому что каждый токен использует веса attention, но лишь нескольких экспертов.'],
      ['Помогает ли квантованный KV-кэш?', `Он уменьшает KV-кэш вдвое (q8_0) или вчетверо (q4_0), освобождая место для дополнительных слоёв на GPU. Для Qwen3 32B с контекстом 32K на карте с 24 GB кэш f16 занимает ${e.kvf16} GiB, а q8_0 — ${e.kvq8} GiB, и оценка растёт с ${e.q32f16} до ${e.q32q8} токенов/с. Нужен flash attention; q8_0 почти без потерь, q4_0 сильнее снижает качество.`],
      ['Насколько точна оценка токенов/с?', 'Это модель на основе пропускной способности, а не бенчмарк: для скорости генерации она обычно ошибается не больше чем в два раза. Она не учитывает обработку промпта, пакетную работу с несколькими пользователями, системы, упирающиеся в PCIe, и процессоры, слишком медленные, чтобы использовать пропускную способность своей RAM. Объёмы памяти для моделей из каталога взяты из настоящих файлов GGUF и гораздо точнее.'],
      ['Есть ли версия для командной строки?', 'Да: offload.py, один файл на Python без зависимостей. Он делает тот же расчёт, определяет вашу GPU, RAM и диск, разбирает файл GGUF, чтобы взять точные размеры тензоров, и может создать файл подкачки в Linux после подтверждения.'],
    ],
  },
};

const LANGS = Object.keys(PAGE);
const NATIVE = { en: 'English', fr: 'Français', de: 'Deutsch', es: 'Español', it: 'Italiano', pt: 'Português', ru: 'Русский' };
const OG_LOCALE = { en: 'en_US', fr: 'fr_FR', de: 'de_DE', es: 'es_ES', it: 'it_IT', pt: 'pt_PT', ru: 'ru_RU' };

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
${LANGS.map((l) => `<link rel="alternate" hreflang="${l}" href="${BASE}${PAGE[l].path}">`).join('\n')}
<link rel="alternate" hreflang="x-default" href="${BASE}">
<meta property="og:type" content="website">
<meta property="og:title" content="${esc(P.h1)}">
<meta property="og:description" content="${esc(P.desc)}">
<meta property="og:url" content="${url}">
<meta property="og:image" content="${BASE}docs/screenshot.png">
<meta property="og:locale" content="${OG_LOCALE[lang]}">
${LANGS.filter((l) => l !== lang).map((l) => `<meta property="og:locale:alternate" content="${OG_LOCALE[l]}">`).join('\n')}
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
    <nav class="top-nav">
      <details class="lang-menu"><summary>${NATIVE[lang]}</summary>
        <ul>${LANGS.map((l) => `<li><a href="${l === lang ? './' : prefix + PAGE[l].path}" hreflang="${l}" lang="${l}"${l === lang ? ' aria-current="page"' : ''}>${NATIVE[l]}</a></li>`).join('')}</ul>
      </details>
      <a href="${REPO}">GitHub</a>
    </nav>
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

for (const lang of LANGS) {
  const dir = PAGE[lang].path;
  if (dir) mkdirSync(new URL(dir, root), { recursive: true });
  writeFileSync(new URL(`${dir}index.html`, root), page(lang));
}
console.log(`wrote ${LANGS.map((l) => `${PAGE[l].path}index.html`).join(', ')}`);
