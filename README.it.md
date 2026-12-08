# llm-vram-offload

Fai girare un LLM locale più grande della tua VRAM, e persino più grande della tua RAM. Questo strumento calcola come dividere il modello tra la VRAM della GPU, la RAM di sistema e il disco, mostra le impostazioni corrispondenti per **llama.cpp** e **Ollama** e i comandi per lo swap, e dà una stima onesta dei token/s.

**Calcolatore web: https://acl-cloud.github.io/llm-vram-offload/it/**

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Calcolatore: gpt-oss 120B su una GPU da 24 GB con 64 GB di RAM](docs/screenshot.png)

- **Ripartizione della memoria**: pesi, cache KV e buffer di calcolo rispetto a VRAM, RAM e disco libero.
- **Divisione per layer**: `-ngl` di llama.cpp e `num_gpu` di Ollama.
- **Offload degli esperti MoE**: per i modelli mixture-of-experts, l'attention e i pesi condivisi restano sulla GPU mentre i tensori degli esperti vanno in RAM (`--n-cpu-moe N`, `--cpu-moe`, oppure `-ot` sulle build più vecchie). Spesso è 2× più veloce che dividere per layer interi.
- **RAM insufficiente**: quanto verrebbe letto dal disco, quanto swap aggiungere e perché sarà lento.
- **Stima della velocità** come intervallo, a partire dalla banda di memoria (VRAM, DDR4/DDR5, NVMe, SATA, HDD).
- **Comandi da copiare**: `llama-server`, Modelfile e ambiente di Ollama, swap su Linux, Windows e macOS.
- **Link da condividere**: l'intera configurazione è salvata nell'URL.
- **20 modelli attuali** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) con dimensioni lette dai veri file GGUF, più un modulo per modelli personalizzati.

## CLI

`offload.py` è un unico file Python (3.9+, solo libreria standard). Clona il repository (il catalogo si trova in `data/models.json`) oppure copia solo `offload.py` e usa `--gguf` o `--params`.

```console
$ python3 offload.py detect          # example output on a desktop with one RTX 4090
GPU 0      NVIDIA GeForce RTX 4090: 24.0 GiB (23.1 GiB free)
RAM        62.7 GiB (55.0 GiB available)
Disk       812.4 GiB free on . (nvme)

$ python3 offload.py plan --model gpt-oss:120b --gpu rtx4090 --ram 64 --ctx 32768
Model      gpt-oss 120B  (MXFP4, 116.83B params, 5.13B active, MoE 4/128 experts)
Weights    60.9 GiB   KV cache 0.6 GiB at 32768 tokens (q8_0)   compute buffers ~0.6 GiB
VRAM       21.5 GiB used of 24.0 GiB (1 GiB margin per GPU kept free)
RAM        41.2 GiB needed, 62.0 GiB available after 2 GiB for the OS
Strategy   MoE expert offload: attention and shared weights on GPU, experts of 25 of 36 layers in RAM
Speed      ~27 to 41 tokens/s generation (estimate from memory bandwidth, not a benchmark)

# llama.cpp
llama-server -m /path/to/gpt-oss-120b.gguf -c 32768 -ngl all --n-cpu-moe 25 -fa on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080
...
```

| Comando | Cosa fa |
|---|---|
| `plan --model TAG` | Piano per un modello del catalogo (`offload.py models` li elenca). |
| `plan --gguf FILE.gguf` | Piano con le dimensioni esatte dei tensori del tuo file. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | Piano per qualsiasi modello a partire dalla sua dimensione. |
| `detect` | Legge le GPU (`nvidia-smi`), la RAM (`/proc/meminfo`, `sysctl` su macOS) e il disco libero. |
| `gguf-info FILE.gguf [--tensors] [--json]` | Analizza l'header GGUF: architettura, layer, esperti, contesto, forma dell'attention, ogni tensore con la sua dimensione. Basta un download parziale, viene letto solo l'header. |
| `swap --size 32G [--apply]` | Stampa i comandi per creare un file di swap su Linux. Con `--apply` li esegue con `sudo` dopo averlo chiesto. Si rifiuta su altri sistemi e quando il disco è troppo piccolo, e non tocca mai lo swap esistente. |

Opzioni della macchina per `plan`: `--gpu rtx4090` (preset) oppure `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` oppure `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## Come funzionano i calcoli

**Dimensioni dei modelli.** Per i modelli del catalogo, `scripts/build-catalogue.py` scarica solo l'header GGUF di ogni file della libreria di Ollama (pochi MB con una richiesta HTTP range) e lo analizza. I byte dei tensori sono suddivisi in embedding di input, layer di output, layer ripetuti e tensori degli esperti instradati (`ffn_*_exps`). La forma dell'attention si ricava dai tensori di attention stessi, quindi i layer a finestra scorrevole (gpt-oss, Gemma 4), MLA (DeepSeek, un latente da 576 valori per token e nessuna cache V) e i layer di attention lineare con uno stato ricorrente fisso (Qwen3.5/3.6/3.8) vengono contati correttamente.

**Cache KV**, secondo l'allocazione di llama.cpp:

```
KV = Σ_full_layers (K + V) × pad256(ctx) × bytes_per_value
   + Σ_swa_layers  (K + V) × min(pad256(ctx), pad256(window + 512)) × bytes_per_value
   + recurrent state (f32)
bytes_per_value: f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Posizionamento.** VRAM utilizzabile = GPU × (VRAM − 1 GiB di margine, il valore predefinito di `--fit-target` in llama.cpp) − buffer di calcolo. llama.cpp colloca prima il layer di output, poi gli ultimi layer (`-ngl N` = output + N−1 layer; `-ngl all` = tutto). Ogni layer costa i suoi pesi più la sua quota di cache KV.

- *Denso / layer interi* (`-ngl` di llama.cpp, `num_gpu` di Ollama): tanti layer completi quanti ne stanno.
- *Offload degli esperti MoE*: tutti i pesi non degli esperti e l'intera cache KV vanno prima sulla GPU, poi gli esperti di quanti più layer ci stanno ancora; il resto è `--n-cpu-moe N`. Viene consigliata la più veloce delle due.

**RAM e disco.** RAM disponibile = RAM − riserva per il sistema operativo (2 GiB di default). La memoria anonima (cache KV e buffer di calcolo lato CPU) resta prima di tutto in RAM; i pesi del modello sono mappati in memoria, quindi quello che non ci sta viene riletto dal file del modello. Swap consigliato = 1,1 × tutto ciò che non ci sta, così sono coperti anche i runtime che non usano mmap.

**Velocità.** La generazione è limitata dalla banda. Per ogni livello, byte letti per token = pesi non degli esperti + pesi degli esperti × esperti usati/totali + cache KV (l'embedding di input è una ricerca in tabella e non viene contato):

```
tokens/s ≈ 1 / ( bytes_gpu / (BW_gpu × e_gpu) + bytes_ram / (BW_ram × e_ram) + bytes_disk / BW_disk )
e_gpu = 0.55 … 0.80   e_ram = 0.50 … 0.75
BW_disk = 1.5 … 5 GB/s (NVMe), 0.3 … 0.5 (SATA SSD), 0.05 … 0.15 (HDD)
```

L'estremo basso usa il contesto pieno ed efficienze pessimistiche, quello alto un contesto vuoto ed efficienze ottimistiche.

Le implementazioni in JavaScript (`src/calc.js`) e Python (`offload.py`) vengono verificate con gli stessi vettori di test (`tests/vectors.json`).

## Limiti

- La velocità è una stima della velocità di **generazione** basata sulla banda. Non tiene conto dell'elaborazione del prompt, del batching, delle configurazioni limitate dal PCIe, di NUMA e delle CPU che non riescono a saturare la loro memoria. Aspettati una precisione entro un fattore due, più o meno.
- La lettura dal disco presuppone che la page cache tenga una buona parte dei pesi più usati; le percentuali reali variano con il modello e il sistema operativo.
- Le dimensioni dei buffer di calcolo sono approssimazioni di quelle di llama.cpp; altri runtime (vLLM, ExLlama, MLX) allocano la memoria in modo diverso.
- La memoria unificata di Apple Silicon non è modellata come caso a parte: inserisci come VRAM la parte di RAM che la GPU può usare e il resto come RAM.
- Con più GPU si presuppongono schede identiche e la divisione dei layer predefinita di llama.cpp.
- I modelli personalizzati (senza GGUF) sono stimati a partire dal numero di parametri, dalla quantizzazione e da una forma dell'attention ipotizzata.
- `detect` ricava il tipo di disco da `/sys`; i dischi virtuali dei server cloud spesso risultano rotazionali.

## Eseguirlo in locale

```sh
python3 -m http.server 8080          # then open http://localhost:8080/
npm test                             # node --test + python3 -m unittest (no dependencies)
node scripts/build-pages.mjs         # rebuild index.html and fr/index.html
python3 scripts/build-catalogue.py   # refresh data/models.json from the Ollama registry
node scripts/make-vectors.mjs        # regenerate test vectors after a deliberate math change
```

## Contribuire

Le pull request sono benvenute, soprattutto per il catalogo:

1. Aggiungi il tag di Ollama a `scripts/catalogue-sources.json`.
2. Esegui `python3 scripts/build-catalogue.py` (legge solo gli header GGUF).
3. Esegui `npm test` e apri una pull request.

I preset di GPU e RAM si trovano in `data/hardware.json` (e nella copia in `offload.py`, tenuta identica da un test). Indica una fonte per i valori di banda. Le correzioni al modello di velocità, con numeri misurati, sono molto gradite.

## Hardware insufficiente? Fallo girare su un server

Se la stima è troppo lenta per il tuo uso, un server con più RAM o una GPU grande fa girare lo stesso modello senza leggere dal disco. ACLClouds offre server per far girare LLM: https://aclclouds.com/it/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## Licenza

MIT, vedi [LICENSE](LICENSE).
