# llm-vram-offload

Ein lokales LLM betreiben, das größer ist als Ihr VRAM und sogar größer als Ihr RAM. Das Tool berechnet, wie das Modell auf GPU-VRAM, Arbeitsspeicher und Festplatte aufgeteilt wird, gibt die passenden Einstellungen für **llama.cpp** und **Ollama** sowie die Swap-Befehle aus und liefert eine ehrliche Schätzung der Tokens/s.

**Web-Rechner: https://acl-cloud.github.io/llm-vram-offload/de/**

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Rechner: gpt-oss 120B auf einer 24-GB-GPU mit 64 GB RAM](docs/screenshot.png)

- **Speicheraufteilung**: Gewichte, KV-Cache und Rechenpuffer im Vergleich zu VRAM, RAM und freiem Speicherplatz.
- **Layer-Aufteilung**: llama.cpp `-ngl` und Ollama `num_gpu`.
- **MoE-Expert-Offload**: Bei Mixture-of-Experts-Modellen bleiben Attention und gemeinsame Gewichte auf der GPU, während die Expert-Tensoren in den RAM wandern (`--n-cpu-moe N`, `--cpu-moe` oder `-ot` bei älteren Builds). Das ist oft 2× schneller als die Aufteilung nach ganzen Layern.
- **RAM-Überlauf**: wie viel von der Festplatte nachgeladen würde, wie viel Swap hinzukommen sollte und warum es langsam wird.
- **Geschwindigkeitsschätzung** als Spanne, aus der Speicherbandbreite (VRAM, DDR4/DDR5, NVMe, SATA, HDD).
- **Befehle zum Kopieren**: `llama-server`, Ollama-Modelfile und -Umgebung, Swap unter Linux, Windows und macOS.
- **Link zum Teilen**: Die gesamte Konfiguration steckt in der URL.
- **20 aktuelle Modelle** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) mit Größen aus den echten GGUF-Dateien, dazu ein Formular für eigene Modelle.

## CLI

`offload.py` ist eine einzige Python-Datei (3.9+, nur Standardbibliothek). Klonen Sie das Repository (der Katalog liegt in `data/models.json`) oder kopieren Sie nur `offload.py` und nutzen Sie `--gguf` oder `--params`.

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

| Befehl | Was er macht |
|---|---|
| `plan --model TAG` | Plan für ein Modell aus dem Katalog (`offload.py models` listet sie auf). |
| `plan --gguf FILE.gguf` | Plan mit den exakten Tensorgrößen Ihrer Datei. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | Plan für ein beliebiges Modell anhand seiner Größe. |
| `detect` | Liest GPUs (`nvidia-smi`), RAM (`/proc/meminfo`, unter macOS `sysctl`) und freien Speicherplatz. |
| `gguf-info FILE.gguf [--tensors] [--json]` | Liest den GGUF-Header: Architektur, Layer, Experten, Kontext, Attention-Form, jeden Tensor mit seiner Größe. Ein unvollständiger Download reicht, nur der Header wird gelesen. |
| `swap --size 32G [--apply]` | Gibt die Befehle für eine Linux-Swap-Datei aus. Mit `--apply` führt es sie nach Rückfrage mit `sudo` aus. Auf anderen Systemen und bei zu kleiner Festplatte verweigert es, und vorhandenen Swap rührt es nie an. |

Rechneroptionen für `plan`: `--gpu rtx4090` (Preset) oder `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` oder `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## Wie gerechnet wird

**Modellgrößen.** Für Katalogmodelle lädt `scripts/build-catalogue.py` nur den GGUF-Header jeder Datei aus der Ollama-Bibliothek (ein paar MB per HTTP-Range-Request) und wertet ihn aus. Die Tensor-Bytes werden aufgeteilt in Input-Embedding, Output-Layer, sich wiederholende Layer und die gerouteten Expert-Tensoren (`ffn_*_exps`). Die Attention-Form ergibt sich aus den Attention-Tensoren selbst, sodass Sliding-Window-Layer (gpt-oss, Gemma 4), MLA (DeepSeek, ein Latent mit 576 Werten pro Token und kein V-Cache) und Linear-Attention-Layer mit festem rekurrentem Zustand (Qwen3.5/3.6/3.8) korrekt gezählt werden.

**KV-Cache**, so wie llama.cpp ihn reserviert:

```
KV = Σ_full_layers (K + V) × pad256(ctx) × bytes_per_value
   + Σ_swa_layers  (K + V) × min(pad256(ctx), pad256(window + 512)) × bytes_per_value
   + recurrent state (f32)
bytes_per_value: f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Platzierung.** Nutzbarer VRAM = GPUs × (VRAM − 1 GiB Reserve, der Standard von llama.cpp `--fit-target`) − Rechenpuffer. llama.cpp legt zuerst den Output-Layer ab, dann die letzten Layer (`-ngl N` = Output + N−1 Layer; `-ngl all` = alles). Jeder Layer kostet seine Gewichte plus seinen Anteil am KV-Cache.

- *Dense / ganze Layer* (llama.cpp `-ngl`, Ollama `num_gpu`): so viele vollständige Layer, wie hineinpassen.
- *MoE-Expert-Offload*: Alle Nicht-Expert-Gewichte und der gesamte KV-Cache kommen zuerst auf die GPU, dann die Experten so vieler Layer, wie noch passen; der Rest ist `--n-cpu-moe N`. Empfohlen wird die schnellere der beiden Varianten.

**RAM und Festplatte.** Verfügbarer RAM = RAM − Reserve für das Betriebssystem (standardmäßig 2 GiB). Anonymer Speicher (KV-Cache und Rechenpuffer auf CPU-Seite) bleibt vorrangig im RAM; die Modellgewichte sind per mmap eingebunden, was nicht passt, wird also erneut aus der Modelldatei gelesen. Empfohlener Swap = 1,1 × alles, was nicht passt; das deckt auch Laufzeiten ab, die kein mmap nutzen.

**Geschwindigkeit.** Die Generierung ist durch die Bandbreite begrenzt. Pro Stufe gilt: pro Token gelesene Bytes = Nicht-Expert-Gewichte + Expert-Gewichte × genutzte/gesamte Experten + KV-Cache (das Input-Embedding ist ein Lookup und zählt nicht):

```
tokens/s ≈ 1 / ( bytes_gpu / (BW_gpu × e_gpu) + bytes_ram / (BW_ram × e_ram) + bytes_disk / BW_disk )
e_gpu = 0.55 … 0.80   e_ram = 0.50 … 0.75
BW_disk = 1.5 … 5 GB/s (NVMe), 0.3 … 0.5 (SATA SSD), 0.05 … 0.15 (HDD)
```

Das untere Ende nimmt den vollen Kontext und pessimistische Wirkungsgrade an, das obere einen leeren Kontext und optimistische.

Die Implementierungen in JavaScript (`src/calc.js`) und Python (`offload.py`) werden gegen dieselben Testvektoren geprüft (`tests/vectors.json`).

## Grenzen

- Die Geschwindigkeit ist eine Schätzung der **Generierungs**geschwindigkeit aus der Bandbreite. Prompt-Verarbeitung, Batching, durch PCIe begrenzte Setups, NUMA und CPUs, die ihre Speicherbandbreite nicht ausschöpfen können, bleiben unberücksichtigt. Rechnen Sie mit einer Genauigkeit von etwa Faktor zwei.
- Das Nachladen von der Festplatte setzt voraus, dass der Page Cache einen guten Teil der häufig genutzten Gewichte hält; die tatsächlichen Trefferquoten hängen von Modell und Betriebssystem ab.
- Die Größen der Rechenpuffer sind Näherungen an die von llama.cpp; andere Laufzeiten (vLLM, ExLlama, MLX) belegen Speicher anders.
- Der Unified Memory von Apple Silicon wird nicht als eigener Fall modelliert: Geben Sie den Teil des RAM, den die GPU nutzen darf, als VRAM ein und den Rest als RAM.
- Bei mehreren GPUs werden identische Karten und die Standard-Layer-Aufteilung von llama.cpp angenommen.
- Eigene Modelle (ohne GGUF) werden aus Parameterzahl, Quantisierung und einer geschätzten Attention-Form berechnet.
- `detect` liest den Festplattentyp aus `/sys`; virtuelle Festplatten auf Cloud-Servern melden sich oft als rotierend.

## Lokal ausführen

```sh
python3 -m http.server 8080          # then open http://localhost:8080/
npm test                             # node --test + python3 -m unittest (no dependencies)
node scripts/build-pages.mjs         # rebuild index.html and fr/index.html
python3 scripts/build-catalogue.py   # refresh data/models.json from the Ollama registry
node scripts/make-vectors.mjs        # regenerate test vectors after a deliberate math change
```

## Mitwirken

Pull Requests sind willkommen, besonders für den Katalog:

1. Den Ollama-Tag in `scripts/catalogue-sources.json` eintragen.
2. `python3 scripts/build-catalogue.py` ausführen (es liest nur die GGUF-Header).
3. `npm test` ausführen und einen Pull Request öffnen.

Die GPU- und RAM-Presets liegen in `data/hardware.json` (und in der Kopie in `offload.py`, die ein Test synchron hält). Bitte geben Sie für Bandbreitenwerte eine Quelle an. Korrekturen am Geschwindigkeitsmodell mit gemessenen Zahlen sind sehr willkommen.

## Hardware reicht nicht? Auf einem Server betreiben

Ist die Schätzung für Ihren Einsatz zu langsam, führt ein Server mit mehr RAM oder einer großen GPU dasselbe Modell ohne Nachladen von der Festplatte aus. ACLClouds bietet Server für den Betrieb von LLMs: https://aclclouds.com/de/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## Lizenz

MIT, siehe [LICENSE](LICENSE).
