# llm-vram-offload

Ejecuta un LLM local más grande que tu VRAM, e incluso más grande que tu RAM. Esta herramienta calcula cómo repartir el modelo entre la VRAM de la GPU, la RAM del sistema y el disco, muestra los ajustes correspondientes de **llama.cpp** y **Ollama** y los comandos de swap, y da una estimación honesta de tokens/s.

**Calculadora web: https://acl-cloud.github.io/llm-vram-offload/es/**

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Calculadora: gpt-oss 120B en una GPU de 24 GB con 64 GB de RAM](docs/screenshot.png)

- **Desglose de memoria**: pesos, caché KV y búferes de cálculo frente a tu VRAM, tu RAM y el disco libre.
- **Reparto por capas**: `-ngl` de llama.cpp y `num_gpu` de Ollama.
- **Descarga de expertos MoE**: en los modelos mixture-of-experts, la atención y los pesos compartidos se quedan en la GPU mientras los tensores de los expertos van a la RAM (`--n-cpu-moe N`, `--cpu-moe`, o `-ot` en builds antiguas). Suele ser 2× más rápido que repartir por capas completas.
- **Desbordamiento de RAM**: cuánto se leería desde el disco, cuánto swap añadir y por qué irá lento.
- **Estimación de velocidad** como un rango, a partir del ancho de banda de memoria (VRAM, DDR4/DDR5, NVMe, SATA, HDD).
- **Comandos para copiar**: `llama-server`, Modelfile y entorno de Ollama, swap en Linux, Windows y macOS.
- **Enlace para compartir**: toda la configuración se guarda en la URL.
- **20 modelos actuales** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) con tamaños leídos de los archivos GGUF reales, además de un formulario para modelos personalizados.

## CLI

`offload.py` es un único archivo Python (3.9+, solo biblioteca estándar). Clona el repositorio (el catálogo está en `data/models.json`) o copia solo `offload.py` y usa `--gguf` o `--params`.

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

| Comando | Qué hace |
|---|---|
| `plan --model TAG` | Plan para un modelo del catálogo (`offload.py models` los lista). |
| `plan --gguf FILE.gguf` | Plan con los tamaños exactos de los tensores de tu archivo. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | Plan para cualquier modelo a partir de su tamaño. |
| `detect` | Lee las GPU (`nvidia-smi`), la RAM (`/proc/meminfo`, `sysctl` en macOS) y el disco libre. |
| `gguf-info FILE.gguf [--tensors] [--json]` | Analiza la cabecera GGUF: arquitectura, capas, expertos, contexto, forma de la atención y cada tensor con su tamaño. Basta con una descarga parcial: solo se lee la cabecera. |
| `swap --size 32G [--apply]` | Muestra los comandos para crear un archivo de swap en Linux. Con `--apply` los ejecuta con `sudo` tras preguntar. Se niega en otros sistemas y cuando el disco es demasiado pequeño, y nunca toca el swap existente. |

Opciones de la máquina para `plan`: `--gpu rtx4090` (preajuste) o `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` o `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## Cómo se calcula

**Tamaños de los modelos.** Para los modelos del catálogo, `scripts/build-catalogue.py` descarga solo la cabecera GGUF de cada archivo de la biblioteca de Ollama (unos pocos MB mediante una petición HTTP con rango) y la analiza. Los bytes de los tensores se dividen en embedding de entrada, capa de salida, capas repetidas y tensores de expertos enrutados (`ffn_*_exps`). La forma de la atención se obtiene de los propios tensores de atención, así que las capas de ventana deslizante (gpt-oss, Gemma 4), MLA (DeepSeek, un latente de 576 valores por token y sin caché V) y las capas de atención lineal con un estado recurrente fijo (Qwen3.5/3.6/3.8) se cuentan correctamente.

**Caché KV**, según la reserva de llama.cpp:

```
KV = Σ_full_layers (K + V) × pad256(ctx) × bytes_per_value
   + Σ_swa_layers  (K + V) × min(pad256(ctx), pad256(window + 512)) × bytes_per_value
   + recurrent state (f32)
bytes_per_value: f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Colocación.** VRAM utilizable = GPUs × (VRAM − 1 GiB de margen, el valor por defecto de `--fit-target` en llama.cpp) − búfer de cálculo. llama.cpp coloca primero la capa de salida y luego las últimas capas (`-ngl N` = salida + N−1 capas; `-ngl all` = todo). Cada capa cuesta sus pesos más su parte de la caché KV.

- *Denso / capas completas* (`-ngl` de llama.cpp, `num_gpu` de Ollama): tantas capas completas como quepan.
- *Descarga de expertos MoE*: todos los pesos que no son de expertos y toda la caché KV van primero a la GPU, luego los expertos de tantas capas como aún quepan; el resto es `--n-cpu-moe N`. Se recomienda la más rápida de las dos.

**RAM y disco.** RAM disponible = RAM − reserva para el sistema operativo (2 GiB por defecto). La memoria anónima (caché KV y búferes de cálculo en el lado de la CPU) se mantiene primero en RAM; los pesos del modelo se mapean en memoria, así que lo que no cabe se vuelve a leer del archivo del modelo. Swap recomendado = 1,1 × todo lo que no cabe, lo que cubre los runtimes que no usan mmap.

**Velocidad.** La generación está limitada por el ancho de banda. Para cada nivel, bytes leídos por token = pesos que no son de expertos + pesos de expertos × expertos usados/totales + caché KV (el embedding de entrada es una consulta y no se cuenta):

```
tokens/s ≈ 1 / ( bytes_gpu / (BW_gpu × e_gpu) + bytes_ram / (BW_ram × e_ram) + bytes_disk / BW_disk )
e_gpu = 0.55 … 0.80   e_ram = 0.50 … 0.75
BW_disk = 1.5 … 5 GB/s (NVMe), 0.3 … 0.5 (SATA SSD), 0.05 … 0.15 (HDD)
```

El extremo bajo usa el contexto completo y eficiencias pesimistas; el alto, un contexto vacío y eficiencias optimistas.

Las implementaciones en JavaScript (`src/calc.js`) y Python (`offload.py`) se comprueban con los mismos vectores de prueba (`tests/vectors.json`).

## Límites

- La velocidad es una estimación de la velocidad de **generación** a partir del ancho de banda. No tiene en cuenta el procesamiento del prompt, el batching, las configuraciones limitadas por PCIe, NUMA ni las CPU que no pueden saturar su memoria. Cuenta con que acierte dentro de un factor de dos, más o menos.
- La lectura desde disco supone que la caché de páginas retiene una buena parte de los pesos más usados; las tasas de acierto reales varían según el modelo y el sistema operativo.
- Los tamaños de los búferes de cálculo son aproximaciones de los de llama.cpp; otros runtimes (vLLM, ExLlama, MLX) reservan memoria de otra manera.
- La memoria unificada de Apple Silicon no se modela como un caso aparte: introduce como VRAM la parte de la RAM que puede usar la GPU y el resto como RAM.
- Con varias GPU se suponen tarjetas idénticas y el reparto de capas por defecto de llama.cpp.
- Los modelos personalizados (sin GGUF) se estiman a partir del número de parámetros, la cuantización y una forma de atención supuesta.
- `detect` obtiene el tipo de disco de `/sys`; los discos virtuales de los servidores en la nube suelen aparecer como rotacionales.

## Ejecutarlo en local

```sh
python3 -m http.server 8080          # then open http://localhost:8080/
npm test                             # node --test + python3 -m unittest (no dependencies)
node scripts/build-pages.mjs         # rebuild index.html and fr/index.html
python3 scripts/build-catalogue.py   # refresh data/models.json from the Ollama registry
node scripts/make-vectors.mjs        # regenerate test vectors after a deliberate math change
```

## Contribuir

Las pull requests son bienvenidas, sobre todo para el catálogo:

1. Añade el tag de Ollama a `scripts/catalogue-sources.json`.
2. Ejecuta `python3 scripts/build-catalogue.py` (solo lee las cabeceras GGUF).
3. Ejecuta `npm test` y abre una pull request.

Los preajustes de GPU y RAM están en `data/hardware.json` (y en la copia de `offload.py`, que un test mantiene igual). Indica una fuente para las cifras de ancho de banda. Las correcciones al modelo de velocidad, con cifras medidas, son muy bienvenidas.

## ¿No te llega el hardware? Ejecútalo en un servidor

Si la estimación es demasiado lenta para lo que necesitas, un servidor con más RAM o una GPU grande ejecuta el mismo modelo sin leer del disco. ACLClouds ofrece servidores para ejecutar LLM: https://aclclouds.com/es/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## Licencia

MIT, ver [LICENSE](LICENSE).
