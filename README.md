# llm-vram-offload

Run a local LLM that is bigger than your VRAM, and even bigger than your RAM. This tool works out how to split the model between GPU VRAM, system RAM and disk, prints the matching **llama.cpp** and **Ollama** settings and the swap commands, and gives an honest tokens/s estimate.

**Web calculator: https://acl-cloud.github.io/llm-vram-offload/** ([français](https://acl-cloud.github.io/llm-vram-offload/fr/))

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Calculator: gpt-oss 120B on a 24 GB GPU with 64 GB of RAM](docs/screenshot.png)

- **Memory breakdown**: weights, KV cache and compute buffers against your VRAM, RAM and free disk.
- **Layer split**: llama.cpp `-ngl` and Ollama `num_gpu`.
- **MoE expert offload**: for mixture-of-experts models, attention and shared weights stay on the GPU while the expert tensors go to RAM (`--n-cpu-moe N`, `--cpu-moe`, or `-ot` on older builds). This is often 2× faster than splitting by whole layers.
- **RAM overflow**: how much would be paged from disk, how much swap to add, and why it will be slow.
- **Speed estimate** as a range, from memory bandwidth (VRAM, DDR4/DDR5, NVMe, SATA, HDD).
- **Commands to copy**: `llama-server`, Ollama Modelfile and environment, swap on Linux, Windows and macOS.
- **Shareable link**: the whole setup is kept in the URL.
- **20 current models** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) with sizes read from the real GGUF files, plus a custom model form.

## CLI

`offload.py` is one Python file (3.9+, standard library only). Clone the repository (the catalogue lives in `data/models.json`) or copy `offload.py` alone and use `--gguf` or `--params`.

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

| Command | What it does |
|---|---|
| `plan --model TAG` | Plan for a catalogue model (`offload.py models` lists them). |
| `plan --gguf FILE.gguf` | Plan with the exact tensor sizes of your file. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | Plan for any model from its size. |
| `detect` | Reads GPUs (`nvidia-smi`), RAM (`/proc/meminfo`, macOS `sysctl`) and free disk. |
| `gguf-info FILE.gguf [--tensors] [--json]` | Parses the GGUF header: architecture, layers, experts, context, attention shape, every tensor with its size. A partial download is enough, only the header is read. |
| `swap --size 32G [--apply]` | Prints the Linux swap-file commands. With `--apply` it runs them with `sudo` after asking. It refuses on other systems and when the disk is too small, and never touches existing swap. |

Machine options for `plan`: `--gpu rtx4090` (preset) or `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` or `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## How the math works

**Model sizes.** For catalogue models, `scripts/build-catalogue.py` downloads only the GGUF header of each Ollama library file (a few MB through an HTTP range request) and parses it. Tensor bytes are split into input embedding, output layer, repeating layers, and the routed-expert tensors (`ffn_*_exps`). Attention shape comes from the attention tensors themselves, so sliding-window layers (gpt-oss, Gemma 4), MLA (DeepSeek, one 576-value latent per token and no V cache) and linear-attention layers with a fixed recurrent state (Qwen3.5/3.6/3.8) are counted correctly.

**KV cache**, per llama.cpp's allocation:

```
KV = Σ_full_layers (K + V) × pad256(ctx) × bytes_per_value
   + Σ_swa_layers  (K + V) × min(pad256(ctx), pad256(window + 512)) × bytes_per_value
   + recurrent state (f32)
bytes_per_value: f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Placement.** Usable VRAM = GPUs × (VRAM − 1 GiB margin, the default of llama.cpp `--fit-target`) − compute buffer. llama.cpp places the output layer first, then the last layers (`-ngl N` = output + N−1 layers; `-ngl all` = everything). Each layer costs its weights plus its share of the KV cache.

- *Dense / whole layers* (llama.cpp `-ngl`, Ollama `num_gpu`): as many full layers as fit.
- *MoE expert offload*: all non-expert weights and the whole KV cache go to the GPU first, then the experts of as many layers as still fit; the rest is `--n-cpu-moe N`. The faster of the two is recommended.

**RAM and disk.** RAM available = RAM − OS reserve (2 GiB by default). Anonymous memory (KV cache and compute buffers on the CPU side) is kept in RAM first; model weights are memory-mapped, so what does not fit is read again from the model file. Suggested swap = 1.1 × everything that does not fit, which covers runtimes that do not use mmap.

**Speed.** Generation is bandwidth bound. For each tier, bytes read per token = non-expert weights + expert weights × used/total experts + KV cache (the input embedding is a lookup and is not counted):

```
tokens/s ≈ 1 / ( bytes_gpu / (BW_gpu × e_gpu) + bytes_ram / (BW_ram × e_ram) + bytes_disk / BW_disk )
e_gpu = 0.55 … 0.80   e_ram = 0.50 … 0.75
BW_disk = 1.5 … 5 GB/s (NVMe), 0.3 … 0.5 (SATA SSD), 0.05 … 0.15 (HDD)
```

The low end uses the full context and pessimistic efficiencies, the high end an empty context and optimistic ones.

The JavaScript (`src/calc.js`) and Python (`offload.py`) implementations are checked against the same test vectors (`tests/vectors.json`).

## Limits

- Speed is an estimate of **generation** speed from bandwidth. It ignores prompt processing, batching, PCIe-bound setups, NUMA, and CPUs that cannot saturate their memory. Expect it to be right within about a factor of two.
- Disk paging assumes the page cache keeps a fair share of the hot weights; real hit rates vary with the model and the OS.
- Compute buffer sizes are approximations of llama.cpp's; other runtimes (vLLM, ExLlama, MLX) allocate memory differently.
- Apple silicon unified memory is not modelled as a separate case: enter the part of RAM the GPU may use as VRAM and the rest as RAM.
- Multi-GPU assumes identical cards and llama.cpp's default layer split.
- Custom models (no GGUF) are estimated from parameter count, quantization and a guessed attention shape.
- `detect` reports the disk type from `/sys`; virtual disks on cloud servers often report as rotational.

## Run it locally

```sh
python3 -m http.server 8080          # then open http://localhost:8080/
npm test                             # node --test + python3 -m unittest (no dependencies)
node scripts/build-pages.mjs         # rebuild index.html and fr/index.html
python3 scripts/build-catalogue.py   # refresh data/models.json from the Ollama registry
node scripts/make-vectors.mjs        # regenerate test vectors after a deliberate math change
```

## Contributing

Pull requests are welcome, especially for the catalogue:

1. Add the Ollama tag to `scripts/catalogue-sources.json`.
2. Run `python3 scripts/build-catalogue.py` (it reads only the GGUF headers).
3. Run `npm test` and open a pull request.

GPU and RAM presets live in `data/hardware.json` (and the copy in `offload.py`, kept equal by a test). Please give a source for bandwidth figures. Corrections to the speed model, with measured numbers, are very welcome.

## Not enough hardware? Run it on a server

If the estimate is too slow for your use, a server with more RAM or a large GPU runs the same model without paging from disk. ACLClouds offers servers for running LLMs: https://aclclouds.com/en/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## License

MIT, see [LICENSE](LICENSE).
