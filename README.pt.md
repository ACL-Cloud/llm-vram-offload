# llm-vram-offload

Corra um LLM local maior do que a sua VRAM, e até maior do que a sua RAM. Esta ferramenta calcula como dividir o modelo entre a VRAM da GPU, a RAM do sistema e o disco, mostra as definições correspondentes do **llama.cpp** e do **Ollama** e os comandos de swap, e dá uma estimativa honesta de tokens/s.

**Calculadora web: https://acl-cloud.github.io/llm-vram-offload/pt/**

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Calculadora: gpt-oss 120B numa GPU de 24 GB com 64 GB de RAM](docs/screenshot.png)

- **Repartição da memória**: pesos, cache KV e buffers de cálculo face à VRAM, à RAM e ao disco livre.
- **Divisão por camadas**: `-ngl` do llama.cpp e `num_gpu` do Ollama.
- **Offload dos especialistas MoE**: nos modelos mixture-of-experts, a atenção e os pesos partilhados ficam na GPU enquanto os tensores dos especialistas vão para a RAM (`--n-cpu-moe N`, `--cpu-moe`, ou `-ot` em builds mais antigas). Costuma ser 2× mais rápido do que dividir por camadas inteiras.
- **RAM insuficiente**: quanto seria lido do disco, quanto swap acrescentar e porque vai ser lento.
- **Estimativa de velocidade** como intervalo, a partir da largura de banda da memória (VRAM, DDR4/DDR5, NVMe, SATA, HDD).
- **Comandos para copiar**: `llama-server`, Modelfile e ambiente do Ollama, swap em Linux, Windows e macOS.
- **Link para partilhar**: toda a configuração fica guardada no URL.
- **20 modelos atuais** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) com tamanhos lidos dos ficheiros GGUF reais, além de um formulário para modelos personalizados.

## CLI

O `offload.py` é um único ficheiro Python (3.9+, apenas biblioteca padrão). Clone o repositório (o catálogo está em `data/models.json`) ou copie só o `offload.py` e use `--gguf` ou `--params`.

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

| Comando | O que faz |
|---|---|
| `plan --model TAG` | Plano para um modelo do catálogo (`offload.py models` lista-os). |
| `plan --gguf FILE.gguf` | Plano com os tamanhos exatos dos tensores do seu ficheiro. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | Plano para qualquer modelo a partir do seu tamanho. |
| `detect` | Lê as GPUs (`nvidia-smi`), a RAM (`/proc/meminfo`, `sysctl` no macOS) e o disco livre. |
| `gguf-info FILE.gguf [--tensors] [--json]` | Analisa o cabeçalho GGUF: arquitetura, camadas, especialistas, contexto, forma da atenção, cada tensor com o seu tamanho. Uma transferência parcial chega, só o cabeçalho é lido. |
| `swap --size 32G [--apply]` | Mostra os comandos para criar um ficheiro de swap em Linux. Com `--apply` executa-os com `sudo` depois de perguntar. Recusa-se noutros sistemas e quando o disco é demasiado pequeno, e nunca mexe no swap existente. |

Opções da máquina para `plan`: `--gpu rtx4090` (predefinição) ou `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` ou `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## Como são feitas as contas

**Tamanhos dos modelos.** Para os modelos do catálogo, o `scripts/build-catalogue.py` descarrega apenas o cabeçalho GGUF de cada ficheiro da biblioteca do Ollama (alguns MB através de um pedido HTTP com range) e analisa-o. Os bytes dos tensores são divididos em embedding de entrada, camada de saída, camadas repetidas e tensores dos especialistas encaminhados (`ffn_*_exps`). A forma da atenção vem dos próprios tensores de atenção, por isso as camadas de janela deslizante (gpt-oss, Gemma 4), o MLA (DeepSeek, um latente de 576 valores por token e sem cache V) e as camadas de atenção linear com um estado recorrente fixo (Qwen3.5/3.6/3.8) são contadas corretamente.

**Cache KV**, segundo a alocação do llama.cpp:

```
KV = Σ_full_layers (K + V) × pad256(ctx) × bytes_per_value
   + Σ_swa_layers  (K + V) × min(pad256(ctx), pad256(window + 512)) × bytes_per_value
   + recurrent state (f32)
bytes_per_value: f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Colocação.** VRAM utilizável = GPUs × (VRAM − 1 GiB de margem, o valor predefinido de `--fit-target` no llama.cpp) − buffer de cálculo. O llama.cpp coloca primeiro a camada de saída e depois as últimas camadas (`-ngl N` = saída + N−1 camadas; `-ngl all` = tudo). Cada camada custa os seus pesos mais a sua parte da cache KV.

- *Denso / camadas inteiras* (`-ngl` do llama.cpp, `num_gpu` do Ollama): tantas camadas completas quantas couberem.
- *Offload dos especialistas MoE*: todos os pesos que não são de especialistas e a cache KV inteira vão primeiro para a GPU, depois os especialistas de tantas camadas quantas ainda couberem; o resto é `--n-cpu-moe N`. É recomendada a mais rápida das duas.

**RAM e disco.** RAM disponível = RAM − reserva para o sistema operativo (2 GiB por predefinição). A memória anónima (cache KV e buffers de cálculo do lado da CPU) fica primeiro na RAM; os pesos do modelo são mapeados em memória, por isso o que não cabe é lido novamente do ficheiro do modelo. Swap sugerido = 1,1 × tudo o que não cabe, o que cobre os runtimes que não usam mmap.

**Velocidade.** A geração está limitada pela largura de banda. Para cada nível, bytes lidos por token = pesos que não são de especialistas + pesos dos especialistas × especialistas usados/totais + cache KV (o embedding de entrada é uma consulta e não conta):

```
tokens/s ≈ 1 / ( bytes_gpu / (BW_gpu × e_gpu) + bytes_ram / (BW_ram × e_ram) + bytes_disk / BW_disk )
e_gpu = 0.55 … 0.80   e_ram = 0.50 … 0.75
BW_disk = 1.5 … 5 GB/s (NVMe), 0.3 … 0.5 (SATA SSD), 0.05 … 0.15 (HDD)
```

O limite inferior usa o contexto cheio e eficiências pessimistas; o superior, um contexto vazio e eficiências otimistas.

As implementações em JavaScript (`src/calc.js`) e Python (`offload.py`) são verificadas com os mesmos vetores de teste (`tests/vectors.json`).

## Limitações

- A velocidade é uma estimativa da velocidade de **geração** a partir da largura de banda. Ignora o processamento do prompt, o batching, configurações limitadas pelo PCIe, NUMA e CPUs que não conseguem saturar a sua memória. Conte com um acerto dentro de um fator de dois, aproximadamente.
- A leitura a partir do disco pressupõe que a page cache guarda uma boa parte dos pesos mais usados; as taxas reais variam com o modelo e o sistema operativo.
- Os tamanhos dos buffers de cálculo são aproximações dos do llama.cpp; outros runtimes (vLLM, ExLlama, MLX) alocam memória de outra forma.
- A memória unificada do Apple Silicon não é modelada como um caso à parte: introduza como VRAM a parte da RAM que a GPU pode usar e o resto como RAM.
- Com várias GPUs, pressupõem-se placas idênticas e a divisão de camadas predefinida do llama.cpp.
- Os modelos personalizados (sem GGUF) são estimados a partir do número de parâmetros, da quantização e de uma forma de atenção presumida.
- O `detect` obtém o tipo de disco a partir de `/sys`; os discos virtuais dos servidores na nuvem aparecem muitas vezes como rotacionais.

## Correr localmente

```sh
python3 -m http.server 8080          # then open http://localhost:8080/
npm test                             # node --test + python3 -m unittest (no dependencies)
node scripts/build-pages.mjs         # rebuild index.html and fr/index.html
python3 scripts/build-catalogue.py   # refresh data/models.json from the Ollama registry
node scripts/make-vectors.mjs        # regenerate test vectors after a deliberate math change
```

## Contribuir

Os pull requests são bem-vindos, sobretudo para o catálogo:

1. Acrescente a tag do Ollama a `scripts/catalogue-sources.json`.
2. Execute `python3 scripts/build-catalogue.py` (só lê os cabeçalhos GGUF).
3. Execute `npm test` e abra um pull request.

As predefinições de GPU e RAM estão em `data/hardware.json` (e na cópia em `offload.py`, que um teste mantém igual). Indique uma fonte para os valores de largura de banda. Correções ao modelo de velocidade, com números medidos, são muito bem-vindas.

## Hardware insuficiente? Corra-o num servidor

Se a estimativa for demasiado lenta para o seu caso, um servidor com mais RAM ou uma GPU grande corre o mesmo modelo sem ler do disco. A ACLClouds disponibiliza servidores para correr LLMs: https://aclclouds.com/pt/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## Licença

MIT, ver [LICENSE](LICENSE).
