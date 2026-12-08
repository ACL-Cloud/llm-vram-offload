# llm-vram-offload

Запускайте локальную LLM, которая больше вашей VRAM и даже больше вашей RAM. Эта программа рассчитывает, как разделить модель между VRAM видеокарты, оперативной памятью и диском, выводит соответствующие настройки **llama.cpp** и **Ollama** и команды для swap, а также даёт честную оценку скорости в токенах/с.

**Веб-калькулятор: https://acl-cloud.github.io/llm-vram-offload/ru/**

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Калькулятор: gpt-oss 120B на GPU с 24 ГБ и 64 ГБ RAM](docs/screenshot.png)

- **Распределение памяти**: веса, KV-кэш и вычислительные буферы в сравнении с вашей VRAM, RAM и свободным местом на диске.
- **Разделение по слоям**: `-ngl` в llama.cpp и `num_gpu` в Ollama.
- **Выгрузка экспертов MoE**: у моделей mixture-of-experts attention и общие веса остаются на GPU, а тензоры экспертов уходят в RAM (`--n-cpu-moe N`, `--cpu-moe` или `-ot` в старых сборках). Часто это в 2× быстрее, чем разделение целыми слоями.
- **Нехватка RAM**: сколько придётся подгружать с диска, сколько swap добавить и почему будет медленно.
- **Оценка скорости** в виде диапазона, по пропускной способности памяти (VRAM, DDR4/DDR5, NVMe, SATA, HDD).
- **Команды для копирования**: `llama-server`, Modelfile и окружение Ollama, swap в Linux, Windows и macOS.
- **Ссылка, которой можно поделиться**: вся конфигурация хранится в URL.
- **20 актуальных моделей** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) с размерами из настоящих файлов GGUF, плюс форма для своей модели.

## CLI

`offload.py` — это один файл на Python (3.9+, только стандартная библиотека). Клонируйте репозиторий (каталог лежит в `data/models.json`) или скопируйте только `offload.py` и используйте `--gguf` или `--params`.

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

| Команда | Что делает |
|---|---|
| `plan --model TAG` | План для модели из каталога (список выводит `offload.py models`). |
| `plan --gguf FILE.gguf` | План с точными размерами тензоров вашего файла. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | План для любой модели по её размеру. |
| `detect` | Считывает GPU (`nvidia-smi`), RAM (`/proc/meminfo`, в macOS `sysctl`) и свободное место на диске. |
| `gguf-info FILE.gguf [--tensors] [--json]` | Разбирает заголовок GGUF: архитектура, слои, эксперты, контекст, форма attention, каждый тензор с размером. Достаточно частично скачанного файла, читается только заголовок. |
| `swap --size 32G [--apply]` | Выводит команды для создания swap-файла в Linux. С `--apply` выполняет их через `sudo` после подтверждения. Отказывается работать в других системах и при нехватке места на диске и никогда не трогает существующий swap. |

Параметры машины для `plan`: `--gpu rtx4090` (пресет) или `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` или `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## Как считается

**Размеры моделей.** Для моделей из каталога `scripts/build-catalogue.py` скачивает только заголовок GGUF каждого файла из библиотеки Ollama (несколько МБ через HTTP-запрос с range) и разбирает его. Байты тензоров делятся на входной эмбеддинг, выходной слой, повторяющиеся слои и тензоры маршрутизируемых экспертов (`ffn_*_exps`). Форма attention определяется по самим тензорам attention, поэтому слои со скользящим окном (gpt-oss, Gemma 4), MLA (DeepSeek, один латентный вектор из 576 значений на токен и без V-кэша) и слои линейного attention с фиксированным рекуррентным состоянием (Qwen3.5/3.6/3.8) учитываются правильно.

**KV-кэш**, так, как его выделяет llama.cpp:

```
KV = Σ_full_layers (K + V) × pad256(ctx) × bytes_per_value
   + Σ_swa_layers  (K + V) × min(pad256(ctx), pad256(window + 512)) × bytes_per_value
   + recurrent state (f32)
bytes_per_value: f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Размещение.** Доступная VRAM = число GPU × (VRAM − 1 GiB запаса, значение `--fit-target` в llama.cpp по умолчанию) − вычислительный буфер. llama.cpp сначала размещает выходной слой, затем последние слои (`-ngl N` = выходной слой + N−1 слоёв; `-ngl all` = всё). Каждый слой стоит своих весов плюс своей доли KV-кэша.

- *Плотные модели / целые слои* (`-ngl` в llama.cpp, `num_gpu` в Ollama): столько целых слоёв, сколько помещается.
- *Выгрузка экспертов MoE*: все веса, кроме экспертов, и весь KV-кэш сначала идут на GPU, затем эксперты стольких слоёв, сколько ещё помещается; остальное — это `--n-cpu-moe N`. Рекомендуется более быстрый из двух вариантов.

**RAM и диск.** Доступная RAM = RAM − резерв для ОС (по умолчанию 2 GiB). Анонимная память (KV-кэш и вычислительные буферы на стороне CPU) в первую очередь остаётся в RAM; веса модели отображаются в память через mmap, поэтому то, что не поместилось, заново читается из файла модели. Рекомендуемый swap = 1,1 × всё, что не помещается; этого хватает и для сред выполнения без mmap.

**Скорость.** Генерация упирается в пропускную способность. Для каждого уровня байты, читаемые на токен = веса, кроме экспертов + веса экспертов × используемые/все эксперты + KV-кэш (входной эмбеддинг — это поиск по таблице, он не учитывается):

```
tokens/s ≈ 1 / ( bytes_gpu / (BW_gpu × e_gpu) + bytes_ram / (BW_ram × e_ram) + bytes_disk / BW_disk )
e_gpu = 0.55 … 0.80   e_ram = 0.50 … 0.75
BW_disk = 1.5 … 5 GB/s (NVMe), 0.3 … 0.5 (SATA SSD), 0.05 … 0.15 (HDD)
```

Нижняя граница считается для полного контекста и пессимистичной эффективности, верхняя — для пустого контекста и оптимистичной.

Реализации на JavaScript (`src/calc.js`) и Python (`offload.py`) проверяются на одних и тех же тестовых векторах (`tests/vectors.json`).

## Ограничения

- Скорость — это оценка скорости **генерации** по пропускной способности. Не учитываются обработка промпта, батчинг, конфигурации, упирающиеся в PCIe, NUMA и процессоры, которые не могут загрузить свою память полностью. Рассчитывайте на точность примерно в пределах двух раз.
- Подгрузка с диска предполагает, что страничный кэш удерживает заметную часть часто используемых весов; реальная доля попаданий зависит от модели и ОС.
- Размеры вычислительных буферов приблизительно повторяют llama.cpp; другие среды выполнения (vLLM, ExLlama, MLX) распределяют память иначе.
- Единая память Apple Silicon отдельно не моделируется: укажите в качестве VRAM ту часть RAM, которую может использовать GPU, а остальное как RAM.
- Для нескольких GPU предполагаются одинаковые карты и разделение слоёв llama.cpp по умолчанию.
- Свои модели (без GGUF) оцениваются по числу параметров, квантизации и предполагаемой форме attention.
- `detect` определяет тип диска по `/sys`; виртуальные диски на облачных серверах часто определяются как вращающиеся.

## Локальный запуск

```sh
python3 -m http.server 8080          # then open http://localhost:8080/
npm test                             # node --test + python3 -m unittest (no dependencies)
node scripts/build-pages.mjs         # rebuild index.html and fr/index.html
python3 scripts/build-catalogue.py   # refresh data/models.json from the Ollama registry
node scripts/make-vectors.mjs        # regenerate test vectors after a deliberate math change
```

## Участие

Pull requests приветствуются, особенно для каталога:

1. Добавьте тег Ollama в `scripts/catalogue-sources.json`.
2. Запустите `python3 scripts/build-catalogue.py` (он читает только заголовки GGUF).
3. Запустите `npm test` и откройте pull request.

Пресеты GPU и RAM лежат в `data/hardware.json` (и в копии внутри `offload.py`, совпадение проверяется тестом). Для значений пропускной способности, пожалуйста, указывайте источник. Исправления модели скорости с измеренными цифрами очень приветствуются.

## Не хватает железа? Запустите на сервере

Если оценка слишком медленная для ваших задач, сервер с большим объёмом RAM или мощной видеокартой выполнит ту же модель без подгрузки с диска. ACLClouds предлагает серверы для запуска LLM: https://aclclouds.com/ru/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## Лицензия

MIT, см. [LICENSE](LICENSE).
