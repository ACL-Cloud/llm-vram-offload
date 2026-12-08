# llm-vram-offload

Faites tourner un LLM local plus gros que votre VRAM, voire plus gros que votre RAM. L’outil calcule comment répartir le modèle entre la VRAM du GPU, la RAM et le disque, donne les réglages **llama.cpp** et **Ollama** et les commandes de swap, et estime honnêtement la vitesse en tokens/s.

**Calculateur en ligne : https://acl-cloud.github.io/llm-vram-offload/fr/** ([English](https://acl-cloud.github.io/llm-vram-offload/))

[English](README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Español](README.es.md) · [Italiano](README.it.md) · [Português](README.pt.md) · [Русский](README.ru.md)

![Calculateur : gpt-oss 120B avec un GPU de 24 Go et 64 Go de RAM](docs/screenshot.png)

- **Répartition de la mémoire** : poids, cache KV et tampons de calcul face à la VRAM, la RAM et le disque libre.
- **Découpage par couches** : `-ngl` de llama.cpp et `num_gpu` d’Ollama.
- **Déchargement des experts (MoE)** : pour les modèles « mixture of experts », l’attention et les poids partagés restent sur le GPU et les tenseurs d’experts passent en RAM (`--n-cpu-moe N`, `--cpu-moe`, ou `-ot` sur les anciennes versions). Souvent deux fois plus rapide qu’un découpage par couches entières.
- **Dépassement de la RAM** : ce qui sera lu depuis le disque, le swap à ajouter, et pourquoi ce sera lent.
- **Vitesse estimée** sous forme de fourchette, à partir de la bande passante mémoire (VRAM, DDR4/DDR5, NVMe, SATA, disque dur).
- **Commandes à copier** : `llama-server`, Modelfile et environnement Ollama, swap sous Linux, Windows et macOS.
- **Lien partageable** : toute la configuration est dans l’URL.
- **20 modèles récents** (gpt-oss, Qwen3.5, Qwen3.6, Qwen3.8, Qwen3, Qwen3-Coder, DeepSeek-R1, Gemma 4, Llama 3.2) avec des tailles lues dans les vrais fichiers GGUF, plus un formulaire pour un modèle quelconque.

## CLI

`offload.py` est un seul fichier Python (3.9+, bibliothèque standard uniquement). Clonez le dépôt (le catalogue est dans `data/models.json`) ou copiez seulement `offload.py` et utilisez `--gguf` ou `--params`.

```console
$ python3 offload.py detect          # exemple de sortie sur un PC avec une RTX 4090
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

| Commande | Rôle |
|---|---|
| `plan --model TAG` | Plan pour un modèle du catalogue (`offload.py models` les liste). |
| `plan --gguf FICHIER.gguf` | Plan avec la taille exacte des tenseurs de votre fichier. |
| `plan --params 70 --layers 80 [--active 10 --experts 128 --experts-used 8]` | Plan pour n’importe quel modèle à partir de sa taille. |
| `detect` | Lit les GPU (`nvidia-smi`), la RAM (`/proc/meminfo`, `sysctl` sous macOS) et le disque libre. |
| `gguf-info FICHIER.gguf [--tensors] [--json]` | Analyse l’en-tête GGUF : architecture, couches, experts, contexte, forme de l’attention, chaque tenseur et sa taille. Un téléchargement partiel suffit, seul l’en-tête est lu. |
| `swap --size 32G [--apply]` | Affiche les commandes pour créer un fichier d’échange Linux. Avec `--apply`, les exécute avec `sudo` après confirmation. Refuse sur les autres systèmes et si le disque est trop petit, et ne touche jamais au swap existant. |

Options machine de `plan` : `--gpu rtx4090` (préréglage) ou `--vram 24 --gpu-bandwidth 1008`, `--gpus 2`, `--ram 64`, `--ram-type ddr5-2ch` ou `--ram-bandwidth 90`, `--disk nvme|sata|hdd`, `--disk-free 500`, `--ctx 32768`, `--kv f16|q8_0|q4_0`, `--json`.

## Le calcul

**Taille des modèles.** Pour le catalogue, `scripts/build-catalogue.py` télécharge seulement l’en-tête GGUF de chaque fichier de la bibliothèque Ollama (quelques Mo par une requête HTTP partielle) et l’analyse. Les octets des tenseurs sont répartis entre l’embedding d’entrée, la couche de sortie, les couches répétées et les tenseurs d’experts (`ffn_*_exps`). La forme de l’attention est lue sur les tenseurs eux-mêmes : les couches à fenêtre glissante (gpt-oss, Gemma 4), le MLA (DeepSeek, un latent de 576 valeurs par token et pas de cache V) et les couches d’attention linéaire à état récurrent fixe (Qwen3.5/3.6/3.8) sont comptés correctement.

**Cache KV**, selon l’allocation de llama.cpp :

```
KV = Σ_couches_pleines (K + V) × pad256(ctx) × octets_par_valeur
   + Σ_couches_swa     (K + V) × min(pad256(ctx), pad256(fenêtre + 512)) × octets_par_valeur
   + état récurrent (f32)
octets_par_valeur : f16 = 2, q8_0 = 34/32, q4_0 = 18/32
```

**Placement.** VRAM utilisable = GPU × (VRAM − 1 Gio de marge, la valeur par défaut de `--fit-target` dans llama.cpp) − tampon de calcul. llama.cpp place d’abord la couche de sortie, puis les dernières couches (`-ngl N` = sortie + N−1 couches ; `-ngl all` = tout). Chaque couche coûte ses poids plus sa part du cache KV.

- *Couches entières* (`-ngl` de llama.cpp, `num_gpu` d’Ollama) : autant de couches complètes que possible.
- *Déchargement des experts* : tous les poids hors experts et tout le cache KV passent d’abord sur le GPU, puis les experts d’autant de couches que possible ; le reste donne `--n-cpu-moe N`. La plus rapide des deux stratégies est recommandée.

**RAM et disque.** RAM disponible = RAM − réserve système (2 Gio par défaut). La mémoire anonyme (cache KV et tampons de calcul côté processeur) reste en RAM en priorité ; les poids sont projetés en mémoire (mmap), donc ce qui ne tient pas est relu dans le fichier du modèle. Swap proposé = 1,1 × tout ce qui ne tient pas, ce qui couvre les moteurs qui n’utilisent pas mmap.

**Vitesse.** La génération est limitée par la bande passante. Pour chaque niveau, octets lus par token = poids hors experts + poids d’experts × experts utilisés / experts au total + cache KV (l’embedding d’entrée est une simple lecture de ligne et n’est pas compté) :

```
tokens/s ≈ 1 / ( octets_gpu / (BP_gpu × e_gpu) + octets_ram / (BP_ram × e_ram) + octets_disque / BP_disque )
e_gpu = 0,55 … 0,80   e_ram = 0,50 … 0,75
BP_disque = 1,5 … 5 Go/s (NVMe), 0,3 … 0,5 (SSD SATA), 0,05 … 0,15 (disque dur)
```

Le bas de la fourchette prend le contexte plein et des efficacités prudentes, le haut un contexte vide et des efficacités optimistes.

Les implémentations JavaScript (`src/calc.js`) et Python (`offload.py`) sont vérifiées sur les mêmes vecteurs de test (`tests/vectors.json`).

## Limites

- La vitesse est une estimation de la **génération** à partir de la bande passante. Elle ignore le traitement du prompt, le traitement par lots, les configurations limitées par le PCIe, le NUMA et les processeurs incapables de saturer leur mémoire. Comptez sur un facteur deux près.
- La lecture depuis le disque suppose que le cache de pages garde une part équitable des poids utilisés ; le taux réel dépend du modèle et du système.
- Les tampons de calcul sont des approximations de ceux de llama.cpp ; d’autres moteurs (vLLM, ExLlama, MLX) allouent la mémoire autrement.
- La mémoire unifiée d’Apple silicon n’est pas un cas à part : saisissez la part de RAM utilisable par le GPU comme VRAM et le reste comme RAM.
- Le multi-GPU suppose des cartes identiques et le découpage par couches par défaut de llama.cpp.
- Les modèles personnalisés (sans GGUF) sont estimés à partir du nombre de paramètres, de la quantification et d’une forme d’attention supposée.
- `detect` lit le type de disque dans `/sys` ; les disques virtuels des serveurs cloud se déclarent souvent comme rotatifs.

## En local

```sh
python3 -m http.server 8080          # puis http://localhost:8080/
npm test                             # node --test + python3 -m unittest (aucune dépendance)
node scripts/build-pages.mjs         # regénère index.html et fr/index.html
python3 scripts/build-catalogue.py   # met à jour data/models.json depuis le registre Ollama
node scripts/make-vectors.mjs        # regénère les vecteurs de test après un changement voulu du calcul
```

## Contribuer

Les pull requests sont bienvenues, en particulier pour le catalogue :

1. Ajoutez le tag Ollama dans `scripts/catalogue-sources.json`.
2. Lancez `python3 scripts/build-catalogue.py` (il ne lit que les en-têtes GGUF).
3. Lancez `npm test` et ouvrez une pull request.

Les préréglages GPU et RAM sont dans `data/hardware.json` (et la copie dans `offload.py`, maintenues identiques par un test). Merci d’indiquer une source pour les bandes passantes. Les corrections du modèle de vitesse, avec des mesures, sont très bienvenues.

## Pas assez de matériel ? Faites-le tourner sur un serveur

Si l’estimation est trop lente pour votre usage, un serveur avec plus de RAM ou un gros GPU fait tourner le même modèle sans lecture depuis le disque. ACLClouds propose des serveurs pour faire tourner des LLM : https://aclclouds.com/fr/vps/llm?utm_source=github&utm_campaign=llm-vram-offload

## Licence

MIT, voir [LICENSE](LICENSE).
