# Fresque

**Génération d'images en local, avec un éditeur de nœuds, adaptée à votre matériel.**

*[English version](README.md)*

Fresque fait tourner FLUX.2 Klein et FLUX 3 Image Klein sur votre propre PC. C'est une alternative légère à ComfyUI :

- une seule application à lancer : pas d'installation de Python à gérer, pas de nœuds personnalisés à chercher ;
- un planificateur qui choisit le format et la répartition mémoire adaptés à votre carte graphique.

Les workflows s'assemblent dans un éditeur de nœuds, dans le navigateur. Fresque fait aussi l'édition d'images, la composition de plusieurs sujets, l'essayage virtuel, les LoRA et la vérification des visages. D'autres machines du réseau peuvent se joindre au calcul.

![Éditeur de nœuds avec l'aperçu en direct de l'image en cours](docs/images/editor-preview.png)

## Fonctionnalités

- **Éditeur de nœuds** dans le navigateur (LiteGraph). Chaque nœud affiche son état, la machine qui l'exécute et sa progression. L'éditeur a aussi des onglets, annuler / rétablir, des workflows enregistrés en JSON dans `workflows/`, et le glisser-déposer ou le collage d'images.
- **Aperçu en direct** de l'image pendant le débruitage, dans le nœud **Débruitage** qui la produit : avec des débruitages en chaîne, chacun montre le sien.
- **Édition d'images et références** : modifier une image selon une consigne (« la même scène en hiver »), ou combiner jusqu'à 4 images dans un prompt.
- **Traitement par lot** : mettre une série de photos dans un nœud *Lot d'images*, elles sont toutes modifiées de la même façon, l'une après l'autre.
- **Charge des machines en direct** : CPU, RAM, GPU et VRAM de chaque machine, avec un court historique, mis à jour pendant la génération.
- **Débruitages en chaîne** : générer plusieurs images, chacune avec son modèle et ses LoRA, puis les passer en références à un autre débruitage qui les assemble ou les retouche ; le nœud **Aperçu de l'image** montre les images intermédiaires sans les enregistrer.
- **FLUX 3 Image Klein** : débruitage (texte vers image, édition, références) et raffinage de l'Agrandissement ; les nœuds propres à FLUX.2 portent la mention **(FLUX.2)** dans leur titre.
- **Enrichissement du prompt** (« prompt upsampler » de FLUX 3) : une demande courte, en français ou en anglais, est d'abord réécrite en la légende détaillée, en anglais, sur laquelle FLUX 3 a été entraîné ; pour une édition, il regarde les images de référence. Il tourne à partir des fichiers GGUF de llama.cpp, quantifié en NF4 (~7 Go de VRAM, rendus avant le débruitage).
- **Format d'image** : des dimensions prêtes pour FLUX.2 et FLUX 3 Klein (carré, horizontal, vertical ; 1:1 à 21:9), à relier au Débruitage.
- **Composition multi-sujets** et **essayage virtuel** : des nœuds prêts à l'emploi qui numérotent vos images dans le prompt à votre place.
- **Entraînement de LoRA FLUX 3** : choisir un dossier d'images, les faire décrire par le pup de FLUX 3, cocher celles à garder, puis entraîner sur votre carte (transformer gelé en INT8, AdamW 8 bits) ; le LoRA arrive dans le nœud LoRA (FLUX 3). Sur ce PC ou sur une autre machine qui a rejoint l'application, pendant que les autres continuent de générer ; le LoRA revient ici. Aussi en ligne de commande (`fresque train-lora`).
- **LoRA** :
  - déposer les fichiers `.safetensors` dans `models/loras/` ;
  - en enchaîner plusieurs, chacun avec une force de −4 à 4 ;
  - formats : ComfyUI / ai-toolkit, kohya et diffusers.
- **Identité du visage** : la personne générée reprend au plus près le visage d'une photo de référence, dans une autre tenue et une autre pose. Le visage est guidé pendant le débruitage, sans collage.
- **Morphologie** : la personne garde la silhouette de son corps dans une nouvelle pose, grâce à un modèle 3D du corps (SAM 3D Body + MHR) ajusté sur sa photo.
- **Détail du visage** : le visage de l'image produite est régénéré en gros plan puis recollé, pour plus de détails et, avec un visage de référence, plus de ressemblance.
- **Image vers 3D** (TRELLIS.2, dans l'éditeur de nœuds et en ligne de commande) : un modèle 3D texturé (GLB, matériaux PBR, carte de normales et occlusion ambiante) à partir d'une image, en 1 min 30 environ et 3,5 Go de VRAM, sans extension CUDA compilée.
- **Agrandissement** (×1,5, ×2, ×4) : générer en taille moyenne puis agrandir sans flou ni motif inventé. Un réseau de super-résolution ESRGAN (ex. 4x-UltraSharp) travaille par tuiles, avec un raffinage facultatif par le modèle (FLUX.2 ou FLUX 3) à faible débruitage ; les visages restent intacts.
- **Suppression de l'arrière-plan** (BiRefNet, sur le CPU) : une vraie image PNG transparente, pour une image générée ou une photo chargée (ou un lot).
- **Analyse des visages** sur le CPU (OpenCV YuNet + SFace) : compte les visages et vérifie que la personne du résultat est bien celle de la référence.
- **Galerie** :
  - toutes les images, avec leur prompt, graine, modèle, références et LoRA ;
  - recherche ;
  - « Réutiliser les paramètres » remplit le graphe (modèle, encodeur de texte, LoRA…) et redonne la même image ;
  - « Retoucher » fait de l'image une référence.
- **Adaptation automatique au matériel** :
  - choisit BF16, INT8, FP8 natif ou NF4 pour chaque composant ;
  - choisit entre GPU, offload et encodage du texte sur le CPU ;
  - dimensionne les images de référence selon la VRAM libre ;
  - les poids quantifiés sont mis en cache sur disque, pour des démarrages rapides.
- **Encodage en parallèle** : pendant que le GPU débruite, le CPU encode le prompt suivant.
- **Poste partagé** : quand un jeu ou une autre application a besoin du GPU, Fresque se met en pause et libère la VRAM, puis reprend.
- **Plusieurs machines** : d'autres PC du réseau peuvent rejoindre l'application comme workers. Le planificateur prévoit toute la file d'attente et confie chaque job à la machine qui le finira le plus tôt. Chaque machine peut être activée ou désactivée depuis l'éditeur.
- **Mises à jour depuis GitHub** en un clic dans l'éditeur, pour la version portable comme pour un clone git.
- **API HTTP**, documentée sur `/docs` (OpenAPI).
- **Serveur MCP** (`fresque mcp`) : un agent IA comme Claude Code peut générer des images, des sprites détourés et des objets 3D, ou lancer vos workflows enregistrés, et déposer les fichiers directement dans le projet d'un jeu.

## Captures d'écran

| | |
|---|---|
| ![Traitement par lot](docs/images/editor-batch.png) **Traitement par lot** : trois photos transformées en aquarelles avec un seul prompt ; le panneau des machines montre le GPU au travail. | ![Essayage virtuel](docs/images/editor-try-on.png) **Essayage virtuel** : une personne et un vêtement ; l'analyse confirme qu'il s'agit de la même personne (0,95). |
| ![Composition multi-sujets](docs/images/editor-composition.png) **Composition** : une femme et un chien, réunis dans une nouvelle scène. | ![Galerie](docs/images/gallery.png) **Galerie** : chaque image avec ses paramètres, prête à être réutilisée ou retouchée. |

## Configuration requise

| | Minimum | Recommandé |
|---|---|---|
| Système | Windows 10/11 ou Linux | |
| GPU | NVIDIA, 8 Go de VRAM, Turing (RTX 20) ou plus récent, pilote ≥ 580 | 16 Go de VRAM, Ada / Blackwell (RTX 40 / 50) pour le FP8 natif |
| RAM | 16 Go (Klein 4B) | 32 Go (Klein 9B avec l'encodeur sur le CPU) |
| Disque | ~20 Go pour Klein 4B | ~20 Go de plus pour Klein 9B, plus le cache quantifié |

Sans GPU NVIDIA, Fresque fonctionne sur le CPU, mais très lentement.

## Installation

### Windows, version portable (le plus simple)

1. Télécharger `Fresque-<version>-windows-x64` sur la page [Releases](https://github.com/mathgen44/Fresque/releases) et l'extraire n'importe où (Windows 11 ouvre directement les fichiers `.7z` ; sinon, utiliser [7-Zip](https://www.7-zip.org/)).
2. Double-cliquer sur **`Fresque.bat`**. L'éditeur s'ouvre dans le navigateur.

Tout est dans le dossier, Python et PyTorch compris : rien n'est installé sur le PC. Pour désinstaller, supprimer le dossier. La même version fonctionne avec ou sans GPU NVIDIA.

### Windows, depuis le code source

1. Télécharger ou cloner le dépôt :
   ```powershell
   git clone https://github.com/mathgen44/Fresque.git
   ```
2. **Double-cliquer sur `fresque.bat`.**
3. Ouvrir **http://localhost:8420**.

Au premier lancement, `fresque.bat` :

- propose d'installer [uv](https://docs.astral.sh/uv/) s'il est absent (uv gère Python et les dépendances) ;
- installe son propre Python et les dépendances dans `.venv/`, sans jamais toucher au Python du système ;
- choisit PyTorch pour CUDA si `nvidia-smi` est présent, sinon la version CPU (pour imposer un choix : `FRESQUE_TORCH=cu132` ou `cpu`).

Le modèle par défaut, FLUX.2 Klein 4B, est téléchargé depuis Hugging Face à la première génération (environ 16 Go).

### Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/mathgen44/Fresque.git && cd Fresque
uv sync --extra cu132 --extra inference --extra quant --extra server --extra mesh3d   # GPU NVIDIA
# uv sync --extra cpu --extra inference --extra server --extra mesh3d                 # sans GPU NVIDIA
uv run fresque serve
```

`uv run fresque hw` affiche le matériel détecté et signale un PyTorch incompatible avec le GPU.

## Mise à jour

Quand une nouvelle version est publiée sur GitHub, un bouton vert **⬆ Fresque x.y.z** apparaît en haut de l'éditeur. Un clic, une confirmation : Fresque s'arrête, installe la mise à jour et redémarre tout seul ; la page se recharge à son retour. Les générations en cours sont interrompues.

- **Version portable** : seul le code de Fresque est téléchargé (quelques Mo). Les dépendances sont synchronisées sur la nouvelle version : PyTorch n'est retéléchargé que s'il change. Les modèles, images, LoRA, réglages et workflows sont conservés ; les nouveaux exemples de workflows sont ajoutés sans écraser les vôtres.
- **Clone git** : `git pull` sur la branche `main`, puis `uv run` installe les nouvelles dépendances au redémarrage. La mise à jour est refusée si des fichiers suivis ont été modifiés localement.
- La mise à jour en un clic suppose que Fresque a été lancé par `Fresque.bat` / `fresque.bat`. En ligne de commande : `fresque update` vérifie, `fresque update --apply` installe.
- La vérification interroge l'API GitHub au plus toutes les 6 heures. Pour la désactiver : `update: {check: false}` dans `config.local.yaml`.
- Les autres machines qui ont rejoint l'application comme workers se mettent à jour séparément.

## Modèles et LoRA

Les dossiers fonctionnent comme dans ComfyUI : déposer un fichier dans le bon dossier suffit, il apparaît dans l'éditeur en moins de 30 secondes.

```
models/
  diffusion_models/   ex. flux-2-klein-9b-fp8.safetensors
  text_encoders/      ex. qwen_3_8b_fp8mixed.safetensors
  vae/                facultatif (le VAE de FLUX.2 est utilisé par défaut)
  loras/              fichiers LoRA, sous-dossiers permis
  upscale_models/     réseaux de super-résolution ESRGAN (.pth, .safetensors)
  prompt_upsamplers/  « prompt upsampler » de FLUX 3 (GGUF) et sa vision (mmproj), facultatif
```

Fresque reconnaît chaque fichier à son contenu :

- architecture et taille (4B ou 9B) ;
- disposition BFL ou diffusers ;
- fichiers FP8 / NVFP4 / INT8 (dont `int8_convrot`) de ComfyUI, décompressés puis quantifiés à nouveau selon votre GPU.

Il associe aussi au modèle un encodeur de texte compatible : de préférence un Qwen3 texte (ex. `qwen_3_8b_fp8mixed`), non quantifié s'il y en a un. Les encodeurs Qwen3-VL (ex. `qwen3vl_8b_int8_convrot`, prévus pour d'autres modèles dans ComfyUI) ne servent qu'en dernier recours, sans leur partie vision, car FLUX.2 Klein a été entraîné avec Qwen3 texte. FLUX 3 Image Klein, lui, ne prend qu'un encodeur Qwen3-VL.

Quand plusieurs encodeurs conviennent (ex. le même Qwen3 en BF16 et en FP8), `fresque models` les liste tous (« au choix aussi : … ») et le nœud « Modèle » de l'éditeur propose un choix **encodeur de texte** : « automatique » (défaut, le plus fidèle) ou l'un des encodeurs compatibles avec le modèle choisi — la liste suit le modèle, d'après la dimension du texte et la famille (Qwen3 pour FLUX.2, Qwen3-VL pour FLUX 3). Changer d'encodeur ne recharge que l'encodeur, pas le transformer ; un encodeur incompatible est refusé sur le nœud, avec la liste de ceux qui conviennent. Les anciens workflows restent en mode automatique. En ligne de commande : `--text-encoder <nom>` ; par l'API : champ `text_encoder` de la demande.

**Encodeurs de texte GGUF** (llama.cpp) : un fichier `.gguf` de Qwen3 ou de Qwen3-VL déposé dans `text_encoders/` est reconnu comme les autres. Formats acceptés : Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16 et F32 ; les autres (Q2_K, Q3_K, IQ…) sont listés comme ignorés par `fresque models`. Les poids sont décompressés au chargement, puis quantifiés à nouveau selon la carte graphique : un GGUF fait gagner de la place sur le disque, pas de la mémoire vidéo, et un Q4 est un peu moins précis qu'un Q8 ou un FP8. Il sert surtout pour des encodeurs qui n'existent qu'en GGUF (versions modifiées, « abliterated »…). Un GGUF n'est jamais choisi automatiquement devant un `.safetensors` : choisissez-le sur le nœud « Modèle ». Le GGUF d'un Qwen3-VL ne contient que sa partie texte, la seule qui sert ici. Essai (FLUX 3, même graine) : avec `Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf`, l'image est presque identique à celle de `qwen3vl_4b_int8_convrot` ; le premier passage à l'encodeur GGUF prend environ 17 s. Les modèles de débruitage en GGUF ne sont pas pris en charge, et les dépôts diffusers (ex. Klein 4B téléchargé depuis Hugging Face) gardent leur encodeur intégré.

Pour réutiliser les modèles d'une installation ComfyUI sans les copier, ajouter son dossier dans `config.local.yaml` :

```yaml
models:
  extra_paths:
    - D:/ComfyUI/models
```

`fresque.bat models` liste les modèles et LoRA trouvés. Pour chaque fichier ignoré, il donne la raison (par exemple, un LoRA prévu pour un autre modèle de base).

**Pris en charge :**

- FLUX.2 Klein 4B et 9B, avec leurs encodeurs Qwen3 ;
- FLUX 3 Image Klein (base et distillé), avec son encodeur Qwen3-VL 4B (voir ci-dessous) ;
- les LoRA de FLUX.2 Klein et de FLUX 3 Image Klein (les LoKr ne sont pas pris en charge).

**Licences des modèles :** FLUX.2 Klein 4B est publié sous Apache 2.0. Klein 9B est sous une licence non commerciale, FLUX 3 Image Klein sous la FLUX Kommunity License. Consultez la fiche de chaque modèle sur Hugging Face avant d'utiliser ses images.

### FLUX 3 Image Klein

Fresque fait aussi tourner **FLUX 3 Image Klein** (5,6 milliards de paramètres, Black Forest Labs, octobre 2026) pour le **Débruitage** (texte vers image, édition et références) et le **raffinage de l'Agrandissement**. Il faut deux fichiers :

- le modèle, dans `diffusion_models/` (ex. `flux3-image-klein-base-int8-convrot.safetensors` ou `flux3-image-klein-int8-convrot.safetensors` du dépôt `black-forest-labs/flux-3-image-klein-comfy`) ;
- son encodeur de texte **Qwen3-VL 4B**, dans `text_encoders/` (ex. `qwen3vl_4b_int8_convrot.safetensors`, même dépôt). Les encodeurs Qwen3 de FLUX.2 ne lui conviennent pas.

Le VAE est celui de FLUX.2, déjà présent. Fresque reconnaît le modèle à ses poids et distingue les deux versions :

| Version | Réglages du Débruitage | Remarque |
|---|---|---|
| **distillée** (`flux3-image-klein-…`) | ~16 étapes, guidage 1 | conseillée : environ 6 fois plus rapide |
| **base** (`flux3-image-klein-base-…`) | ~50 étapes, guidage 3,5 | deux passes par étape (guidage sans classifieur) ; destinée surtout à l'entraînement de LoRA |

Les fichiers ComfyUI FP8, NVFP4, INT8 (`int8_convrot`) et mixtes sont acceptés : ils sont décompressés, puis quantifiés à nouveau selon votre carte graphique (FP8 sur une RTX 5070 Ti).

**LoRA.** Les LoRA FLUX 3 passent par le nœud **LoRA (FLUX 3)**, ceux de FLUX.2 par **LoRA (FLUX.2)** : chaque nœud ne liste que les LoRA de sa famille, reconnus d'après les couches du fichier. Les fichiers entraînés avec ai-toolkit ou enregistrés par ComfyUI (noms de couches d'origine de BFL) et ceux de diffusers sont acceptés. Un LoRA utilisé avec un modèle de l'autre famille est refusé tout de suite avec un message clair.

**Réservé à FLUX.2.** Les nœuds dont le titre se termine par **(FLUX.2)** ne fonctionnent qu'avec FLUX.2 Klein : **LoRA (FLUX.2)**, **Identité du visage**, **Morphologie** et **Détail du visage**. Avec un modèle FLUX 3, ils s'arrêtent tout de suite avec un message clair. Les autres nœuds (Format d'image, Composition multi-sujets, Essayage virtuel, Supprimer l'arrière-plan, Image vers 3D…) marchent avec les deux familles.

Essais sur une RTX 5070 Ti (transformer en FP8) :

| Essai | Distillé (`flux3-image-klein-int8-convrot`) | Base (`flux3-image-klein-base-nvfp4-bdb`) |
|---|---|---|
| Texte vers image, 768 × 768 | 7,5 s (16 étapes, guidage 1) | 25 s (28 étapes, guidage 3,5) |
| Édition avec une image de référence, 768 × 768 | — | 36 s (28 étapes) |
| Portrait 768 × 1024, puis Agrandissement ×2 avec raffinage 0,25 → 1536 × 2048 | 8,6 s + 27 s (raffinage en 6 étapes) | 25 s + 69 s (raffinage en 10 étapes) |
| Texte vers image, 1024 × 768, sans puis avec un LoRA (rang 128, 258 couches) | 9,8 s → 11,3 s | — |

Le workflow d'exemple *FLUX 3 portrait agrandi* (version distillée) enchaîne le portrait et l'agrandissement.

#### Modifier une image avec FLUX 3 (pose, cheveux, tenue…)

Brancher l'image sur une entrée **référence** du **Débruitage** (une seule référence) et décrire la modification. Réglages conseillés avec le modèle distillé :

- **4 étapes, guidage 1** (défaut du Débruitage). 16 étapes, le réglage de BFL pour le texte vers image, n'apportent presque rien à l'édition, pour un temps 3,5 fois plus long.
- **taille de la référence** cochée : l'image produite reprend le cadrage de l'image de départ, sous 1 Mpx. Pour garder sa résolution (jusqu'à ~4 Mpx), décocher et saisir sa taille : Fresque encode alors la référence exactement à cette taille. Une photo de 1440 × 1792 se modifie en ~21 s (4 étapes).
- **prompt** : une consigne à l'impératif qui nomme ce qui change et en quoi, puis ce qui reste. Par exemple : *« Change her hair color to bright red. Keep her face, identity, expression, the background, the lighting and the framing exactly unchanged. »*. Une consigne plus détaillée (50 à 150 mots, à la manière du « prompt upsampler » de BFL : la pose exacte, les plis du vêtement…) fait mieux suivre les changements de pose.
- **à éviter** : partir de l'image elle-même (débruitage partiel, img2img). Même à 0,95, la modification n'est plus faite : la pose et les cheveux restent ceux de l'original.

Mesures sur des personnes synthétiques (6 modifications × 2 graines : cheveux, pose, tenue). L'identité est la ressemblance SFace avec le visage de départ. Le décor est le SSIM du cadre de l'image (18 % de chaque bord).

| Réglage | Identité | Décor | Temps |
|---|---|---|---|
| 4 étapes | 0,881 | 0,921 | 7,3 s |
| 8 étapes | 0,876 | 0,907 | 13,7 s |
| 16 étapes | 0,893 | 0,905 | 25,8 s |
| 16 étapes, avec « Keep … exactly unchanged » | 0,895 | 0,913 | 23,6 s |
| Sortie 1440 × 1792 / 1600 × 1600 : référence réduite à 1 Mpx (avant) | 0,809 | 0,735 | 12,4 s |
| Idem, référence à la taille de la sortie (maintenant) | 0,851 | 0,896 | 20,9 s |

Avant cette correction, la référence était réduite à 1 Mpx alors que la sortie demandée était plus grande. Ses jetons ne tombaient plus sur ceux de l'image produite, et la personne sortait zoomée et décalée de 4 px en moyenne (0,5 px maintenant). Les éditions sous 1 Mpx ne changent pas, au bit près.

Vitesse : le FP8 dynamique (choisi d'office) est un peu plus rapide que l'INT8 poids seuls (6,6 s contre 7,0 s de débruitage), pour une qualité égale. Le BF16 ne tient pas dans 16 Go avec une référence. torch.compile demande Triton, absent sous Windows. Le NVFP4 demande un autre fichier de poids. Les gains annoncés par NVIDIA (Cache-DiT, attention FP8, CUDA Graphs) passent par TensorRT-LLM, que Fresque n'utilise pas.

#### Enrichir le prompt (« prompt upsampler » de FLUX 3)

FLUX 3 a été entraîné sur des légendes longues et précises. Le **prompt upsampler** de Black Forest Labs (« pup », un Qwen3.5 9B avec une tour de vision) transforme une demande courte en une telle légende : il précise ce qui était laissé ouvert (cadrage, lumière, matières, quelques détails ordinaires) sans changer ce qui était demandé. Pour une édition, il regarde les images de référence et décrit l'image à produire. Fresque le fait tourner à partir de deux fichiers GGUF de llama.cpp, sans le modèle BF16 officiel de 18,8 Go :

- le modèle de texte, d'architecture `qwen35` (ex. `FLUX-3-Image-Klein-pup-Uncensored-Q8_0.gguf`) ;
- sa vision, un fichier `mmproj` (ex. `mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf`), nécessaire seulement pour les éditions.

Déposez-les dans `models/prompt_upsamplers/`, ou laissez-les dans `text_encoders/` ou `diffusion_models/` : `fresque models` les liste sous « Enrichissement du prompt ». Formats : ceux des encodeurs de texte GGUF ci-dessus.

**Utilisation :** cochez **enrichir le prompt** sur le nœud **Encodage du prompt** (désactivé par défaut). Le mode est choisi automatiquement : édition (`i2i`) quand le Débruitage a des images de référence, texte vers image (`t2i`) sinon, avec le format de l'image transmis au pup. Le prompt réécrit s'affiche dans le nœud, il est enregistré dans les métadonnées de l'image (`enhanced_prompt`, à côté du `prompt` d'origine), affiché et copiable dans la galerie ; « Réutiliser les paramètres » recoche l'option (décodage glouton : la même demande donne la même réécriture). En ligne de commande : `--enrichir` ; par l'API : `"enhance_prompt": true` ; en MCP : `enhance_prompt` sur `generate_image`.

**Fonctionnement :** réglages de BFL (`src/flux3/pup.py`) : leurs invites système (`system_prompts.json`, inclus), décodage glouton, `enable_thinking=False`, 3 584 jetons au plus, pénalité de présence 1,5 en texte vers image ; références ramenées à 1 Mpx (une seule), 724² (deux) ou 512² (plus), multiples de 32. Le pup est quantifié en NF4 (mis en cache dans `cache/quantized`, 6,6 Go), FLUX rend sa VRAM avant qu'il tourne, et il repart en RAM juste après : FLUX 3 retrouve toute la carte. Il est libéré de la RAM après 10 minutes sans usage. Une série d'images du même prompt ne le réécrit qu'une fois.

La conversion inverse celle de llama.cpp (`conversion/qwen.py`) : normes RMS centrées sur zéro (llama.cpp ajoute 1), `ssm_a` = −exp(A_log), têtes de valeur du « gated delta net » remises dans l'ordre groupé, patch Conv3d de la vision reconstitué à partir de ses deux moitiés. Un test unitaire la vérifie sur un Qwen3.5 miniature (mêmes poids, mêmes sorties).

Mesures sur une RTX 5070 Ti (16 Go), GGUF Q8_0 + mmproj F16, modèle de texte en NF4, FLUX 3 Image Klein int8-convrot, 16 étapes :

| | |
|---|---|
| Premier chargement (conversion du GGUF + cache NF4 écrit) | 76 s |
| Chargements suivants (depuis `cache/quantized`, 6,6 Go) | ~30 s |
| Réécriture (176 à 345 jetons, ~20 jetons/s) | 10 à 22 s |
| VRAM du pup (texte NF4, vision bf16) | 6,7 Go, pic 7,1 Go |
| Pic de toute la carte pendant une génération | 10,5 Go (FLUX est libéré avant de charger le pup) |

La table des jetons du pup (~1,9 Go) reste en RAM : une recherche par jeton n'y coûte presque rien, et le pup tient ainsi sur une carte de 8 Go (RTX 3070 : pic de 6,4 Go pendant les descriptions d'images).

| Essai | Encodage sans / avec | Jetons produits |
|---|---|---|
| t2i 1024², « un phare sous l'orage » (chargement du pup compris) | 0,4 s / 47,5 s | 281 |
| t2i 1024², une boulangère devant sa boutique | — / 24,6 s | 345 |
| i2i 1024×768, « neige, nuit, guirlandes » | — / 19,4 s | 273 |
| i2i 1024×768, « remplace la voiture par un vélo bleu » | — / 17,1 s | 233 |

Le temps de débruitage ne change pas. Sans enrichissement, le phare sortait par temps calme ; avec, la légende commence par « Full-color outdoor photograph, square composition, showing a lighthouse beneath a storm at night… » et l'image a l'orage et les éclairs. Les éditions suivent mieux la demande (guirlandes colorées, vélo bleu à la place de la voiture).

## Utiliser l'éditeur

Clic droit sur le fond pour ajouter un nœud. Glisser une sortie sur une entrée de même couleur pour les relier. Relâcher un lien dans le vide (tiré d'une sortie ou d'une entrée) ouvre la liste des nœuds compatibles : celui qu'on choisit est créé à cet endroit et relié. **▶ Lancer** (Ctrl+Entrée) exécute le workflow. Double-cliquer sur une image l'ouvre en grand.

**File des lancements.** Comme dans ComfyUI, on peut recliquer sur **▶ Lancer** pendant une génération : chaque clic met en file un lancement avec le graphe tel qu'il est à cet instant (prompt, graine, réglages figés), et les lancements s'exécutent l'un après l'autre. Le champ **×** à côté du bouton met en file plusieurs lancements d'un coup. Le panneau **Exécution** liste le lancement en cours et ceux en attente ; le **×** d'une ligne retire un lancement en attente (ou arrête celui en cours), **Vider la file** retire tous ceux en attente. **■ Arrêter** interrompt le lancement en cours : ses images en attente sont abandonnées, celle en cours de génération s'arrête à l'étape suivante (en général en moins d'une seconde), les images déjà terminées sont conservées, et la file passe au lancement suivant.

Le réglage **graine à chaque lancement** du nœud *Débruitage* fait évoluer la graine d'un lancement à l'autre (comme le *control after generate* de ComfyUI) : **aléatoire** tire une nouvelle graine avant chaque lancement (la graine affichée est celle utilisée), **+1** / **-1** lancent avec la graine affichée puis la changent pour le lancement suivant, **fixe** n'y touche pas. Les workflows enregistrés avec l'ancienne case *graine aléatoire* sont convertis à l'ouverture.

La chaîne de base est :

**Modèle → (LoRA) → Encodage du prompt → Débruitage → Décodage VAE → Enregistrer l'image**

Exemples dans `workflows/` (menu **Ouvrir…**) :

- *Exemple simple* : du texte à l'image.
- *Retouche par lot* : la même consigne appliquée à chaque photo d'un lot.
- *Essayage virtuel* : une personne, un ou deux vêtements, une vérification du visage.
- *Composition multi-sujets* : jusqu'à quatre sujets dans une nouvelle scène.
- *Objet 3D* : texte → image → modèle 3D texturé (GLB), prêt à lancer.
- *Objet 3D deux vues* : choisir une photo de face d'un objet ; Fresque en génère la vue de dos, puis construit le modèle 3D à partir des deux.
- *Assemblage de deux générations* : un chat (Klein 4B) et un chapeau (Klein 9B + LoRA), vus dans deux **Aperçus de l'image**, puis réunis par un troisième débruitage (Klein 9B) au **Format d'image** 4:3.
- *FLUX 3 portrait agrandi* : un portrait généré par FLUX 3 Image Klein, puis agrandi ×2 avec un raffinage par le même modèle (version distillée `flux3-image-klein-int8-convrot` ; à adapter si votre fichier FLUX 3 porte un autre nom).

Pour ajouter une image : bouton **Envoyer une image…** d'un nœud *Charger une image*, déposer un fichier sur le canevas, coller (Ctrl+V), ou glisser une vignette des images récentes.

Les images sont enregistrées dans `outputs/<date>/<préfixe>_<heure>_g<graine>_<id>.png`, avec tous leurs paramètres dans les métadonnées PNG.

### Nœuds

| Nœud | Rôle |
|---|---|
| Modèle | Choisit le modèle (FLUX.2 Klein 4B / 9B ou FLUX 3 Image Klein, fichier ou Hugging Face) |
| LoRA (FLUX.2) | Ajoute un LoRA FLUX.2 avec une force (−4 … 4) ; plusieurs peuvent s'enchaîner |
| LoRA (FLUX 3) | Pareil pour un LoRA FLUX 3 Image Klein |
| Charger une image | Une image à utiliser comme référence |
| Lot d'images | Plusieurs images ; la génération est refaite pour chacune |
| Encodage du prompt | Prompt texte ; option **enrichir le prompt** (« prompt upsampler » de FLUX 3, voir plus haut), le prompt réécrit s'affiche dans le nœud |
| Composition multi-sujets | 1 à 4 sujets + description de la scène |
| Essayage virtuel | Personne + 1 ou 2 vêtements, en image ou seulement décrits, + consignes |
| Format d'image | Largeur et hauteur prêtes pour Klein (1:1, 5:4, 4:3, 3:2, 16:9, 2:1, 21:9, horizontal ou vertical ; ~1, ~0,5 ou ~2 Mpx) |
| Débruitage | Taille (réglée ou reliée à un Format d'image), étapes, guidage, graine, jusqu'à 4 références ; affiche l'aperçu en direct de son image (le dernier reste jusqu'au lancement suivant) |
| Décodage VAE | Latents → image |
| Identité du visage (FLUX.2) | Visage d'une photo repris pendant le débruitage (gros plan + guidage), force réglable |
| Détail du visage (FLUX.2) | Visage régénéré en gros plan, avec un visage de référence facultatif |
| Agrandissement | Image générée ou chargée agrandie ×1,5, ×2 ou ×4 (super-résolution, raffinage facultatif) |
| Supprimer l'arrière-plan | Image générée ou chargée → PNG transparent |
| Analyse des visages | Nombre de visages, ressemblance avec une référence |
| Aperçu de l'image | Affiche l'image d'une étape sans l'enregistrer, et la laisse passer vers la suite |
| Enregistrer l'image | Écrit le PNG et affiche l'image enregistrée |

**Essayage virtuel ou Débruitage avec références ?** Les deux envoient les mêmes images au modèle. L'essayage rédige en plus le prompt à votre place : il numérote les images (« la personne de l'image 1 porte la veste de l'image 2 ») et demande de garder le visage, la pose et le décor. Un vêtement peut venir d'une image, reproduite à l'identique, ou de sa seule description si aucune image n'est reliée ; seule la personne est obligatoire. Avec un simple Débruitage, c'est à vous d'écrire ce prompt.

### Passes successives

Une entrée **référence** accepte aussi la sortie *image* d'un **Décodage VAE** : l'image produite sert alors de référence à une seconde génération (affiner, changer le style, enchaîner plusieurs retouches).

- Le traitement se fait **image après image, de bout en bout** : la première image passe toutes les étapes avant que la deuxième ne commence. Par exemple, un **Lot d'images** relié à **Supprimer l'arrière-plan**, puis au **Débruitage**, enchaîne détourage, génération, puis l'image suivante. Avec 2 images en première passe et 1 en seconde, on obtient 2 images finales.
- Les images de la première passe ne sont **pas enregistrées** dans `outputs/`. Elles s'affichent en aperçu dans le nœud qui les produit (par exemple **Supprimer l'arrière-plan**), et le fichier temporaire qui sert à la passe suivante est supprimé à la fin. Pour les garder, reliez aussi ce nœud à un **Enregistrer l'image** : elles ne sont produites qu'une fois.
- Une génération peut recevoir **plusieurs images produites** (jusqu'à 4 références) : elle attend qu'elles soient toutes prêtes. Chaque combinaison est générée une fois : 2 images d'une passe et 2 d'une autre donnent 4 assemblages. Une image produite ne va pas avec un **Lot d'images** dans la même génération : relier plutôt le lot à la première passe.
- Chaque passe garde **son modèle et ses LoRA** : plusieurs nœuds **Modèle** peuvent coexister dans un graphe (par exemple Klein 4B pour une esquisse rapide, Klein 9B avec un LoRA pour la suite). Le worker change de modèle entre les étapes au besoin (quelques dizaines de secondes à chaque changement).

**Exemple : assembler deux générations.** Deux chaînes *Modèle → Encodage → Débruitage → Décodage VAE* produisent chacune une image (un chat, un chapeau). Leurs sorties *image* vont aux entrées **référence 1** et **référence 2** d'un troisième **Débruitage**, dont le prompt les cite (« le chat de l'image 1 porte le chapeau de l'image 2 »). Seule l'image finale passe par **Enregistrer l'image**. Voir le workflow *Assemblage de deux générations*.

### Aperçu de l'image

Le nœud **Aperçu de l'image** affiche l'image qu'on lui relie (sortie d'un **Décodage VAE**, d'une retouche…) sans l'enregistrer dans `outputs/` ni dans la galerie. Sa sortie laisse passer la même image vers la suite (référence d'un autre débruitage, retouche, enregistrement).

- Il ne refait jamais une image : s'il montre l'image d'une passe, ou une étape d'une génération avant sa retouche (par exemple avant un **Agrandissement**), il prend celle de la génération qui la produit déjà.
- Seul au bout d'une chaîne, il lance la génération sans rien enregistrer : pratique pour essayer un prompt.

### Format d'image

Le nœud **Format d'image** donne une largeur et une hauteur prêtes pour FLUX.2 Klein : multiples de 16, aux proportions usuelles (1:1, 5:4, 4:3, 3:2, 16:9, 2:1, 21:9), en horizontal ou en vertical (3:4, 2:3, 9:16…). Trois tailles : **~1 Mpx** (conseillée, la taille d'entraînement du modèle, ex. 1360 × 768 en 16:9), **~0,5 Mpx** (environ deux fois plus rapide) et **~2 Mpx** (plus de détails, plus lent). Les dimensions choisies s'affichent sous les réglages.

Reliez ses sorties **largeur** et **hauteur** aux entrées du même nom d'un **Débruitage** : ses champs largeur et hauteur sont alors grisés, et la taille reliée l'emporte aussi sur l'option *taille de la référence*. Un même Format peut alimenter plusieurs débruitages.

### Modifier une image au-delà de 1 Mpx (FLUX.2 Klein)

Pour modifier une photo (cheveux, tenue, pose…) en gardant une résolution supérieure à 1 Mpx, branchez-la seule sur une entrée **référence** du **Débruitage**, décochez *taille de la référence* et saisissez une taille aux mêmes proportions (ex. 1440 × 1792). Le pipeline de FLUX.2 ramène toujours ses références à 1 Mpx : le modèle recomposait alors le décor et décalait la personne. Fresque encode désormais cette référence exactement à la taille de l'image produite, comme pour FLUX 3, si la VRAM libre le permet. Sinon, la référence reste à 1 Mpx : déborder en RAM partagée rendrait le débruitage 3 à 25 fois plus lent. Plusieurs références, un autre cadrage ou une sortie sous 1 Mpx ne changent pas.

Mesures sur deux personnes synthétiques, 3 modifications (cheveux, tenue, pose), RTX 5070 Ti 16 Go, 4 étapes. L'identité est la ressemblance SFace avec le visage de départ, le décor est le SSIM hors de la personne, le décalage est celui du centre du visage.

| Sortie 1440 × 1792 | Identité | Décor | Décalage | Débruitage |
|---|---|---|---|---|
| Klein 4B, référence ramenée à 1 Mpx (avant) | 0,904 | 0,622 | 10,6 px | 7,7 s |
| Klein 4B, référence à la taille de la sortie (maintenant) | 0,931 | 0,959 | 4,1 px | 12,5 s |
| Klein 9B (NF4), référence ramenée à 1 Mpx | 0,914 | 0,720 | 4,4 px | ~19 s |
| Klein 9B (NF4), référence à la taille de la sortie | 0,944 | 0,970 | 2,6 px | ~30 s |

La place nécessaire dépend du format du transformer. En NF4 (le choix automatique pour Klein 9B sur une carte de 16 Go), le débruitage réserve environ 35 % de VRAM de moins par jeton qu'en FP8 : Klein 9B en NF4 aligne la référence jusqu'à 1440 × 1792 (pic de 12,1 Go, sans débordement). En FP8, Klein 9B ne tient pas à cette taille (à 1152 × 1440 : pic de 16,7 Go, débruitage de 69 s contre 5,5 s sans référence) et Fresque garde alors la référence à 1 Mpx. Pour profiter de la correction dans ce cas, libérez de la VRAM (autres applications) ou choisissez une sortie plus petite.

| VRAM réservée par le débruitage (RTX 5070 Ti, 0 à 2 références, 1 à 2,6 Mpx) | Mesurée | Estimée avant | Estimée maintenant |
|---|---|---|---|
| Klein 4B ou 9B, transformer en FP8 | 141 à 164 octets par jeton et par unité de largeur | 149 | 149 |
| Klein 4B ou 9B, transformer en NF4 | 71 à 99 | 149 | 102 |
| Exemple : Klein 9B NF4, 1440 × 1792 + référence alignée | 7,2 Go | 12,2 Go (refusée à tort) | 8,6 Go (acceptée) |

### Identité du visage

Pour faire reprendre à la personne générée le visage d'une photo, dans une autre tenue et une autre pose, placez le nœud **Identité du visage** entre l'**Encodage du prompt** et le **Débruitage**, et reliez-y la photo de la personne (entrée **visage de référence**). Il agit pendant la génération, sans rien recoller :

1. **Gros plan** : sur une photo en pied, le visage ne fait que quelques centaines de pixels. Un gros plan carré de ce visage est donc ajouté aux références du débruitage, et le prompt le cite (« Image N is a close-up of the same person's face »). Il occupe une des 4 places de référence.
2. **Guidage par estimation** : à chaque étape, le modèle estime l'image finale. Le nœud y repère le visage, ne décode que cette zone, puis la compare au visage de référence (SFace, rejoué en PyTorch pour en obtenir le gradient). Il corrige ensuite légèrement les latents vers cette identité. Le gros modèle n'est jamais dérivé. La pose, la tenue et le décor restent ceux de la génération.

Le visage de référence peut aussi être une image produite par une autre étape, par exemple une photo (ou un **Lot d'images**) passée par **Supprimer l'arrière-plan**. La même image détourée peut alors servir à la fois de référence du **Débruitage** et de visage de référence : chaque photo est détourée, puis sert aux deux. C'est vrai aussi pour le visage de référence de l'**Analyse des visages** et du **Détail du visage**.

Réglages : **force du guidage** (6 par défaut, 0 pour le gros plan seul) et **gros plan du visage**. Le nœud fonctionne avec les LoRA, dont refcontrol_depth.

Essais sur Klein 9B (personnes synthétiques en pied, nouvelle tenue et nouvelle pose, 4 graines, ressemblance SFace avec la photo) :

| | Femme | Homme |
|---|---|---|
| Référence seule | 0,63 | 0,61 |
| + gros plan | 0,77 | 0,68 |
| + gros plan + guidage (force 6) | 0,84 | 0,76 |

Coût : environ 2 s de plus par image, sans VRAM supplémentaire. À savoir : la tête tend à se tourner un peu plus vers l'objectif, comme sur la photo de référence. Baissez la force ou désactivez le gros plan si la pose de la tête compte plus que la ressemblance.

### Détail du visage

Dans une image en pied, le visage ne couvre que quelques centaines de pixels : ses traits sont peu détaillés et la ressemblance avec la référence s'en ressent. Le nœud **Détail du visage** corrige cela :

1. Il découpe le visage de l'image produite, avec une marge, et l'agrandit (768 px).
2. Il régénère ce gros plan en gardant son cadrage, sa pose, son expression et sa lumière. Avec un **visage de référence**, il reprend les traits de cette personne. La référence est d'abord recadrée sur son visage ; sa pose n'importe pas, car son visage n'est jamais recollé.
3. Il recale le résultat sur le visage d'origine grâce à 5 points (yeux, nez, coins de la bouche). Le modèle cadre souvent le visage un peu plus grand, et l'échelle, la position et la rotation sont ainsi compensées. Il ajuste ensuite les couleurs, puis recolle le visage. Le bord progressif reste à l'intérieur du visage et s'efface là où les deux images diffèrent (mèche, contour) : pas de flou ni de « fantôme » autour. Les cheveux d'origine restent en place.
4. Il **analyse chaque essai** (réglage **essais**, 2 par défaut, une graine différente à chaque fois) :
   - les 5 points du visage régénéré sont comparés à ceux d'origine, et un visage déformé (traits déplacés de plus de 8 % de l'écart entre les yeux) est écarté ;
   - la ressemblance du visage recollé est mesurée (SFace) avec la référence, ou, sans référence, avec le visage d'origine ;
   - le meilleur essai est gardé. S'il ne ressemble pas plus à la référence que l'image de départ, l'image reste **inchangée**. Le journal du worker indique la décision.

À placer entre le **Décodage VAE** et, s'il y en a, la suppression de l'arrière-plan et l'analyse des visages. Réglages : étapes, essais, marge autour du visage, consignes en plus, et **appliquer les LoRA** (désactivé par défaut, car un LoRA de contrôle, de profondeur par exemple, gênerait le gros plan).

Pour comparer, reliez aussi un **Enregistrer l'image** directement au **Décodage VAE** : l'image avant retouche est enregistrée par la même génération, sans la refaire.

Essai sur Klein 9B (personne en pied, 1024×1280, une référence déjà bien reprise, environ 0,88) : sur 4 graines, la ressemblance gagne de 0,004 à 0,011 deux fois, et l'image est gardée telle quelle les deux autres fois. Comptez environ 5 s par essai. Le gain est plus net quand le visage de départ ressemble moins. Sans visage détecté, l'image passe inchangée.

### Morphologie

Le nœud **Morphologie** fait reprendre à la personne générée la **silhouette de son corps** (corpulence, proportions, taille) dans une nouvelle pose et une nouvelle tenue. Il passe par un modèle 3D du corps plutôt que par une simple carte de profondeur de la photo de pose, qui ferait apparaître le corps de quelqu'un d'autre.

1. Le corps de la **personne** est estimé en 3D (SAM 3D Body et modèle de corps MHR de Meta, intégrés à Fresque).
2. Cette forme est **ajustée sur sa silhouette** : la personne est détourée, puis seuls les paramètres de forme et d'échelle sont corrigés pour que le corps 3D remplisse le contour de la photo. SAM 3D Body tend à amincir les corps ronds ; c'est ce que corrige cette étape.
3. La pose est lue sur la photo **pose** (facultative), puis le corps de la personne est remis dans cette pose. Sans photo de pose, une esquisse rapide (quelques étapes) est d'abord générée à partir du prompt et sert de pose.
4. Le corps est rendu en carte de profondeur, et la génération finale utilise le LoRA **refcontrol_depth** : la carte est l'image 1, la photo de la personne l'image 2.

À placer entre l'**Encodage du prompt** (ou l'**Identité du visage**) et le **Débruitage**. Dans le prompt, la personne est l'**image 2** : écrivez par exemple « the person from image 2 ». Le nœud occupe 2 des 4 places de référence.

Réglages :

- **force** : force du LoRA de profondeur (1 par défaut) ;
- **ajustement** : force de l'ajustement sur la silhouette (0,3 par défaut, 0 pour l'estimation brute). Au-delà de 0,3, les corps ronds ne gagnent plus rien et tendent à s'arrondir trop ; pour une personne mince, 0 convient aussi ;
- **esquisse** : nombre d'étapes de l'esquisse, sans photo de pose.

Avec « taille de la référence », l'image prend la taille de la photo de pose.

Fichiers nécessaires :

- le point de contrôle **SAM 3D Body** (`sam-3d-body-dinov3.ckpt`, 2,1 Go), accessible sur demande sur la page Hugging Face [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3). Placez-le dans `models/body/`, ou laissez-le dans le dossier `detection/` d'une installation ComfyUI déclarée dans `models.extra_paths` ;
- le LoRA **refcontrol_depth** de Klein 9B, dans `models/loras/` ;
- les fichiers du modèle de corps MHR (environ 700 Mo une fois décompressés), téléchargés au premier usage depuis GitHub dans `models/body/mhr/`.

Le modèle tient environ 2,2 Go de VRAM ; l'estimation prend 0,1 s et l'ajustement environ 3 s par personne (gardés en cache tant que la photo ne change pas). Le détourage de la personne utilise le même modèle BiRefNet que **Supprimer l'arrière-plan**, chargé une seule fois.

Essais sur Klein 9B (personnes synthétiques, corpulence ronde et mince, debout et assises) :

- la pose de la carte est respectée exactement, sans que le corps de la photo de pose ne se mêle au résultat ;
- l'ajustement sur la silhouette rend les corps ronds nettement plus fidèles qu'avec l'estimation brute ;
- une génération guidée par la seule photo de la personne garde parfois aussi bien, voire mieux, sa corpulence, mais sans maîtrise de la pose.
- une **force** de 0,6 au lieu de 1 ne change presque rien ;
- sans photo de pose (pose tirée d'une esquisse), la corpulence ronde est la mieux gardée : l'esquisse part déjà de la photo de la personne.

### Agrandissement

Le nœud **Agrandissement** agrandit une image sans la détériorer. L'idée : générer en taille moyenne (~1024 px, la résolution native de Klein), puis agrandir. Relier la sortie d'un **Décodage VAE** ou d'une retouche (**Détail du visage**), ou une **image chargée** (ou un **Lot d'images**) pour agrandir des images existantes sans rien générer.

Réglages :

- **facteur** : ×1,5, ×2 ou ×4 ;
- **réseau** : le réseau de super-résolution ; « auto » prend 4x-UltraSharp s'il est présent, sinon RealESRGAN_x4plus, sinon le premier trouvé ;
- **raffinage** : 0 (par défaut) = super-résolution seule. De 0,15 à 0,3, chaque tuile de 1024 px repasse dans Klein en img2img à faible débruitage, avec un prompt neutre (plus les **consignes**), pour des textures plus naturelles. Au-delà, des détails peuvent changer ;
- **protéger les visages** : pendant le raffinage, les visages gardent le résultat de la super-résolution, sans aucune retouche.

Comment ça marche :

1. Le réseau ESRGAN (×4) reconstruit les détails par tuiles de 512 px, avec 24 px de contexte rognés ensuite : aucun raccord visible. L'image est ensuite ramenée au facteur voulu (Lanczos). Le réseau ne fait qu'affiner ce qui existe : rien n'est inventé.
2. Le raffinage (facultatif) découpe l'image en tuiles de 1024 px qui se recouvrent de 192 px, fondues entre elles. Seules les hautes fréquences du raffinage sont gardées : couleurs et formes restent celles de l'étape 1, sans dérive d'une tuile à l'autre. Pour une image chargée, relier un nœud **Modèle** à l'entrée « modèle » (sinon Klein 4B) ; une image générée est raffinée par son propre modèle. Les LoRA ne sont pas appliqués.

Mesures (RTX 5070 Ti, Klein 9B fp8 chargé, portrait de 1024 px) :

| Réglage | Durée | Résultat |
|---|---|---|
| ×2, 4x-UltraSharp | 3 s | le plus net et le plus fidèle : pores, rides, mailles ; texte flou du décor laissé flou |
| ×2, RealESRGAN_x4plus | 5 s | peau lissée, aspect « peinture » |
| ×2, UltraSharp + raffinage 0,25 | 33 s (9 tuiles) | mailles moins dures, visage inchangé, un peu moins fidèle |
| ×4, 4x-UltraSharp | 3 s | 4096 px |
| ×4, UltraSharp + raffinage 0,25 | 91 s (25 tuiles) | pic de VRAM de 15,2 Go pour toute la carte |

Les réseaux se rangent dans `models/upscale_models/` (ou le dossier `upscale_models/` d'une installation ComfyUI ajoutée à `extra_paths`) ; Fresque n'en télécharge aucun. Les formats ESRGAN d'origine et BasicSR / Real-ESRGAN sont lus, en `.pth` ou `.safetensors`. Le réseau RRDBNet est réécrit en PyTorch pur (`src/fresque/upscale.py`). Vérifiez la licence du réseau choisi :

- RealESRGAN_x4plus : BSD-3-Clause (usage commercial permis) ;
- 4x-UltraSharp : CC BY-NC-SA 4.0 (pas d'usage commercial) ;
- 4x_Nickelback : GPL-3.0.

### Suppression de l'arrière-plan

Le nœud **Supprimer l'arrière-plan** détoure le sujet : le résultat est un PNG dont l'arrière-plan est transparent, avec un contour progressif (cheveux).

- Relier la sortie d'un **Décodage VAE** pour détourer l'image générée, ou une **image chargée** (ou un **Lot d'images**) pour détourer des photos sans rien générer.
- Le modèle BiRefNet lite (licence MIT, ~215 Mo) est téléchargé au premier usage dans `models/background/`. Il tourne sur le processeur, environ 5 s par image, sans prendre de VRAM à la génération.
- Une image détourée peut servir de référence à une autre génération : la transparence y est remplacée par du blanc.

### Analyse des visages

Le nœud contrôle l'image **générée**, pas une photo chargée :

1. Relier son entrée **image produite** à la sortie *image* du **Décodage VAE**, et sa sortie à **Enregistrer l'image**. L'image passe sans être modifiée.
2. Facultatif : relier une photo (**Charger une image** ou **Lot d'images**) à **visage de référence**.

Le résultat s'affiche dans le nœud : le nombre de visages et, avec une référence, un score de ressemblance de 0 à 1 (similarité SFace).

- **Au-delà de 0,36** (seuil publié avec SFace) : probablement la même personne.
- **Au-delà de 0,5** : bonne ressemblance.
- Deux photos différentes d'une même personne donnent en général **0,4 à 0,7**. Un score de 1 n'est atteint que pour une image identique.
- Un résultat entre 0,53 et 0,59 est donc bon. La capture de l'essayage virtuel atteint 0,95 parce que le visage y est presque recopié depuis la photo.

### Traitement par lot

Ajouter un nœud **Lot d'images** et le relier là où l'on relierait une seule image : une référence du Débruitage, un sujet, la personne d'un essayage, ou le visage de référence de l'analyse des visages.

- Ajouter des photos avec **Ajouter des images…** (plusieurs à la fois) ou en déposant des fichiers sur le nœud. Le **×** d'une vignette la retire.
- Chaque photo donne un job, avec le même prompt et la même graine : toute la série est modifiée de la même façon. Avec « taille de la référence », chaque résultat garde le cadrage de sa propre photo.
- Si l'analyse des visages prend le lot comme référence, chaque résultat est comparé à sa propre photo.
- Le nœud indique combien de photos sont traitées. Un seul lot par chaîne, 1000 images au plus par lancement.

### LoRA

1. Déposer le fichier dans `models/loras/`.
2. Ajouter un nœud **LoRA (FLUX.2)** ou **LoRA (FLUX 3)**, selon le modèle, entre **Modèle** et le nœud d'encodage.
3. Choisir le fichier (le premier LoRA trouvé est présélectionné) et régler la force. La liste se remplit dès que la machine a chargé son modèle, quelques secondes après le démarrage, sans recharger la page. Après avoir ajouté ou retiré un fichier pendant que Fresque tourne, cliquer sur **⟳ Modèles et LoRA** en haut du panneau des machines.

Une force de 0 désactive le LoRA sans retirer le nœud.

Le LoRA est appliqué à la volée, sans modifier les poids du modèle :

- cela fonctionne avec tous les formats quantifiés, et aussi quand la VRAM manque et que le modèle est chargé par blocs ;
- changer de LoRA ou de force ne demande aucun rechargement ;
- une image produite ensuite sans LoRA est identique, au pixel près, à celle du modèle d'origine.

Un LoRA prévu pour un autre modèle de base (4B ou 9B, FLUX.2 ou FLUX 3) est refusé avec un message clair.

### Entraîner un LoRA (FLUX 3 Image Klein)

Bouton **Entraîner un LoRA** dans la barre d'outils : Fresque entraîne un LoRA FLUX 3 sur vos propres images, sur votre carte graphique, sans autre logiciel à installer.

1. **Nouveau projet** : donner un nom (ce sera celui du LoRA) et choisir le dossier des images avec **Parcourir…** (sous-dossiers compris). Une description déjà présente à côté d'une image (`photo.txt`, comme pour kohya et ai-toolkit) est reprise.
2. **Décrire les images** : le pup de FLUX 3 (le même modèle que pour l'enrichissement du prompt, avec sa vision `mmproj-…gguf`) rédige pour chaque image une description détaillée en anglais, dans le style des légendes sur lesquelles FLUX 3 a été entraîné (~12 s par image). Les descriptions s'affichent au fur et à mesure et restent modifiables à la main.
3. **Cocher** les images à garder : un clic sur la vignette coche ou décoche, un double-clic l'ouvre en grand. Une taille en orange signale une image plus petite que la résolution choisie.
4. **Mot déclencheur** (ex. `zorblin`) : mis en tête de chaque description ; l'écrire dans vos prompts pour appeler le LoRA.
5. **Descriptions** :
   - **mode sujet** (défaut, pour un personnage ou un objet) : le pup décrit la pose, la scène, la lumière et le cadrage, mais pas l'apparence du sujet, qu'il nomme par le mot déclencheur. Le LoRA lie ainsi l'apparence à ce mot. Sans mot déclencheur, les descriptions sont complètes ;
   - **complètes** (pour un style ou une ambiance) : tout est décrit.
6. **Préréglage**, puis **Lancer l'entraînement** (les images sans description sont d'abord décrites).

| Préréglage | Résolution | Pas | Rang | Durée sur une RTX 5070 Ti |
|---|---|---|---|---|
| Rapide | 512 px | 1000 | 16 | ~13 min |
| **Équilibré** (défaut) | 768 px | 1500 | 32 | ~43 min |
| Qualité | 1024 px | 2000 | 32 | ~1 h 30 |

Les **réglages avancés** donnent la résolution, le nombre de pas, le rang, le taux d'apprentissage (1e-4), la fréquence des échantillons et des sauvegardes, la graine et les prompts des échantillons.

Pendant l'entraînement, la page montre la perte, la vitesse, le temps restant, le pic de VRAM et des **échantillons** (avant l'entraînement, puis tous les 250 pas). Les générations sont suspendues : les workers se mettent en pause et rendent leur VRAM, puis reprennent à la fin. **Arrêter** fait un arrêt propre : sauvegarde de reprise et LoRA du moment ; **Lancer l'entraînement** reprend ensuite là où il s'était arrêté (sauf avec « repartir de zéro »).

Le LoRA terminé est enregistré dans `models/loras/<nom>.safetensors`, au format d'ai-toolkit (noms de couches de BFL), lisible par Fresque et par ComfyUI. Il apparaît aussitôt dans le nœud **LoRA (FLUX 3)** et sert avec les deux versions de FLUX 3, distillée et base.

Ce qu'il faut :

- le modèle FLUX 3 Image Klein **base** (non distillé : BFL le recommande pour l'entraînement de LoRA), par exemple `flux3-image-klein-base-int8-convrot.safetensors` du dépôt [black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy), dans `models/diffusion_models/` ;
- le pup de FLUX 3 et sa vision, pour les descriptions (voir *Enrichir le prompt*) ;
- 10 à 30 images variées d'un même sujet ou d'un même style.

Comment c'est fait, pour une carte de 16 Go :

- les images sont redimensionnées et rognées au centre dans des **seaux de rapport d'aspect** (du portrait 1:2,5 au paysage 2,5:1, côtés multiples de 16, surface proche de la résolution choisie au carré) ;
- les images (VAE) et les descriptions (encodeur Qwen3-VL) sont encodées **une seule fois** et mises en cache dans `training/<nom>/cache/` ; l'encodeur et le VAE quittent ensuite la VRAM ;
- le transformer est gelé en **INT8** (le gradient le traverse ; le FP8 natif n'a pas de dérivée dans PyTorch) ; LoRA en FP32 calculé en BF16, **points de contrôle du gradient**, **AdamW 8 bits** (bitsandbytes) ;
- objectif de « flow matching » du modèle, avec le décalage de son calendrier de bruit (6,93) ; 5 % des pas sans description, pour garder le guidage sans classifieur.

Mesures sur une RTX 5070 Ti (16 Go), 15 images, 768 px, rang 32 :

- descriptions : 16 images en 3 min (pup en NF4) ;
- entraînement : 1500 pas en 43 min au total, soit 1,47 s par pas (préparation du cache, chargement et 7 séries d'échantillons compris) ;
- pic de VRAM : 7,1 Go alloués par PyTorch (~10,4 Go occupés sur la carte), pic de RAM : 18 Go ;
- à 512 px : 0,63 s par pas (6,7 Go) ; à 1024 px : 2,55 s par pas (8,0 Go).

Sur une carte de 8 Go (RTX 3070, Linux) : à 512 px, 4,6 s par pas, pic de 7,0 Go sur la carte (préréglage « rapide » : ~1 h 15) ; 768 px tient tout juste (7,9 Go sur 8), sans marge.

**Entraîner sur une autre machine.** Une machine qui a rejoint l'application (`fresque worker --coordinator …`, voir [Plusieurs machines](#plusieurs-machines)) apparaît dans la liste **Entraîner sur** de la page. Les images, choisies sur ce PC ou dans un dossier de l'autre machine (**Dossier des images, sur** dans le formulaire d'un nouveau projet ; ce dossier est copié dans le projet pour les vignettes et les descriptions, et l'entraînement là-bas reprend les originaux), lui sont envoyées ; elle lance le même `fresque train-lora`, et l'avancement, la perte, les descriptions et les échantillons s'affichent ici comme pour un entraînement local. Le LoRA terminé revient tout seul dans `models/loras/` de ce PC. Seuls les workers de la machine qui entraîne se mettent en pause : les autres machines continuent de générer. Un entraînement lancé sur le PC lui-même ne met de même en pause que les workers du PC. S'il manque à l'autre machine un modèle nécessaire à l'entraînement (FLUX 3 « base », encodeur Qwen3-VL, pup et sa vision), la page et le panneau des machines le signalent et proposent de le copier depuis ce PC.

Le PC principal peut être fermé ou éteint pendant un tel entraînement : l'autre machine continue, garde l'avancement, les descriptions, les échantillons et le LoRA, et les renvoie dès que Fresque tourne à nouveau sur le PC (le PC garde le travail et ses jetons de transfert dans `training/_distants.json`, valables 7 jours). De même, relancer Fresque sur l'autre machine (mise à jour, `systemctl restart fresque`) n'arrête pas l'entraînement : il en reprend le suivi au démarrage. Les descriptions sont enregistrées des deux côtés au fil de l'eau.

Mesuré depuis un PC à RTX 5070 Ti pilotant une machine à RTX 3070 (16 images synthétiques d'un dossier de l'autre machine, dont 2 décrites là-bas par le pup, 512 px, rang 16, 40 pas) : 1,41 s par pas, pic de 6,9 Go, environ 4 minutes en tout avec le chargement du pup et 3 séries d'échantillons ; pendant ce temps le PC a généré 183 images (512 px, 4 pas), aucune n'est partie vers la machine qui entraînait, et le LoRA est revenu identique (même SHA-256).

![Sans et avec le LoRA d'essai, modèle distillé](docs/images/lora-flux3-comparaison.jpg)

Essai sur 15 images synthétiques d'une peluche inventée (« zorblin »), modèle distillé, 16 étapes, même graine : sans le LoRA, FLUX 3 ne connaît pas ce nom ; avec lui (mode sujet), il reprend la créature (œil unique, bois orange, zigzag jaune) dans des scènes qu'il n'a jamais vues, y compris à deux exemplaires. Avec des descriptions complètes, le même entraînement ne reprenait que l'allure générale (couleur, zigzag), souvent avec deux yeux : d'où le mode sujet par défaut.

En ligne de commande, les mêmes étapes :

```powershell
fresque.bat train-lora D:\images\ma_mascotte --nom ma_mascotte --declencheur zorblin
```

Options : `--descriptions sujet|detail`, `--preset rapide|equilibre|qualite`, `--pas`, `--rang`, `--resolution 512|768|1024`, `--lr`, `--echantillons N`, `--action caption|train` (seulement décrire, ou seulement entraîner), `--redecrire`, `--recommencer`, `--racine` (dossier des projets), `--sortie` (dossier du LoRA). Relancer la même commande reprend un entraînement interrompu. Si l'application tourne, les workers de cette machine se mettent en pause pendant ce temps (les autres machines continuent de générer) ; la page **Entraîner un LoRA** suit aussi un entraînement lancé ainsi.

## Image vers 3D

Dans l'éditeur, le nœud **Image vers 3D** transforme une image en modèle 3D texturé ; **Enregistrer le modèle 3D** lance le calcul et affiche le résultat :

```
Charger une image ──▶ Image vers 3D ──▶ Enregistrer le modèle 3D
Décodage VAE ───────┘   (ou un nœud de retouche, ou un lot d'images)
```

- en entrée : une image générée (sortie d'un **Décodage VAE** ou d'une retouche), une image chargée, ou un **lot d'images** (un modèle par image). Une image générée qui est aussi enregistrée avec **Enregistrer l'image** n'est générée qu'une fois ;
- réglages : graine, résolution (1024, ou 1536 pour une forme plus fine), nombre de faces après simplification, taille des textures (1024, 2048 ou 4096), **relief** (activé par défaut, voir plus bas) ;
- le nœud d'enregistrement affiche l'image détourée ; un **double-clic** ouvre le visualiseur 3D : glisser pour tourner, clic droit pour déplacer, molette pour zoomer, double-clic pour recadrer, vue grise sans texture, relief activé ou non, bouton **Télécharger le GLB**. Le visualiseur est intégré à l'éditeur (WebGL2, sans bibliothèque) ;
- le fichier `.glb` est écrit dans le dossier des images (`<préfixe>_<heure>_g<graine>_<job>.glb`).

**Relief.** Le maillage exporté est simplifié (200 000 faces au lieu de plusieurs millions), ce qui efface gravures, coutures et arêtes vives. Fresque les recuit dans deux textures du GLB, lues par tous les lecteurs glTF (Blender, Visionneuse 3D de Windows, three.js…) :

- une **carte de normales** (espace tangent, avec les tangentes des sommets) : l'orientation du maillage complet, moyennée dans les voxels de texture et projetée sur le maillage simplifié. La moyenne ne dépend pas du sens des faces : les parois doubles très minces (verre, tôle) ne s'annulent pas ;
- l'**occlusion ambiante**, rangée dans le canal rouge de la texture métal/rugosité : 32 rayons par texel avancent dans une grille d'occupation du maillage complet, des deux côtés de la surface, et les creux s'assombrissent.

La cuisson ajoute environ 1 seconde. Avec la carte de normales en JPEG, le GLB de la lanterne passe de 15 à 22,5 Mo. Décocher **relief** (ou `--no-relief`) donne un fichier plus léger.

**Bouchage des trous.** Le maillage extrait par TRELLIS.2 est ouvert par endroits : des milliers de petites lacunes là où la grille creuse s'interrompt, souvent sur les parois fines. Avant la simplification, Fresque repère les boucles de bord (et les chaînes de bord ouvertes qui s'arrêtent sur une arête non manifold) et referme chaque boucle dont le périmètre reste sous 1,2 % de la taille de l'objet par un éventail de triangles orientés comme leurs voisins. Sur la lanterne d'essai, 14 523 trous sont bouchés en 1 seconde environ, et les vraies ouvertures (les aérations) restent ouvertes. Décocher **boucher les petits trous** (ou `--keep-holes`) garde le maillage brut.

**Plusieurs vues.** Avec une seule photo, le dos de l'objet est imaginé par le modèle. Jusqu'à trois autres photos du même objet (de dos, de côté…) se relient aux entrées **vue 2**, **vue 3** et **vue 4** de **Image vers 3D**, chacune par son propre nœud **Charger une image** (ou `--view`, une fois par photo). Chaque vue est détourée et encodée à part, puis à chaque pas de l'échantillonnage la prédiction du modèle est la moyenne de ses prédictions pour chaque vue (le mode « multidiffusion » du premier TRELLIS). Les vues n'ont pas besoin d'angle de prise de vue, mais elles doivent montrer le même objet. Sur un robot jouet portant une plaque de métal dans le dos, le modèle tiré d'une seule vue a le dos rouge uni, celui qui a reçu une vue de dos retrouve la plaque. Chaque vue ajoute une vingtaine de secondes (106 s au lieu de 88 s avec deux vues, modèle chargé).

L'étape (rôle `mesh3d` du worker) tourne sur le GPU, une étape à la fois. S'il reste moins de 9 Go de VRAM libre (12 Go en 1536), le modèle d'image passe d'abord en RAM : sinon Windows déborde en mémoire partagée et tout ralentit. TRELLIS.2 occupe environ 15 Go de RAM une fois chargé : il le reste tant que les tâches 3D se suivent et il est libéré après 5 minutes sans tâche 3D. Sur la RTX 5070 Ti, une tâche 3D prend 82 s une fois TRELLIS.2 chargé, plus environ 35 s de chargement pour la première.

`fresque image3d` fait la même chose en ligne de commande. Elle transforme une image en modèle 3D texturé (GLB avec matériaux PBR : couleur, métal, rugosité) grâce à [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) de Microsoft (licence MIT) :

```powershell
fresque.bat image3d photo.png                        # 1024 voxels, 200 000 faces, textures 2K
fresque.bat image3d photo.png --resolution 1536 --faces 400000 --texture 4096
fresque.bat image3d photo.png --no-relief           # sans carte de normales ni occlusion
fresque.bat image3d photo.png --keep-holes          # laisse les petits trous ouverts
fresque.bat image3d face.png --view dos.png         # plusieurs vues du même objet
```

Le sujet est détouré avec le même BiRefNet que **Supprimer l'arrière-plan** ; une image avec transparence est utilisée telle quelle. Le modèle est écrit dans `outputs/` sous le nom `<date>_<graine>.glb` et s'ouvre dans la Visionneuse 3D de Windows, Blender ou tout lecteur glTF.

Le code officiel demande des extensions CUDA compilées (FlexGEMM, O-Voxel, CuMesh, nvdiffrast), difficiles à construire sous Windows. Fresque garde les définitions des modèles de Microsoft (`src/fresque/trellis2/`, `LICENSE-TRELLIS.txt`) et remplace chaque extension par du PyTorch pur : convolution 3D creuse, attention (SDPA), table des voxels, extraction du maillage, rastérisation UV et cuisson des textures. La simplification du maillage et le dépliage UV utilisent fast-simplification et xatlas (MIT, extra `mesh3d`).

**Poids** (environ 9,6 Go). Fresque les cherche dans `models/` et dans `models.extra_paths` :

- les fichiers réempaquetés par Comfy-Org, qu'une installation ComfyUI a peut-être déjà : [`trellis_2_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/diffusion_models) (les quatre modèles de flux, INT8 décompressé au chargement), [`trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors` et `dino_v3_L_naf_fp32.safetensors`](https://huggingface.co/Comfy-Org/Pixal3D/tree/main) ;
- ou les fichiers officiels de [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/main/ckpts) et `ss_dec_conv3d_16l8_fp16` de [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large/tree/main/ckpts), plus DINOv3 ViT-L/16 (accès restreint sur Hugging Face).

Mesures sur une RTX 5070 Ti (16 Go), image d'une lanterne, premier lancement (chargement compris) :

| Réglage | Génération | Export | Pic de VRAM |
|---|---|---|---|
| 1024, 200 000 faces, textures 2K | 74 s | 12 s | 3,3 Go |
| 1536, 400 000 faces, textures 4K | 139 s | 26 s | 6,2 Go |

Un seul modèle est sur le GPU à la fois. Les matières transparentes (verre) ressortent opaques, comme dans le pipeline officiel.

## Performances

Mesures sur une RTX 5070 Ti (16 Go) avec un Ryzen 7 9800X3D, en 1024×1024 et 4 étapes, PyTorch 2.15 (CUDA 13.2) :

| Modèle | Configuration choisie par le planificateur | Temps par image |
|---|---|---|
| Klein 4B | Transformer FP8 + encodeur INT8 | 1,9 s |
| Klein 9B | Transformer FP8, encodeur sur le CPU en BF16 | 3,4 s (+3,1 s pour encoder un prompt nouveau, fait sur le CPU pendant que le GPU traite l'image précédente) |
| Klein 9B + LoRA (rang 32) | idem | +0,5 s |
| Klein 9B, essayage virtuel (2 références, 832×1216) | idem, références dimensionnées selon la VRAM libre | ~13 s |

Sur une RTX 3070 (8 Go), Klein 4B prend 5,0 s par image et Klein 9B 9,2 s (NF4).

Avec deux PC (5070 Ti + 3070), la même série passe de 3,3 à 2,4 s par image.

## Panneau des machines

Le panneau de droite liste les machines, chacune avec des jauges en direct pour le CPU, la RAM, le GPU (avec sa température) et la VRAM, et un graphique des deux dernières minutes (CPU en vert, GPU en bleu, VRAM en violet). Les valeurs portent sur toute la machine, pas seulement sur Fresque.

**Détail de la mémoire**, sous le graphique, montre ce qui occupe la VRAM et la RAM dans Fresque, mis à jour toutes les 5 secondes :

- chaque composant du modèle avec son format (par exemple le transformer en fp8dyn, ou l'encodeur de texte sur le processeur) ;
- chaque LoRA, actif ou en cache ;
- les prompts encodés et les résultats intermédiaires ;
- la mémoire du calcul en cours, la réserve de PyTorch, et Python avec ses bibliothèques.

La ligne **Autres** représente le reste de la machine : le contexte CUDA, les autres applications et le système.

Quand la dernière image ne tenait pas dans la VRAM libre, un **avertissement** s'affiche sous le détail. Il indique ce qui manquait et la place prise par les autres applications. Sous Windows, ce dépassement ne provoque pas d'erreur : le pilote déborde en RAM partagée et le débruitage devient 5 à 10 fois plus lent. Pour l'éviter, fermer des applications qui utilisent le GPU (navigateur, Discord, Steam…), réduire la taille de l'image ou des références, ou choisir un modèle plus léger.

L'interrupteur à côté du nom d'une machine l'active ou la désactive. Une machine désactivée termine sa tâche en cours, puis ne reçoit plus de travail ; le réglage est conservé au redémarrage de l'application. Si toutes les machines sont désactivées, les lancements attendent qu'une machine soit réactivée.

Sous le nom de chaque machine : sa carte graphique et ce qu'elle fait (**libre**, **génère**, **entraîne** un LoRA). Un avertissement s'affiche s'il lui manque un modèle nécessaire pour entraîner un LoRA, avec un bouton pour le copier depuis cette machine par le réseau local.

Le bouton **⟳ Modèles et LoRA** demande à chaque machine de relire ses dossiers de modèles et de LoRA, puis met à jour les listes des nœuds. Cela prend quelques secondes. Sans lui, les dossiers sont relus toutes les 30 secondes.

## Plusieurs machines

Le PC principal lance l'application complète. Les autres machines le rejoignent comme workers. Elles n'ouvrent aucun port : elles se connectent au PC principal, qui doit accepter les connexions entrantes sur le port 8420 (pare-feu Windows).

```bash
uv run fresque worker --coordinator http://<pc-principal>:8420 --name portable
```

Chaque demande est découpée en étapes : encodage, débruitage, décodage et, si besoin, analyse.

- Le planificateur simule toute la file et prévoit chaque job pour qu'il finisse le plus tôt possible. Une machine lente reçoit des jobs entiers dès que la file est assez longue pour que cela aide.
- Si un worker disparaît, un autre reprend ses tâches.
- `--roles encode,denoise,decode,analyze` limite ce qu'un worker accepte ; seuls les modèles nécessaires sont chargés.

Une machine qui a rejoint l'application ainsi peut aussi être **pilotée depuis le PC principal** : y entraîner un LoRA, parcourir ses dossiers, lui copier des modèles (voir [Entraîner un LoRA](#entraîner-un-lora-flux-3-image-klein)). Son processus va chercher ces ordres auprès du PC principal comme ses tâches (mode pull) : rien n'écoute sur elle. Les fichiers passent par des **jetons de transfert** : un jeton aléatoire, créé par l'application pour un travail (images d'un projet, échantillons, LoRA terminé, copie de modèles), ouvre un dossier ou une liste de fichiers du PC principal, en lecture ou en écriture, jusqu'à la fin de ce travail. Les routes qui lancent ces travaux (choix d'un dossier, copie de modèles, création d'un projet depuis le dossier d'une autre machine) ne répondent qu'au PC principal lui-même (127.0.0.1).

Pour démarrer une machine Linux comme worker à son démarrage (systemd, sous l'utilisateur courant) :

```bash
scripts/linux/install-service.sh http://<pc-principal>:8420   # rejoint l'application du PC
scripts/linux/install-service.sh                              # application complète ici
```

Le mode est dans `~/.config/fresque/service.env` ; journal : `journalctl -u fresque -f`. Un entraînement en cours survit à un redémarrage du service (`KillMode=process`) ; si le service a été installé avant cette option, relancer le script.

**Il n'y a pas encore d'authentification :** à utiliser uniquement sur un réseau local ou un VPN. N'importe quelle machine du réseau peut rejoindre l'application comme worker.

## Ligne de commande

```powershell
fresque.bat                    # l'application, en poste partagé
fresque.bat hw                 # profil matériel et formats prévus
fresque.bat models             # modèles et LoRA trouvés
fresque.bat generate "un phare sous l'orage, fresque murale" --runs 3
fresque.bat image3d photo.png  # modèle 3D texturé (GLB)
fresque.bat submit --count 4 "un phare sous l'orage"
fresque.bat upsample "un chat sur un toit"  # prompt réécrit seulement (prompt upsampler FLUX 3)
fresque.bat train-lora D:\images\chat --nom mon_chat --declencheur moncat  # LoRA FLUX 3
fresque.bat mcp                # serveur MCP pour un agent IA (voir plus bas)
```

Options utiles :

- `generate` : `--width/--height`, `--steps`, `--seed`, `--memory auto|gpu|offload|sequential|cpu`.
- `generate`, `submit` : `--enrichir` (ou `--enhance`) réécrit d'abord le prompt avec le « prompt upsampler » de FLUX 3 ; `upsample` affiche seulement le prompt réécrit (`--image ref.png` pour une édition).
- `--quant` impose un format, par exemple `--quant transformer=fp8dyn,text_encoder=cpu`.
- `serve` : `--no-encode-lane` désactive l'encodage en parallèle.

## Agents IA (MCP)

`fresque mcp` est un serveur [MCP](https://modelcontextprotocol.io) : il permet à un agent IA (Claude Code, Claude Desktop, un éditeur compatible MCP…) d'utiliser Fresque. Par exemple, pendant la création d'un jeu vidéo, l'agent peut créer les assets dont il a besoin et les enregistrer dans les dossiers du jeu. Le serveur ne fait que relayer l'API HTTP : **lancer d'abord l'application Fresque** (`fresque.bat`).

L'ajouter à Claude Code (adapter le chemin ; avec la version portable, `Fresque.bat`) :

```powershell
claude mcp add fresque -- cmd /c D:\Fresque\fresque.bat mcp
```

Ou dans la configuration JSON d'un autre client :

```json
{ "mcpServers": { "fresque": { "command": "cmd", "args": ["/c", "D:\\Fresque\\fresque.bat", "mcp"] } } }
```

| Outil | Rôle |
|---|---|
| `generate_image` | image(s) depuis un prompt : taille, graine, variantes, jusqu'à 4 images de référence (retouche, personnages cohérents), LoRA, encodeur de texte (`text_encoder`, automatique par défaut), `enhance_prompt` (« prompt upsampler » de FLUX 3 ; le prompt réécrit revient dans `enhanced_prompt`), `transparent` (PNG avec transparence, pour les sprites et icônes), agrandissement |
| `process_image` | détourage et/ou agrandissement d'une image existante |
| `image_to_3d` | GLB texturé depuis une image, avec jusqu'à 3 autres vues |
| `text_to_3d` | l'image d'un objet depuis un prompt, puis son GLB |
| `list_workflows`, `describe_workflow`, `run_workflow` | lancer un workflow enregistré dans l'éditeur, en changeant certains réglages (`{"2.prompt": "une potion rouge", "graine": 7}` ; un réglage d'image prend un chemin de fichier) |
| `get_result`, `cancel` | suivre une demande longue (`wait: false`, ou au-delà de `timeout`), l'arrêter |
| `fresque_status` | machines, modèles (et encodeurs de texte au choix pour chacun), LoRA, réseaux d'agrandissement, file |

Chaque outil copie son résultat vers `destination` : un fichier (`assets/props/coffre.glb` ; `text_to_3d` écrit alors aussi `coffre.png`) ou un dossier. Donner un chemin absolu, ou lancer le serveur avec `--dir <dossier du jeu>` : les chemins relatifs partent de ce dossier. Sans `destination`, l'outil renvoie le fichier que Fresque a enregistré dans `outputs/`. Les images reviennent aussi en petit aperçu, pour que l'agent puisse les vérifier. Autres options : `--coordinator http://pc:8420` pour une application lancée sur une autre machine ; `--max-wait 100` pour un client qui coupe les appels longs (Claudio abandonne après 120 s) : passé ce délai, l'outil rend l'identifiant de la demande et l'agent récupère les fichiers avec `get_result`, car un modèle 3D prend plusieurs minutes.

## Configuration

Copier `config.example.yaml` en `config.local.yaml`, qui n'est pas suivi par git, puis l'adapter. Toute clé peut être remplacée par une variable d'environnement `FRESQUE_<SECTION>_<CLÉ>`, par exemple `FRESQUE_COORDINATOR_PORT=9000`.

## Dépannage

- **Journal de démarrage** : certains messages des bibliothèques sont connus pour être sans conséquence et sont masqués : Triton absent, car il n'existe pas sous Windows, les avis de compatibilité de torchao et diffusers, et une option du VAE ignorée. Tout autre message mérite d'être signalé.
- **Génération soudain très lente** (débruitage de 90 s au lieu de 18 s, par exemple) : la VRAM est probablement saturée. Voir l'avertissement du panneau des machines.
- **Anciens workflows** : quand un nœud a gagné des paramètres depuis l'enregistrement d'un workflow, il est agrandi au chargement, et les nœuds placés dessous descendent pour que rien ne se chevauche.

## Développement

```bash
uv sync --extra cu132 --extra inference --extra quant --extra server
uv run pytest
uv run ruff check
```

Pour construire la version portable (Windows, avec uv et, pour l'archive, 7-Zip) :

```powershell
uv run python scripts/build_portable.py --out C:\build --archive
```

Les nœuds sont déclarés en Python dans [`src/fresque/nodes.py`](src/fresque/nodes.py) avec le décorateur `@node`. L'éditeur les construit à partir du schéma servi sur `GET /v1/nodes`.

Un script peut aussi mettre des lancements en file : `POST /v1/runs` (format d'exécution, `label` facultatif) renvoie le lancement avec sa `position` dans la file ; `GET /v1/runs` liste le lancement en cours et ceux en attente, `POST /v1/runs/{id}/cancel` en arrête ou en retire un, `POST /v1/runs/clear` vide la file, et `POST /v1/jobs/cancel` arrête tout.

Les notes de conception et les mesures sont dans [SUIVI.md](SUIVI.md).

## Licence

Fresque est publié sous [licence MIT](LICENSE). Il inclut LiteGraph.js (MIT).

Les modèles qu'il télécharge ont leur propre licence :

- FLUX.2 Klein : voir la fiche de chaque modèle ;
- OpenCV YuNet et SFace : Apache 2.0 ;
- SAM 3D Body : SAM License de Meta. Fresque en inclut une réimplémentation (`src/fresque/body/sam3d.py`), avec le texte de la licence (`src/fresque/body/LICENSE-SAM.txt`) ;
- modèle de corps MHR : Apache 2.0, code repris dans `src/fresque/body/mhr.py` (`LICENSE-MHR.txt`) ;
- TRELLIS.2 : MIT (Microsoft). Son code de modèles est inclus dans `src/fresque/trellis2/` (`LICENSE-TRELLIS.txt`) ;
- « prompt upsampler » de FLUX 3 Image Klein (Black Forest Labs, à partir de Qwen3.5 9B) : Apache 2.0. Son fichier `system_prompts.json` est inclus tel quel (`src/fresque/pipelines/pup_system_prompts.json`) ; les GGUF comme la version « Uncensored » d'AtomicChat sont des modifications de tiers ;
- DINOv3 : DINOv3 License de Meta ;
- réseaux de super-résolution (non téléchargés, à déposer soi-même) : RealESRGAN_x4plus en BSD-3-Clause, 4x-UltraSharp en CC BY-NC-SA 4.0 (pas d'usage commercial), 4x_Nickelback en GPL-3.0. Fresque inclut sa propre réécriture de l'architecture RRDBNet (ESRGAN).
