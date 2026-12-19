# Suivi de projet — Moteur de génération d'images distribué

> Nom du projet : **Fresque**
> Auteur : mathgen44
> Statut : 🟡 Conception

---

## 1. Objectif

Proposer une alternative légère à ComfyUI pour la génération d'images locale (FLUX.2 et modèles similaires). L'outil doit :

- **s'adapter automatiquement au matériel** : détecter la VRAM, l'architecture du GPU, la RAM et le CPU, puis choisir la quantification et le placement de chaque étape ;
- **répartir le travail sur plusieurs machines** d'un même réseau local ;
- **proposer un éditeur graphique de workflows** en nœuds ;
- **tout réunir dans une seule application** : une même commande lance le coordinateur, l'éditeur graphique et le worker local ; les autres machines la rejoignent comme workers. L'API HTTP sert l'interface de l'application (et reste utilisable par des scripts), sans outil d'automatisation externe.

### Hors périmètre (pour l'instant)
- Génération vidéo
- Fine-tuning complet d'un modèle (l'entraînement de LoRA FLUX 3 est pris en charge depuis décembre 2026 : `fresque train-lora` et page « Entraîner un LoRA »)
- Exposition sur Internet (usage prévu : réseau local ou VPN)

---

## 2. Profils matériels de référence

Le projet doit fonctionner sur des configurations variées. Ces profils servent de cibles de test :

| Profil | Exemple de GPU | VRAM | Architecture | Formats privilégiés | Stratégie attendue |
|---|---|---|---|---|---|
| Entrée de gamme | RTX 3060 Ti / 3070 | 8 Go | Ampere (sm_86) | GGUF Q4/Q5, NF4 | Chargement par blocs, encodeur de texte sur CPU |
| Milieu de gamme | RTX 4070 Ti Super / 5070 Ti | 16 Go | Ada / Blackwell | FP8, NVFP4 (Blackwell) | Débruitage entièrement sur GPU |
| Haut de gamme | RTX 3090 / 4090 / 5090 | 24 Go et + | Ampere → Blackwell | BF16, FP8 | Tout sur GPU, plusieurs modèles résidents |
| CPU seul | — | — | — | GGUF | Encodeur de texte, analyse d'images, VAE (repli) |

La configuration propre à chaque installation (adresses, machines, chemins) est décrite dans un fichier local non versionné (voir §9).

---

## 3. Architecture

```
                 ┌──────────────────────────────┐
 API / UI  ───▶  │ Coordinateur                 │
                 │  - file de tâches            │
                 │  - planificateur             │
                 │  - registre des workers      │
                 │  - éditeur graphique (web)   │
                 └──────┬─────────────────┬─────┘
                        │                 │
               ┌────────▼──────┐  ┌───────▼───────┐
               │ Worker A      │  │ Worker B      │
               │ (GPU, CPU)    │  │ (GPU, CPU)    │
               └────────┬──────┘  └───────┬───────┘
                        └───────┬─────────┘
                    Stockage partagé des modèles
```

Une seule machine peut tenir les deux rôles, coordinateur et worker.

### 3.1 Nœuds abstraits
Les workflows ne manipulent que des étapes logiques. Le planificateur décide où et comment chacune s'exécute.

- Base : `LoadModel`, `EncodePrompt`, `Denoise`, `DecodeVAE`, `SaveImage`
- Phase 4 : `LoadImage` (références), `Composition`, `TryOn`, `FaceAnalyze` (visages et ressemblance)
- Plus tard : `Upscale`

### 3.2 Planificateur
- Profil matériel de chaque worker : VRAM libre, compute capability, RAM, nombre de cœurs
- Choix de la quantification selon l'architecture du GPU
- Choix de la stratégie mémoire : tout sur le GPU, chargement par blocs avec flux CUDA, ou CPU
- Répartition des étapes entre les workers disponibles

### 3.3 Optimisations prévues
- Travail à la chaîne : le CPU encode le prompt suivant pendant que le GPU débruite — ✅ voie d'encodage
- Cache des embeddings de prompt — ✅
- Cache disque des poids quantifiés — ✅
- First Block Cache / TeaCache
- `torch.compile`, mémoire épinglée
- VAE tuilé ou sur CPU selon la VRAM disponible — ✅ tuiles choisies par le planificateur (1024 ou 512)

### 3.4 Disponibilité des workers
- Un worker peut être déclaré **à usage partagé** (poste de travail, machine de jeu) : il se met en pause quand le GPU est déjà occupé par une autre application
- Repli automatique sur les autres workers si l'un est occupé, éteint ou injoignable

### 3.5 Éditeur graphique
- Base envisagée : **LiteGraph.js** ou **React Flow / xyflow**
- Nœuds déclarés côté Python (décorateur, entrées et sorties typées) → schéma exporté automatiquement vers l'interface
- Workflow = graphe enregistré en JSON, versionnable, lançable via l'API
- Affichage, pour chaque nœud, du worker qui l'exécutera

---

## 4. Choix techniques

| Sujet | Choix | Statut |
|---|---|---|
| Langage backend | Python 3.12 géré par uv (venv intégré `.venv`, PyTorch via extras `cu128` / `cpu`) | ✅ Décidé |
| API | FastAPI | ✅ Décidé |
| Moteur d'inférence | diffusers + torchao (INT8, FP8) + bitsandbytes (NF4) ; GGUF à évaluer pour 8 Go | ✅ Décidé |
| Encodeur de texte sur CPU | transformers en FP32 (BF16 émulé ×5 plus lent sans AVX-512) ; option `--quant text_encoder=cpu` | ✅ Mesuré |
| File de tâches | File maison en mémoire (asyncio) ; tâches perdues si le coordinateur redémarre | ✅ Décidé |
| Transport entre workers | HTTP + safetensors via le coordinateur ; workers en mode « pull » (aucun port ouvert) | ✅ Décidé |
| Éditeur graphique | LiteGraph.js 0.7.18 (MIT), intégré dans `src/fresque/web/vendor/` | ✅ Décidé |
| Support Windows | Natif ou WSL2 | ❓ Ouvert |
| Déploiement | Application unique (`fresque serve` / `fresque.bat`) sur la machine principale ; `fresque worker` sur les autres. Pas de coordinateur séparé ni de n8n | ✅ Décidé |
| Configuration | Fichier YAML + variables d'environnement (`FRESQUE_<SECTION>_<CLÉ>`) | ✅ Décidé |
| Premier modèle supporté | FLUX.2 Klein (4B puis 9B) | ✅ Décidé |

---

## 5. Feuille de route

### Phase 0 — Préparation
- [x] Choisir un nom de projet → **Fresque**
- [x] Créer le dépôt git, `.gitignore` (dont `*.local.*`, `config.local.yaml`, `.env`, dossiers de modèles et de sorties)
- [x] Choisir une licence → **MIT** (dépôt public github.com/mathgen44/Fresque)
- [x] Définir le format du fichier de configuration (workers, chemins des modèles) → `config.example.yaml` + surcharges `FRESQUE_*`
- [ ] Vérifier la compatibilité PyTorch / CUDA sur les architectures cibles — Blackwell (sm_120) : build CUDA ≥ 12.8 requis ; détection en place dans `fresque-hw`, vérifié aussi sur la VM ALI (RTX 3070, sm_86, Linux) : 36 tests OK

### Phase 1 — Pipeline mono-machine
- [x] Script minimal FLUX.2 Klein 4B avec diffusers → `fresque generate`, lanceur `fresque.bat`
- [x] Variante quantifiée pour 8 Go de VRAM (INT8 + un composant à la fois + tuiles VAE 512 ; le chargement par blocs n'est pas nécessaire pour le 4B)
- [x] Mesures de référence : temps par image, pic de VRAM, pic de RAM (16 Go et 8 Go)
- [~] Module `hardware_profile` : détection automatique des ressources (v0 : GPU via NVML/nvidia-smi, CPU, RAM, compatibilité PyTorch, profil)
- [x] Planificateur v1 : choix de la quantification et de la stratégie mémoire selon le profil (coût qualité / vitesse / placement par combinaison de formats)
- [x] Séparation des étapes (encodeur de texte, débruitage, VAE) avec cache des embeddings (mémoire + disque) et gestionnaire de résidence VRAM

### Phase 2 — Distribué
- [x] Coordinateur : file de tâches, registre des workers (`fresque coordinator`)
- [x] Worker : enregistrement, battement de cœur, exécution d'étapes (`fresque worker`)
- [x] Transfert des embeddings et des latents entre workers (safetensors via le coordinateur, copie locale réutilisée)
- [x] Planificateur v2 : répartition des étapes entre machines (simulation de toute la file, jobs entiers anticipés, affinité des jobs commencés)
- [x] Workers à usage partagé et repli automatique (repli, reprise après redémarrage et pause pendant un jeu validés)
- [x] API de génération documentée (OpenAPI sur `/docs`)

### Phase 3 — Éditeur graphique
- [x] Choix entre LiteGraph.js et React Flow → **LiteGraph.js 0.7.18**, intégré au dépôt (aucune compilation, fonctionne hors ligne)
- [x] Déclaration des nœuds côté Python et export du schéma (`@node`, `GET /v1/nodes`)
- [x] Éditeur web : créer, enregistrer et lancer un workflow (servi par l'application sur `/`)
- [x] Suivi en direct : progression, aperçu, worker utilisé (état, worker et progression par nœud, aperçu de l'image prédite à chaque étape du débruitage, image finale dans le nœud)

### Phase 4 — Nœuds avancés
- [x] Multi-référence (plusieurs images d'entrée) — édition d'image et jusqu'à 4 références
- [x] Analyse de visages et score de similarité (CPU) — OpenCV YuNet + SFace, étape « analyze »
- [x] Compositions multi-sujets — nœud « Composition multi-sujets », exemple dans `workflows/`
- [x] Transfert de vêtement / essayage virtuel — nœud « Essayage virtuel », exemple dans `workflows/`
- [x] LoRA — nœud « LoRA » enchaînable, fichiers dans `models/loras/`, appliqués par crochets (tous formats quantifiés, sans rechargement)

### Phase 5 — Finitions
- [ ] Authentification
- [~] Métriques : charge de chaque machine (CPU, RAM, GPU, température, VRAM) en direct dans l'éditeur, avec un historique de 2 min ; reste l'export vers un outil de supervision et la file de tâches
- [x] Activer / désactiver une machine depuis l'éditeur (conservé au redémarrage)
- [x] Traitement par lot : nœud « Lot d'images »
- [x] Documentation d'installation et exemples de workflows — README utilisateur en anglais et en français, captures d'écran dans `docs/images/`
- [x] Version portable Windows (Python + PyTorch embarqués, lancement par `Fresque.bat`) — `scripts/build_portable.py`, 4,6 Go décompressée, publiée dans les Releases GitHub
- [ ] CI : lint, tests

---

## 6. Questions ouvertes

- Encodeurs de texte volumineux (ex. 24B pour FLUX.2 dev) : est-ce que l'exécution sur CPU est acceptable, ou faut-il du GGUF sur GPU ?
- Quelle latence réseau accepter entre les étapes réparties ?
- Faut-il proposer l'import des workflows ComfyUI (format JSON API) ?
- Modèles : FLUX.2 dev (encodeur Mistral), VAE au format d'origine, utilisation directe des poids FP8 sans requantification (Ada/Blackwell), téléchargement depuis l'éditeur.
- Graphe généralisé : chaque chemin vers « Enregistrer l'image » devient un job encode → denoise → decode (→ analyze) ; enchaîner des générations (sortie d'un job comme référence d'un autre, garder la meilleure ressemblance sur N images) demandera un DAG de tâches quelconque.
- Licences : le score de ressemblance SFace (Apache 2.0) est moins précis qu'ArcFace (InsightFace, modèles non commerciaux) ; suffisant pour trier, pas pour de l'identification.
- Persistance de la file (SQLite) pour survivre à un redémarrage de l'application ?
- Pare-feu Windows : autoriser le port 8420 en entrée sur le PC pour qu'ALI rejoigne l'application.
- Windows : quelle solution donne les meilleures performances, Python natif ou WSL2 ?
- Voie d'encodage : quand le modèle courant encode sur le GPU, elle attend son tour et le coordinateur la croit parallèle (ses durées mesurées incluent l'attente) ; à affiner si cela fausse la répartition.
- NVFP4 sur Blackwell : à réévaluer quand torchao le proposera sans dépendance supplémentaire sous Windows.
- Licences des modèles : signalées dans le README (Klein 4B Apache 2.0, Klein 9B non commercial) ; à revoir à chaque nouveau modèle.
- Plan mémoire figé au démarrage : s'il est calculé alors que la VRAM est occupée (ex. 1,9 Go libres), il reste lent même une fois la VRAM libérée. Le recalculer quand la VRAM libre change nettement ?
- Interface en français uniquement : traduire l'éditeur (titres des nœuds, widgets) pour le dépôt public ?
- Disque D: presque plein (6,8 Go libres le 2026-12-06) : déplacer `models/` ou `cache/` si de nouveaux modèles arrivent.
- Version portable : 4,6 Go, dont 4,2 Go pour PyTorch CUDA ; une variante CPU seule pèserait ~1 Go mais n'apporte rien sur un PC avec GPU NVIDIA.
- LoRA : encodeur de texte (couches ignorées pour l'instant) et LoKr non pris en charge.
- Windows : régler « CUDA – Sysmem Fallback Policy » sur *Prefer No Sysmem Fallback* dans le panneau NVIDIA pour obtenir une erreur de mémoire franche plutôt qu'un ralentissement silencieux ? (à documenter, voire à détecter)

---

## 7. Mesures de performance

| Date | Profil | Modèle | Quantif. | Résolution | Étapes | Temps/image | VRAM max | RAM max | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-05 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 4B | BF16 | 1024×1024 | 4 | 8,6 s (1re : 29,5 s) | 7,8 Go | 18,5 Go | Stratégie `offload` (encodeur 7,5 Go + transformer 7,2 Go > VRAM libre). Chargement 5 s. |
| 2026-12-05 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 4B | BF16 | 1024×1024 | 4 | **3,0 s** (débruitage 2,7 + VAE 0,3 ; 1re : 7,2 s) | 9,8 Go | 15,6 Go | Étapes séparées, embedding en cache, transformer résident. Images identiques au pixel près à la mesure précédente. |
| 2026-12-05 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 4B | Encodeur INT8 + transformer FP8 natif | 1024×1024 | 4 | **2,65 s** (débruitage 2,38 ; 1re : 3,7 s) | 10,3 Go | 8,4 Go | Plan automatique, tout résident sur GPU : un prompt nouveau ne coûte que l'encodage (0,8 s). Quantification au chargement : 4,9 s. |
| 2026-12-05 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 4B | Encodeur INT8 + transformer FP8 natif, poids depuis le cache | 1024×1024 | 4 | 2,70 s (1re : 3,75 s) | 10,3 Go (réservé 12,2 Go) | 5,0 Go | Chargement 11,4 s (17,0 s avec quantification). Images identiques au pixel près au chemin sans cache. |
| 2026-12-06 | Milieu (5070 Ti 16 Go) | **FLUX.2 Klein 9B** (fichiers ComfyUI FP8 / NVFP4) | Encodeur Qwen3-8B **CPU BF16** (9800X3D) + transformer FP8 natif, tuiles VAE 512 | 1024×1024 | 4 | **5,4 s** (débruitage 4,9 + VAE 0,5 ; prompt nouveau : +3,1 s) | 10,3 Go (réservé 11,3 Go) | 17 Go (31 Go au premier chargement) | Chargement 13 s depuis le cache (99 s la première fois). Encodeur INT8 sur GPU en offload : même temps sur un prompt nouveau (9,4 s), le plan CPU garde la VRAM libre. |
| 2026-12-06 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 9B, **voie d'encodage** | Encodeur Qwen3-8B CPU BF16 + transformer FP8 natif, tuiles VAE 512 | 1024×1024 | 4 | **6,31 s** sur 8 prompts nouveaux (régime établi ~5,9 s), contre 8,91 s sans voie (−29 %) | — | — | Le CPU encode le prompt suivant (2,8 s) pendant que le GPU débruite (5,2 s, non ralenti). Klein 4B dans les mêmes conditions (encodeur CPU) : 3,55 s/image. |
| 2026-12-06 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 9B, **essayage virtuel** (2 références) | Encodeur CPU BF16 + transformer FP8 natif | 832×1216 | 4 | **12,6–13,8 s** (débruitage), contre 32 à 140 s avant | ~13,8 Go sur 14,5 libres | — | Références réduites selon la VRAM libre (832×1216 → 672×976). Sans cela, ~12 500 jetons : 13,3 Go alloués, 15,6–16,3 Go réservés, débordement en RAM partagée. Mesure sur Klein 9B : 0,25 Mpx/réf 8,1 s ; 0,5 Mpx 10,4 s ; 1 Mpx 63,6 s. Ressemblance du visage conservée : 0,96. Analyse des visages : 0,06–0,27 s sur la voie CPU. |
| 2026-12-06 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 9B et 4B, **PyTorch 2.15 + CUDA 13.2** (contre 2.11 + CUDA 12.8) | 9B : encodeur CPU BF16 + transformer FP8 natif ; 4B : encodeur INT8 + transformer FP8 | 1024×1024 | 4 | **9B : 3,42 s** (contre 4,73 s, −28 %) ; **4B : 1,91 s** (contre 2,70 s, −29 %) | 9B : 11,3 Go (réservé 13,1 Go) | 16,4 Go | Débruitage 9B 4,41 → 3,2–3,5 s. Encodage CPU inchangé (3,1 s). Même qualité, mais une même graine ne redonne plus la même image qu'en 2.11. Cache quantifié à refaire (clé par version de PyTorch). |
| 2026-12-06 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 9B + **LoRA** (ai-toolkit, rang 32, 144 couches) | Encodeur CPU BF16 + transformer FP8 natif | 1024×1024 | 4 | **+0,5 s** par image | — | — | Crochets sur les couches linéaires, poids quantifiés inchangés ; image sans LoRA identique au pixel près avant et après. LoRA 9B sur Klein 4B : refusé (dimensions), sans nouvel essai. |
| 2026-12-06 | Milieu (5070 Ti 16 Go) | FLUX.2 Klein 4B + **références** | Encodeur INT8 + transformer FP8 natif | 1024×1024 | 4 | 7,0 s (1 référence) ; 14,1 s (2 références) | — | — | Chaque référence ≈ 4 000 jetons de plus dans le transformer. |
| 2026-12-05 | Entrée (3070 8 Go, Linux) | FLUX.2 Klein 4B | Encodeur INT8 + transformer INT8, tuiles VAE 512 | 1024×1024 | 4 | **4,96 s** (débruitage 4,22 + VAE 0,73 ; 1re : 7,8 s) | 4,5 Go (réservé 5,4 Go) | 9,0 Go | Stratégie `offload` prévue par le planificateur et confirmée. Chargement 8,2 s depuis le cache (17,1 s avec quantification). Prompt nouveau : ~+3 s (va-et-vient encodeur / transformer). |
| 2026-12-05 | Entrée (3070 8 Go, Linux) | FLUX.2 Klein 4B | Encodeur **CPU FP32** (5800X) + transformer INT8, tuiles VAE 512 | 1024×1024 | 4 | 4,98 s (prompt nouveau : 11,6 s) | 4,5 Go (réservé 5,4 Go) | 16,8 Go | Encodage CPU 6,3 s par prompt nouveau, contre +3,4 s en offload (8,4 s). Identique à chaud. Chargement 4,8 s. |
| 2026-12-06 | Entrée (3070 8 Go, Linux) | **FLUX.2 Klein 9B** (fichiers ComfyUI FP8 / NVFP4) | Encodeur Qwen3-8B CPU FP32 + transformer NF4, tuiles VAE 512 | 1024×1024 | 4 | **9,2 s** (prompt nouveau : +10 s d'encodage) | 5,4 Go (réservé 6,3 Go) | 31,7 Go | Premier chargement 89 s (conversion + quantification), puis cache. Changement de modèle dans l'application : 4B → 9B 51 s, 9B → 4B 9 s. |

---

### Formats de quantification (FLUX.2 Klein 4B, RTX 5070 Ti, 1024², 4 étapes)

| Composant | Format | VRAM | Débruitage | PSNR / BF16 | Remarque |
|---|---|---|---|---|---|
| Transformer | BF16 | 7,4 Go | 2,70 s | — | référence |
| Transformer | INT8 poids (torchao) | 3,7 Go | 2,87 s | 24,5 dB | |
| Transformer | FP8 poids (torchao) | 3,7 Go | 3,12 s | 26,4 dB | dominé par INT8, écarté |
| Transformer | **FP8 natif** (torchao, par tenseur) | 3,7 Go | **2,38 s** | 23,0 dB | seul format plus rapide ; Ada/Blackwell |
| Transformer | NF4 (bitsandbytes) | 1,9 Go | 2,75 s | 18,3 dB | composition un peu modifiée |
| Encodeur | INT8 poids | 4,2 Go | — | 21,3 dB | |
| Encodeur | NF4 | ~2,5 Go | — | 17,5 dB | |

Visuellement, tous les formats donnent une image propre ; le PSNR mesure l'écart à la référence, pas la qualité. Non utilisables ici : FP8 par ligne (non supporté sur sm_120), NVFP4 complet (requiert la bibliothèque mslk), NVFP4 poids seuls (lent, pic à 17,7 Go).

### Distribué (FLUX.2 Klein 4B, 1024², 4 étapes, 8 prompts tous nouveaux, coordinateur sur ALI)

| Configuration | Temps par image | Remarques |
|---|---|---|
| PC seul (5070 Ti) | 3,28 s | encodage 0,11 s + débruitage 2,58 s + VAE 0,42 s ; surcoût du coordinateur ~0,1 s/image |
| **PC + ALI (3070, offload)** | **2,50 s (+31 %)** | ALI encode pendant que le PC débruite, et prend des jobs complets ; son débruitage monte à 6,5 s (va-et-vient encodeur / transformer) |
| PC + ALI (encodeur CPU) | 3,23 s | ALI quasi inutilisé : encodage CPU 6 s, et aucun débruitage ne lui revient faute d'anticipation |
| **Avec anticipation** (16 prompts nouveaux, après 4 jobs de mise en route) | | |
| PC + ALI (offload) | **2,42 s (−26 %)** | ALI traite 4 jobs entiers sur 16 (~9 s chacun) |
| PC + ALI (encodeur CPU) | **2,62 s (−20 %)** | ALI traite 3 jobs entiers sur 16 (11,5 s chacun) |

Simulation (32 jobs, durées mesurées) : PC seul 3,10 s/image ; PC + ALI 2,42–2,43 s/image, pour un optimum théorique de 2,35–2,41 s/image.

## 8. Journal

| Date | Entrée |
|---|---|
| 2026-12-04 | Conception initiale : planificateur adaptatif, architecture coordinateur + workers, éditeur graphique en nœuds. Premier modèle visé : FLUX.2 Klein. |
| 2026-12-05 | Phase 0 : nom « Fresque », dépôt git, squelette Python (uv), format de configuration, premier module `hardware_profile`. Constat : le PyTorch 2.1.2+cu118 du Python système ne gère pas la RTX 5070 Ti (sm_120). |
| 2026-12-05 | Environnement intégré : Python géré par uv uniquement, PyTorch déclaré par variante (`uv sync --extra cu128` ou `--extra cpu`) et verrouillé dans `uv.lock`. Distribution portable reportée en Phase 5. |
| 2026-12-05 | Phase 1 : première image FLUX.2 Klein 4B (BF16, stratégie `offload`) en 8,6 s à chaud sur la 5070 Ti. Commande `fresque` (hw, generate), lanceur `fresque.bat`, planificateur de stratégie mémoire v0. |
| 2026-12-05 | Étapes séparées (encode / denoise / decode), cache des embeddings sur disque, gestionnaire de résidence VRAM (éviction LRU) remplaçant l'offload de diffusers : 8,6 s → 3,0 s par image. Piège Windows identifié : sans `torch.cuda.empty_cache()` après éviction, l'allocateur réserve plus que la VRAM physique et le pilote déborde en RAM partagée (×3 à ×8 plus lent). |
| 2026-12-05 | Planificateur v1 : choix automatique du format par composant (BF16, INT8, FP8 natif, NF4) et du placement. Banc d'essai des formats (§7). Marge VRAM dépendant de la résolution + surcoût CUDA (contexte, réserve de l'allocateur) : une marge trop juste redéclenchait le débordement en RAM partagée. 5070 Ti : 3,0 s → 2,65 s par image, RAM 16 → 8,6 Go. |
| 2026-12-05 | Cache disque des poids quantifiés (`cache/quantized/`, ~7,9 Go pour la config 16 Go) : composant reconstruit vide puis rempli, sans lire les poids BF16 ; chargement `weights_only=True` (aucun code exécuté depuis le cache). Chargement 17 → 11,4 s, RAM 8,6 → 5,0 Go. |
| 2026-12-05 | Mémoire réservée : le VAE réserve ~4,4 Go à 1024² (17,8 Go à 1536² sans tuiles), ce qui suffisait à déborder en RAM partagée selon la fragmentation. Corrections : cache CUDA vidé avant et après le VAE, décodage par tuiles toujours actif, marge du planificateur recalibrée sur la mémoire *réservée* (contexte CUDA 512 Mio + max(débruitage 2 Go/MP, VAE selon tuiles)). Le planificateur choisit aussi la taille des tuiles (512 réduit le pic VAE à ~1,2 Go). `expandable_segments` sans effet sous Windows. |
| 2026-12-05 | Validation sur la VM ALI (RTX 3070 8 Go, Ubuntu) : installation par `uv sync`, plan automatique INT8 / INT8 / offload / tuiles 512 conforme aux tests, 4,96 s par image, cache quantifié fonctionnel (passes identiques à l'octet). 2,2 Go de VRAM restent inutilisés au pic : la marge est prudente sur 8 Go. |
| 2026-12-05 | Encodeur de texte tronqué à 28 couches (seules les couches 9, 18, 27 sont utilisées) : embeddings identiques au bit près, −20 % de calcul, encodeur BF16 7,7 → 6,1 Go, INT8 4,2 → 3,4 Go. Cache quantifié en schéma v2. |
| 2026-12-05 | Encodeur sur CPU (FP32) ajouté au planificateur, imposable par `--quant text_encoder=cpu`. Sur ALI (5800X) : 6,3 s par prompt nouveau, plus lent que l'offload (+3,4 s) ; le planificateur garde l'offload. Intérêt réel : libérer la VRAM et, plus tard, encoder en parallèle du débruitage. Le BF16 sur CPU est à proscrire sans AVX-512 (29 s). |
| 2026-12-05 | Phase 2 : coordinateur FastAPI (file en mémoire, registre, API /v1 + OpenAPI), workers en mode « pull » (attente longue), étapes encode / denoise / decode réparties par ordonnancement par liste (fin prévue la plus tôt, tâche gardée pour un worker rapide bientôt libre), repli sur worker silencieux, tâche ratée confiée à un autre worker, réenregistrement automatique après redémarrage du coordinateur, pause des postes partagés (utilisation GPU) avec libération de la VRAM, estimations de durée conservées par worker. Chargement partiel des composants selon les rôles. Mesure PC + ALI : 3,28 → 2,50 s/image. |
| 2026-12-05 | Anticipation : le coordinateur simule toute la file (étapes futures comprises) ; un job à démarrer est confié en entier au worker qui le finira le plus tôt (ou réparti étape par étape si aucun worker n'a tous les rôles), un job commencé reste sur sa machine (affinité). La répartition étape par étape seule laissait le PC inactif en attendant un décodage qui lui était réservé. Simulateur à événements discrets dans les tests. Mesures réelles : 2,42 s/image (offload) et 2,62 s/image (encodeur CPU), contre 3,28 s pour le PC seul. |
| 2026-12-05 | Décision : pas de n8n ni de coordinateur séparé — tout reste dans la même application. `fresque serve` (lancé par un double-clic sur `fresque.bat`) réunit coordinateur, API et worker local dans un seul processus ; les autres machines la rejoignent avec `fresque worker`. L'éditeur graphique (Phase 3) sera servi par cette même application. |
| 2026-12-06 | Phase 3 : éditeur graphique LiteGraph servi par l'application. Nœuds déclarés en Python (`@node` : entrées/sorties typées, widgets) et schéma exporté ; Modèle → Encodage → Débruitage → Décodage VAE → Enregistrer l'image. Deux formats comme ComfyUI : graphe de l'éditeur enregistré dans `workflows/` (versionnable) et format d'exécution validé côté Python (types, liaisons, boucles, paramètres) puis compilé en jobs. Suivi en direct par nœud (état, worker, progression du débruitage étape par étape), image affichée dans le nœud, erreur signalée sur le nœud fautif. Testé dans le navigateur avec le worker GPU. |
| 2026-12-06 | Éditeur : prompt saisi directement dans le nœud (zone de texte qui suit le canevas), case « graine aléatoire » (nouvelle graine à chaque lancement, valeur affichée donc reproductible), barre d'outils compacte sur écran étroit. Postes partagés : la pause observée pendant l'essai était justifiée (un jeu tournait) — détection validée en conditions réelles. Elle repose désormais sur l'utilisation **par processus** (NVML, disponible sous Windows) hors worker, plus précise et capable de détecter un jeu pendant une série de générations ; la VRAM est libérée après la tâche en cours. |
| 2026-12-06 | Correctif : les images produites par l'application (éditeur, API) n'étaient gardées qu'en mémoire et perdues à l'arrêt. Elles sont désormais enregistrées dans `outputs/<date>/<préfixe>_<heure>_g<graine>_<id>.png` (préfixe du nœud « Enregistrer l'image »), le chemin est affiché, et l'éditeur montre les images récentes (`GET /v1/outputs`). |
| 2026-12-06 | Ajout de modèles façon ComfyUI : catalogue des dossiers `diffusion_models/`, `text_encoders/`, `vae/` (et `models.extra_paths`, ex. le dossier ComfyUI d'ALI, sans copie). Reconnaissance par l'en-tête (FLUX.2 Klein 4B/9B, Qwen3, format d'origine BFL ou diffusers), association automatique modèle ↔ encodeur (entrée texte = 3 × taille de l'encodeur), VAE FLUX.2 par défaut. Décompression du FP8 et du **NVFP4 de ComfyUI** (quartet haut en premier, facteurs dans l'ordre de cuBLAS : vérifié identique à `comfy_kitchen`). `fresque models` liste les modèles et les fichiers ignorés avec leur raison. Workers multi-modèles : modèles annoncés (relus toutes les 30 s), chargés à la demande, coût de changement pris en compte par la répartition. Chargement composant par composant : pic de RAM de Klein 9B 52 → 32 Go. |
| 2026-12-06 | Priorité à l'usage local sur le PC (multi-machine en attente). Klein 9B installé sur le PC (fichiers ComfyUI copiés depuis ALI, restés sur D:). Encodeur sur CPU : format choisi par une mesure au démarrage — BF16 natif sur Zen 5 (2,46 TFLOPS contre 0,68 en FP32), FP32 ailleurs ; Qwen3-8B encode un prompt en 3,1 s sur le 9800X3D. |
| 2026-12-06 | Phase 4 : édition d'image et multi-référence. Nœud « Charger une image » (entrée de type référence), jusqu'à 4 références facultatives sur le Débruitage, case « taille de la référence » (cadrage de la première image, 1 Mpx, multiple de 16). Images envoyées vérifiées et rangées dans `inputs/` sans doublon ; envoi par bouton, glisser-déposer, collage, ou depuis la galerie (retoucher un résultat). Pendant un débruitage avec références, l'encodeur libère la VRAM. Klein 4B sur 5070 Ti : 7 s avec une référence, 14 s avec deux (contre 2,7 s sans). |
| 2026-12-06 | Confort de l'éditeur : galerie complète (paramètres lus dans les PNG, recherche dans les prompts, pages ; Réutiliser les paramètres — vérifié : l'image refaite est identique au pixel près, changement de modèle compris —, Retoucher, Ouvrir, Copier le prompt), annuler / rétablir (Ctrl+Z, Ctrl+Y, historique par onglet), onglets de workflows conservés dans le navigateur (reprise de l'ancien brouillon). |
| 2026-12-06 | Voie d'encodage : quand le worker tient l'encodage et d'autres rôles, une seconde voie (`<nom>.encodage`, enregistrée à part) partage son moteur et encode le prompt suivant sur le CPU pendant que le GPU débruite. Moteur partagé : étapes simultanées, changement de modèle exclusif, une seule étape à la fois sur le GPU (encodeur sur GPU : la voie attend son tour). Résultats intermédiaires partagés en mémoire et transfert gratuit entre workers d'une même machine (`host`). La voie suit la pause du poste partagé. Désactivable par `--no-encode-lane`. Klein 9B sur la 5070 Ti, 8 prompts nouveaux : 8,91 → 6,31 s/image. |
| 2026-12-06 | Suivi en direct : à chaque étape du débruitage, le worker envoie un aperçu JPEG (256 px) de l'image *prédite* x₀ = x_t − σ·v (les latents x_t restent du bruit jusqu'à la dernière des 4 étapes), obtenu par une projection linéaire 128 canaux → RGB ajustée sur 10 images (moindres carrés), sans VAE ; l'éditeur l'affiche dans « Enregistrer l'image » jusqu'à l'image finale. |
| 2026-12-06 | Phase 4 terminée. Analyse des visages sur CPU (OpenCV : YuNet + SFace, Apache 2.0, modèles téléchargés au premier usage et vérifiés par SHA-256) : nouvelle étape facultative « analyze » après le décodage, sans modèle de génération, prise par la voie d'encodage ; nœud « Analyse des visages » (nombre de visages, ressemblance avec une référence, seuil 0,363). Nœuds « Composition multi-sujets » et « Essayage virtuel » : le conditionnement porte ses images, numérotées dans le prompt (« image 1 »…), avant les références du débruitage (4 en tout). Exemples `Essayage virtuel` et `Composition multi-sujets` dans `workflows/`. Références dimensionnées selon la VRAM libre au moment du débruitage (coût mesuré : ~93 o par jeton et par unité de largeur du transformer, réserve ×1,5) : essayage sur Klein 9B 32–140 s → 13 s. |
| 2026-12-06 | LoRA : catalogue `models/loras/` (lecture des en-têtes, modèle de base déduit de la largeur), formats ComfyUI / ai-toolkit, kohya et PEFT lus par diffusers, application par crochets `force × alpha/rang × B(A(x))` sur les couches linéaires (fonctionne avec INT8, FP8, NF4, sans rechargement ; retrait exact). Nœud « LoRA » enchaînable entre Modèle et encodage, force −4…4 ; seuls les workers qui ont le fichier débruitent ; un LoRA incompatible échoue sans nouvel essai. Galerie : ligne « LoRA » et réutilisation. Publication : licence MIT, README utilisateur EN + FR avec captures d'écran. |
| 2026-12-06 | Version 0.1.0. Nœud « Lot d'images » : une génération par image du lot (même prompt, même graine, cadrage et visage de référence propres à chaque image), avancement affiché sur le nœud, 1000 images au plus par lancement. Panneau « Machines » : jauges CPU / RAM / GPU / VRAM et historique, envoyés par chaque machine toutes les 1,5 s (NVML, psutil) ; interrupteur par machine (voies comprises), conservé dans `cache/settings.json`. Éditeur toujours rechargé après une mise à jour (adresses des scripts datées, `Cache-Control: no-cache`). Connexions maintenues 30 s par le serveur : fin des erreurs WinError 10053 des battements de cœur. Version portable Windows construite par `scripts/build_portable.py` (Python autonome de uv, dépendances de `uv.lock`, PyTorch CUDA 12.8, 4,6 Go). `serve --open` ouvre l'éditeur dans le navigateur. Retouche par lot sur Klein 9B (1 référence, 1024²) : ~11,5 s par image. |
| 2026-12-06 | Version 0.1.0 publiée (release GitHub avec la version portable, 1,8 Go). Version 0.2.0 : passage à PyTorch 2.15 + CUDA 13.2 (`--extra cu132`, pilote ≥ 580, Turing → Blackwell) ; Python reste en 3.12 (PyTorch 2.15 CUDA n'existe pas pour Python 3.11 sous Windows). Klein 9B 4,73 → 3,42 s/image, Klein 4B 2,70 → 1,91 s. NF4 (bitsandbytes) et INT8 (torchao 0.18) vérifiés. `fresque hw` signale un pilote trop ancien pour CUDA 13. |
| 2026-12-06 | Version 0.3.0 : bouton ■ Arrêter (annulation des jobs, débruitage interrompu à l'étape suivante), détail de la mémoire par machine (composants, LoRA, caches), bouton ⟳ Modèles et LoRA, analyse des visages plus lisible, nœuds qui ne débordent plus, journal de démarrage sans messages parasites. Corrections : liste des LoRA vide à l'ouverture, LoRA en chargement par blocs, infobulle après changement de modèle. Dépendances inchangées (mise à jour depuis 0.2.0 : code seulement). |
| 2026-12-06 | Mise à jour depuis GitHub (`fresque/update.py`, bibliothèque standard seulement) : vérification de la dernière release (toutes les 6 h, désactivable), bouton dans l'éditeur. L'application s'arrête avec le code 3, le lanceur installe (`python -m fresque.update --apply`) puis relance : Windows verrouille les DLL de PyTorch chargées. Clone git : `git pull --ff-only` sur main (refusé si fichiers modifiés). Portable : archive du code de la version, `uv pip sync` sur son `uv.lock` avec le `uv.exe` fourni (seuls les paquets changés sont téléchargés), réinstallation de Fresque, documentation et nouveaux exemples. Boucle des lanceurs dans un bloc `for /l` lu en une fois (le `.bat` peut changer pendant la mise à jour). Extras et dépôt PyTorch de la version portable dans `[tool.fresque.portable]`. |

---

## 9. Configuration locale (non versionnée)

Les informations propres à une installation (noms et adresses des machines, chemins, identifiants) vont dans des fichiers exclus du dépôt :

- `config.local.yaml` — workers, chemins des modèles, ports
- `.env` — secrets
- `NOTES.local.md` — notes personnelles d'infrastructure
