# Fresque

Moteur de génération d'images local, distribué sur plusieurs machines et adaptatif au matériel.
Alternative légère à ComfyUI, avec FLUX.2 Klein comme premier modèle cible.

> Statut : en conception — voir [SUIVI.md](SUIVI.md).

## Démarrage rapide (Windows)

**Double-cliquer sur `fresque.bat`** lance l'application, puis ouvrir
**http://localhost:8420** : l'éditeur graphique, l'API (documentation sur `/docs`)
et le calcul sur cette machine, en poste partagé (pause automatique pendant les
jeux). Tout est dans la même application ; d'autres machines peuvent la rejoindre
(voir *Génération distribuée*).

## Ajouter un modèle

Comme dans ComfyUI : **déposer le fichier dans le bon dossier**, il apparaît dans le
nœud « Modèle » (les workers relisent les dossiers toutes les 30 s).

```
models/
  diffusion_models/   modèle de débruitage, ex. flux-2-klein-9b-fp8.safetensors
  text_encoders/      encodeur de texte, ex. qwen_3_8b_fp8mixed.safetensors
  vae/                VAE (facultatif : celui de FLUX.2 est utilisé par défaut)
```

Fresque reconnaît chaque fichier à son contenu (architecture, dimensions, format
d'origine BFL ou diffusers, FP8 et NVFP4 de ComfyUI) et associe automatiquement au
modèle un encodeur compatible. Pour réutiliser les modèles d'une installation ComfyUI
existante sans les copier, l'indiquer dans `config.local.yaml` :

```yaml
models:
  extra_paths:
    - /data/comfyui/ComfyUI/models
```

`fresque models` liste les modèles disponibles et, pour chaque fichier ignoré, la
raison. Les fichiers quantifiés de ComfyUI sont décompressés au premier chargement
puis requantifiés selon la carte graphique ; le résultat est mis en cache.

Pris en charge : FLUX.2 Klein (4B, 9B) avec un encodeur Qwen3. À venir : FLUX.2 dev
(encodeur Mistral) et les VAE au format d'origine.

## Éditeur graphique

Les workflows s'assemblent en nœuds : **Modèle → Encodage du prompt → Débruitage →
Décodage VAE → Enregistrer l'image**. Clic droit sur le fond pour ajouter un nœud ;
on relie une sortie à une entrée de même couleur. Le prompt se tape directement dans
le nœud ; avec « graine aléatoire » cochée, chaque lancement tire une nouvelle graine
(affichée dans le nœud, pour pouvoir refaire une image). **▶ Lancer** (Ctrl+Entrée)
envoie le workflow : chaque nœud affiche son état, le worker qui l'exécute et la progression,
et l'image apparaît dans « Enregistrer l'image » (double-clic pour l'ouvrir en grand).
Une erreur (prompt vide, entrée non reliée…) est signalée sur le nœud concerné.

### Modifier une image, combiner des références

Le nœud **Charger une image** fournit une image de référence au Débruitage (entrées
« référence 1 » à « référence 4 ») :

- **modifier une image** : une référence + une consigne (« la même scène en hiver ») ;
- **combiner** jusqu'à 4 images (« le renard de la première image devant le phare de
  la seconde »).

Pour ajouter une image : bouton « Envoyer une image… », **glisser un fichier** sur le
canevas (ou sur un nœud image pour la remplacer), **coller** (Ctrl+V), ou glisser une
vignette des images récentes pour retoucher un résultat. Les images envoyées sont
rangées dans `inputs/`. Avec « taille de la référence » coché, l'image produite garde
le cadrage de la première référence (1 Mpx au plus).

Chaque image est enregistrée dans `outputs/<date>/<préfixe>_<heure>_g<graine>_<id>.png`
(préfixe réglé dans « Enregistrer l'image », paramètres dans les métadonnées PNG) ;
le panneau de droite montre les **images récentes** et le chemin de chaque image produite.

### Galerie, onglets, annulation

- **Galerie** : toutes les images produites, avec recherche dans les prompts. Pour
  chaque image : ses paramètres (prompt, modèle, graine, taille, références) et les
  actions **Réutiliser les paramètres** (le graphe est rempli, graine fixe : relancer
  refait la même image), **Retoucher** (l'image devient une référence), Ouvrir,
  Copier le prompt. Un clic sur une image récente ouvre la galerie sur elle.
- **Onglets** : plusieurs workflows ouverts à la fois ; ils sont conservés dans le
  navigateur d'une session à l'autre.
- **Annuler / rétablir** : Ctrl+Z, Ctrl+Y (ou ↶ ↷), propres à chaque onglet.

Les workflows sont enregistrés en JSON dans `workflows/` (versionnables) ; un
exemple, *Exemple simple*, est fourni. Le format d'exécution (`POST /v1/runs`) peut
aussi être envoyé par un script.

Les nœuds sont déclarés en Python dans [`src/fresque/nodes.py`](src/fresque/nodes.py)
avec le décorateur `@node` (entrées et sorties typées, widgets) ; l'éditeur les
construit à partir du schéma exporté (`GET /v1/nodes`).

Autres commandes :

```bat
fresque.bat hw
fresque.bat generate "une fresque murale représentant un phare sous l'orage" --runs 3
fresque.bat submit --count 4 "un phare sous l'orage"
```

Le lanceur installe uv si besoin (après confirmation), choisit la variante PyTorch
(`cu128` si un GPU NVIDIA est présent, sinon `cpu` ; forçable via `FRESQUE_TORCH`)
et prépare l'environnement au premier lancement. Le modèle est téléchargé dans
`models/` à la première génération (~16 Go pour FLUX.2 Klein 4B). Les images vont
dans `outputs/`, avec leurs paramètres enregistrés dans les métadonnées PNG.

Options utiles de `generate` : `--width/--height`, `--steps`, `--seed`, `--runs`,
`--memory auto|gpu|offload|sequential|cpu`, `--quant`.

### Quantification automatique

Au lancement, Fresque choisit le format de chaque composant selon le GPU et la VRAM
libre, puis l'affiche (`Plan : …`). Formats disponibles :

| Format | Gain VRAM | Vitesse | GPU requis |
|---|---|---|---|
| `bf16` | — | référence | tous |
| `int8wo` | ×2 | légèrement plus lent | Turing et + |
| `fp8dyn` | ×2 | **plus rapide** (calcul FP8 natif) | Ada / Blackwell |
| `nf4` | ×4 | équivalent | Turing et + |

Pour imposer un choix : `--quant int8wo` (tous les composants) ou
`--quant transformer=fp8dyn,text_encoder=bf16`.

`--quant text_encoder=cpu` exécute l'encodeur de texte sur le processeur (FP32,
~16 Go de RAM) : la VRAM est réservée au débruitage, mais chaque prompt nouveau coûte
quelques secondes d'encodage (~6 s sur un Ryzen 5800X). Les prompts déjà vus sont
servis par le cache d'embeddings.

Les poids quantifiés sont enregistrés dans `cache/quantized/` au premier lancement
(~8 Go pour la configuration 16 Go) : les lancements suivants les relisent directement,
sans charger ni quantifier les poids BF16. Ce dossier peut être supprimé sans risque ;
il est régénéré au besoin. `--no-cache` désactive les caches disque.

## Génération distribuée

L'application (`fresque serve`, lancée par `fresque.bat`) contient le coordinateur :
il reçoit les demandes et les découpe en trois étapes — encodage du prompt,
débruitage, décodage — que les **workers** viennent chercher selon leurs rôles : le
worker local de l'application, et ceux des autres machines qui la rejoignent. Ces
derniers n'ouvrent aucun port : ils se connectent à l'application.

```bash
# Machine principale : l'application complète
fresque.bat                                   # = fresque serve --shared

# Autres machines : rejoindre l'application
uv run fresque worker --coordinator http://<machine-principale>:8420 --name ali
```

La machine principale doit accepter les connexions entrantes sur le port 8420
(pare-feu Windows) pour que d'autres machines la rejoignent. `fresque serve
--no-worker` coordonne sans calculer localement.

- `--roles encode,denoise,decode` restreint les étapes acceptées (seuls les modèles
  nécessaires sont chargés).
- `--shared` : poste partagé (jeu, travail). Le worker se met en pause et libère sa
  VRAM quand une autre application (un jeu…) utilise fortement le GPU — mesure par
  processus, qui ignore le worker lui-même —, puis reprend une fois le GPU libre.
- Répartition : le coordinateur simule toute la file d'attente et confie chaque job
  au worker qui le terminera le plus tôt — un worker lent reçoit donc des jobs
  entiers dès que la file est assez longue pour que ce soit plus rapide. Un job
  commencé reste sur sa machine. Les durées de chaque étape sont mesurées par les
  workers et conservées d'un démarrage à l'autre (`cache/workers/`).
- Si un worker disparaît ou échoue, ses tâches sont reprises par un autre.
- API HTTP documentée sur `http://<coordinateur>:8420/docs` (création de job,
  attente du résultat, image PNG, état des workers).
- Pas d'authentification pour l'instant : réseau local ou VPN uniquement.

## Installation (développement)

Seul prérequis : [uv](https://docs.astral.sh/uv/). uv télécharge lui-même le Python
fixé par `.python-version` et crée un environnement isolé dans `.venv/` — le Python
du système n'est jamais utilisé.

Choisir la variante PyTorch selon la machine :

```bash
uv sync --extra cu128 --extra inference --extra quant --extra server   # GPU NVIDIA Ampere → Blackwell, pilote ≥ 570
uv sync --extra cpu --extra inference                   # machine sans GPU NVIDIA
```

Puis :

```bash
uv run fresque hw          # affiche le profil matériel détecté
uv run pytest
```

Les versions exactes sont verrouillées dans `uv.lock` : chaque worker obtient le même
environnement. `fresque hw` signale un PyTorch incompatible avec le GPU.

## Configuration

Copier `config.example.yaml` en `config.local.yaml` (non versionné) et l'adapter.
Toute clé peut être surchargée par une variable d'environnement `FRESQUE_<SECTION>_<CLÉ>`.
