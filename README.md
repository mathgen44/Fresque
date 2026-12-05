# Fresque

Moteur de génération d'images local, distribué sur plusieurs machines et adaptatif au matériel.
Alternative légère à ComfyUI, avec FLUX.2 Klein comme premier modèle cible.

> Statut : en conception — voir [SUIVI.md](SUIVI.md).

## Démarrage rapide (Windows)

```bat
fresque.bat hw
fresque.bat generate "une fresque murale représentant un phare sous l'orage" --runs 3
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

## Installation (développement)

Seul prérequis : [uv](https://docs.astral.sh/uv/). uv télécharge lui-même le Python
fixé par `.python-version` et crée un environnement isolé dans `.venv/` — le Python
du système n'est jamais utilisé.

Choisir la variante PyTorch selon la machine :

```bash
uv sync --extra cu128 --extra inference --extra quant   # GPU NVIDIA Ampere → Blackwell, pilote ≥ 570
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
