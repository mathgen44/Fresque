# Fresque

Moteur de génération d'images local, distribué sur plusieurs machines et adaptatif au matériel.
Alternative légère à ComfyUI, avec FLUX.2 Klein comme premier modèle cible.

> Statut : en conception — voir [SUIVI.md](SUIVI.md).

## Installation (développement)

Seul prérequis : [uv](https://docs.astral.sh/uv/). uv télécharge lui-même le Python
fixé par `.python-version` et crée un environnement isolé dans `.venv/` — le Python
du système n'est jamais utilisé.

Choisir la variante PyTorch selon la machine :

```bash
uv sync --extra cu128      # GPU NVIDIA Ampere → Blackwell (RTX 30xx à 50xx), pilote ≥ 570
uv sync --extra cpu        # machine sans GPU NVIDIA
```

Puis :

```bash
uv run fresque-hw          # affiche le profil matériel détecté
uv run pytest
```

Les versions exactes sont verrouillées dans `uv.lock` : chaque worker obtient le même
environnement. `fresque-hw` signale un PyTorch incompatible avec le GPU.

## Configuration

Copier `config.example.yaml` en `config.local.yaml` (non versionné) et l'adapter.
Toute clé peut être surchargée par une variable d'environnement `FRESQUE_<SECTION>_<CLÉ>`.
