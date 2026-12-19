#!/usr/bin/env bash
# Démarre Fresque au boot de cette machine (Linux, systemd), sous l'utilisateur courant.
#
#   scripts/linux/install-service.sh http://192.168.0.144:8420   # rejoint l'application du PC
#   scripts/linux/install-service.sh                             # application complète ici
#
# Avec une URL : `fresque worker --coordinator URL` — la machine calcule pour cette
# application et s'y laisse piloter (entraîner un LoRA, choisir un dossier, recevoir des
# modèles), toujours en mode pull. Sans URL : `fresque serve` (éditeur sur le port 8420).
# Le mode se change ensuite dans ~/.config/fresque/service.env, puis :
#   sudo systemctl restart fresque
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER_NAME="$(id -un)"
ENV_FILE="$HOME/.config/fresque/service.env"
mkdir -p "$(dirname "$ENV_FILE")"
if [ ! -f "$ENV_FILE" ] || [ $# -gt 0 ]; then
  if [ $# -gt 0 ]; then
    printf 'FRESQUE_ARGS=worker --coordinator %s\n' "$1" > "$ENV_FILE"
  else
    printf 'FRESQUE_ARGS=serve --port 8420\n' > "$ENV_FILE"
  fi
fi
UNIT="$(mktemp)"
cat > "$UNIT" <<UNITEOF
[Unit]
Description=Fresque (génération d'images et entraînement de LoRA)
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$ROOT
EnvironmentFile=$ENV_FILE
Environment=PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
ExecStart=/bin/sh -c 'exec "$ROOT/.venv/bin/fresque" \$FRESQUE_ARGS'
Restart=on-failure
RestartSec=10
# Un entraînement en cours survit à un redémarrage du service (mise à jour) : Fresque
# en reprend le suivi au démarrage. Seul le processus principal est arrêté.
KillMode=process
# Le pilote NVIDIA peut arriver un peu après le réseau au démarrage.
ExecStartPre=/bin/sh -c 'for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi >/dev/null 2>&1 && exit 0; sleep 3; done; exit 0'

[Install]
WantedBy=multi-user.target
UNITEOF
SUDO=sudo
[ "$(id -u)" -eq 0 ] && SUDO=
$SUDO install -m 644 "$UNIT" /etc/systemd/system/fresque.service
rm -f "$UNIT"
$SUDO systemctl daemon-reload
$SUDO systemctl enable --now fresque.service
systemctl --no-pager --lines=5 status fresque.service || true
echo "Journal : journalctl -u fresque -f    Mode : $ENV_FILE"
