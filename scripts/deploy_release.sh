#!/usr/bin/env bash
# Run the tests, copy a committed version into data/releases/ and restart the bot from it.
# The bot never runs from the working checkout, so editing code here cannot break it.
#   scripts/deploy_release.sh            # deploy HEAD
#   scripts/deploy_release.sh <release>  # roll back to an existing data/releases/<release>
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
dropin=$HOME/.config/systemd/user/stickerradar.service.d/20-stickerradar-release.conf
prev=$(sed -n 's/^WorkingDirectory=//p' "$dropin")

if [[ $# -eq 1 ]]; then
  dir=$root/data/releases/$1
  [[ -d $dir ]] || { echo "no such release: $dir" >&2; exit 1; }
else
  [[ -z $(git status --porcelain) ]] || { echo "commit your changes first" >&2; exit 1; }
  .venv/bin/python -m pytest -q -p no:cacheprovider tests
  dir=$root/data/releases/stickerradar-$(date +%Y%m%d-%H%M)-$(git rev-parse --short HEAD)
  mkdir -p "$dir"
  git archive HEAD | tar -x -C "$dir"
fi

sed -i "s#^WorkingDirectory=.*#WorkingDirectory=$dir#" "$dropin"
systemctl --user daemon-reload
systemctl --user restart stickerradar
sleep 8
if systemctl --user is-active --quiet stickerradar; then
  echo "running: $dir"
  echo "roll back: scripts/deploy_release.sh $(basename "$prev")"
else
  echo "bot failed to start, rolling back to $prev" >&2
  sed -i "s#^WorkingDirectory=.*#WorkingDirectory=$prev#" "$dropin"
  systemctl --user daemon-reload
  systemctl --user restart stickerradar
  exit 1
fi
