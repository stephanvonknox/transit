#!/usr/bin/env bash
# Veritas VPS deploy script
# Usage: ./deploy.sh [--restart-only]
set -euo pipefail

DEPLOY_DIR="/opt/veritas"
FRONTEND_DIR="/var/www/html/northstar"
SERVICE="veritas"

echo "=== Veritas deploy ==="

if [[ "${1:-}" != "--restart-only" ]]; then
    # ── Sync backend ──────────────────────────────────────────────────────────
    echo "[1/4] Syncing backend..."
    sudo rsync -a --delete \
        backend/ requirements.txt gunicorn.conf.py \
        "$DEPLOY_DIR/"

    # ── Sync frontend ─────────────────────────────────────────────────────────
    echo "[2/4] Syncing frontend..."
    sudo mkdir -p "$FRONTEND_DIR"
    sudo rsync -a --delete frontend/ "$FRONTEND_DIR/"

    # ── Sync product pages ────────────────────────────────────────────────────
    sudo mkdir -p "$FRONTEND_DIR/product"
    sudo rsync -a --delete product/ "$FRONTEND_DIR/product/"

    # ── Install/update Python deps ─────────────────────────────────────────────
    echo "[3/4] Installing dependencies..."
    sudo "$DEPLOY_DIR/.venv/bin/pip" install -q --upgrade \
        -r "$DEPLOY_DIR/requirements.txt"
fi

# ── Restart service ───────────────────────────────────────────────────────────
echo "[4/4] Restarting service..."
sudo systemctl restart "$SERVICE"
sudo systemctl status "$SERVICE" --no-pager -l | head -20

# ── Health check ──────────────────────────────────────────────────────────────
echo ""
echo "Waiting for health check..."
sleep 3
STATUS=$(curl -sf http://127.0.0.1:8000/health | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])" 2>/dev/null || echo "FAILED")
if [[ "$STATUS" == "ok" ]]; then
    echo "✓ Health check passed — Veritas is running."
else
    echo "✗ Health check FAILED. Check: sudo journalctl -u $SERVICE -n 50"
    exit 1
fi
