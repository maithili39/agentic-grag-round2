#!/usr/bin/env bash
# Put the web page online: ./web/share.sh  -> prints a link that works while this runs.
#
# The page and TigerGraph stay on this computer; cloudflared (Cloudflare's tunnel client,
# https://github.com/cloudflare/cloudflared) forwards the link to them. The link holds an
# access code, kept in web/.access so it is the same next time (delete the file for a new
# one). WEB_DAILY_QUESTIONS (default 60) caps the questions a day, and so the cost.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
command -v cloudflared >/dev/null || { echo "cloudflared is not installed: see the link in this file"; exit 1; }
[ -f web/dist/index.html ] || { echo "build the page first: (cd web && npm ci && npm run build)"; exit 1; }
[ -s web/.access ] || (umask 077; .venv/bin/python -c "import secrets; print(secrets.token_urlsafe(12))" > web/.access)
WEB_ACCESS_CODE="$(cat web/.access)"
export WEB_ACCESS_CODE

log="$(mktemp)"
trap 'kill $(jobs -p) 2>/dev/null; rm -f "$log"' EXIT
.venv/bin/python web/server.py >/dev/null &
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8765 >"$log" 2>&1 &
for _ in $(seq 120); do
  url="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$log" | head -1 || true)"
  # 401 without the code: the server on the port is up and protected
  [ -n "$url" ] && [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/api/status)" = 401 ] && break
  url=""
  sleep 1
done
[ -n "$url" ] || { echo "The page could not be put online. Is port 8765 in use?"; tail -5 "$log"; exit 1; }
echo "Share this link (it works until you close this window):"
echo "$url/#code=$WEB_ACCESS_CODE"
wait -n
