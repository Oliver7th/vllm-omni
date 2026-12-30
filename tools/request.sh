#!/usr/bin/env bash
# Wait for /health before running the warmup and the measured request.
set -euo pipefail
out=${1:?Usage: bash tools/request.sh OUTPUT_DIRECTORY}
url="http://127.0.0.1:${PORT:-8000}"
mkdir -p "$out"
curl --noproxy '*' --fail --silent --show-error "$url/health" >/dev/null
for phase in warmup run1; do
  curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7200 "$url/v1/videos/sync" \
    -H 'Accept: video/mp4' \
    --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
    -F seconds=10 -F size=1280x720 -F fps=25 -F num_inference_steps=16 -F seed=42 \
    -w '%{http_code} %{time_total} %{size_download}\n' \
    -o "$out/$phase.mp4" | tee "$out/$phase.timing"
  sha256sum "$out/$phase.mp4"
done
