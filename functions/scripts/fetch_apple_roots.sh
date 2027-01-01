#!/usr/bin/env bash
# fetch_apple_roots.sh -- download Apple's root CAs into functions/certs/ for
# src/apple.ts. Run once; commit the .cer files. Compare the printed SHA-256
# fingerprints with https://www.apple.com/certificateauthority/ before
# committing.
set -euo pipefail
cd "$(dirname "$0")/../certs"
for f in AppleRootCA-G3.cer AppleRootCA-G2.cer AppleIncRootCertificate.cer; do
  curl -fsSL -o "$f" "https://www.apple.com/certificateauthority/$f"
  printf '%s  ' "$f"; openssl x509 -inform DER -in "$f" -noout -fingerprint -sha256
done
