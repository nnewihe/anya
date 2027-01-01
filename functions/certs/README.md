Apple's root certificates for verifying StoreKit 2 / App Store Server
Notification signatures (src/apple.ts). They are public, but are pinned here
rather than fetched at runtime. Populate with `scripts/fetch_apple_roots.sh`
and commit the .cer files.
