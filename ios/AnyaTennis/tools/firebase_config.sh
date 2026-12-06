#!/bin/sh
# Copies the gitignored GoogleService-Info.plist into the built app and
# registers its REVERSED_CLIENT_ID as a URL scheme (Google sign-in returns to
# the app through it). Run by the "Firebase config" build phase (project.yml).
#
# Without the file: Debug builds carry on, and the app runs its account
# features against the local stub (Account/StubBackend.swift); Release builds
# stop here, so an archive can't go to the store without sign-in and billing.
set -eu
SOURCE="${SRCROOT}/AnyaTennis/Resources/GoogleService-Info.plist"
APP="${TARGET_BUILD_DIR}/${WRAPPER_NAME}"
INFO="${TARGET_BUILD_DIR}/${INFOPLIST_PATH}"
BUDDY=/usr/libexec/PlistBuddy

if [ ! -f "$SOURCE" ]; then
  rm -f "$APP/GoogleService-Info.plist"
  if [ "${CONFIGURATION}" = "Release" ]; then
    echo "error: AnyaTennis/Resources/GoogleService-Info.plist is missing. Download it from the Firebase console (project anya-tennis-61658, iOS app com.build2launch.anyatennis); see APP_STORE.md."
    exit 1
  fi
  echo "warning: no GoogleService-Info.plist; account features use the local stub backend (Debug only)."
  exit 0
fi

BUNDLE_ID=$("$BUDDY" -c "Print :BUNDLE_ID" "$SOURCE")
if [ "$BUNDLE_ID" != "${PRODUCT_BUNDLE_IDENTIFIER}" ]; then
  echo "error: GoogleService-Info.plist is for $BUNDLE_ID, not ${PRODUCT_BUNDLE_IDENTIFIER}."
  exit 1
fi
cp "$SOURCE" "$APP/GoogleService-Info.plist"

REVERSED=$("$BUDDY" -c "Print :REVERSED_CLIENT_ID" "$SOURCE" 2>/dev/null || true)
# Appended (a YouTube client's scheme may already be there), once: the
# processed Info.plist survives incremental builds.
if [ -n "$REVERSED" ] && ! "$BUDDY" -c "Print :CFBundleURLTypes" "$INFO" 2>/dev/null | grep -q "$REVERSED"; then
  "$BUDDY" -c "Print :CFBundleURLTypes" "$INFO" >/dev/null 2>&1 || "$BUDDY" -c "Add :CFBundleURLTypes array" "$INFO"
  N=$("$BUDDY" -c "Print :CFBundleURLTypes" "$INFO" | grep -c "Dict {" || true)
  "$BUDDY" -c "Add :CFBundleURLTypes:$N dict" \
           -c "Add :CFBundleURLTypes:$N:CFBundleURLName string google-sign-in" \
           -c "Add :CFBundleURLTypes:$N:CFBundleURLSchemes array" \
           -c "Add :CFBundleURLTypes:$N:CFBundleURLSchemes:0 string $REVERSED" "$INFO"
fi
