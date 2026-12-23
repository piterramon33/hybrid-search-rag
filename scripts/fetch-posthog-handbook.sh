#!/usr/bin/env bash
# Download the PostHog handbook that data/eval/posthog/questions.jsonl was written against, at a fixed
# commit, so chunk ids and evidence phrases stay stable. Only the handbook folders are checked out.
# Content of posthog.com's /contents/ folder: Copyright (c) 2020-2025 PostHog Inc., MIT license.
#
#   scripts/fetch-posthog-handbook.sh [DEST]        DEST defaults to .cache/posthog.com
#   DOCS_DIR=DEST/contents/handbook                 then point the pipeline at it
set -euo pipefail

COMMIT=786854773bd88019b6afeb19c881075ec708d7a1
DEST=${1:-.cache/posthog.com}
FOLDERS=(company engineering people support)

if [ -d "$DEST/.git" ] && [ "$(git -C "$DEST" rev-parse HEAD 2>/dev/null)" = "$COMMIT" ]; then
  echo "$DEST/contents/handbook (already at $COMMIT)"
  exit 0
fi
if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST")" ]; then
  echo "$DEST exists and is not this checkout; remove it or pass another folder" >&2
  exit 1
fi

mkdir -p "$DEST"
cd "$DEST"
git init -q
git config core.autocrlf false  # keep the files byte for byte as committed
git remote add origin https://github.com/PostHog/posthog.com.git
# Cone mode keeps these folders plus the files at the top of contents/handbook.
git sparse-checkout set --cone "${FOLDERS[@]/#/contents/handbook/}"
# One commit, and only the file contents the sparse checkout needs.
git fetch -q --depth 1 --filter=blob:none origin "$COMMIT"
git -c advice.detachedHead=false checkout -q FETCH_HEAD
test "$(git rev-parse HEAD)" = "$COMMIT"
echo "$DEST/contents/handbook"
