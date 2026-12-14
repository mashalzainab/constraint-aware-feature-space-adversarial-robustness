#!/usr/bin/env bash
# Mine the six constraint families for one EMBER version (Section 4.2).
# Usage: scripts/mine_constraints.sh {ember_v2|ember_v3}
set -euo pipefail
NAME="${1:?usage: $0 ember_v2|ember_v3}"
CONFIG="configs/mining/${NAME}.json"
case "$NAME" in
  ember_v2) VERSION=2; PREPARE=constraint_mining.prepare_manifest ;;
  ember_v3) VERSION=3; PREPARE=constraint_mining.prepare ;;
  *) echo "unknown feature set: $NAME" >&2; exit 1 ;;
esac
MANIFEST="data/${NAME}/population_manifest.csv"

# 1. Sample populations and assign discovery/validation/test partitions.
if [ "$NAME" = ember_v2 ]; then
  python -m "$PREPARE" --config "$CONFIG" --out "$MANIFEST"
else
  python -m "$PREPARE" --config "$CONFIG" --out "data/${NAME}/prepared" --allow-unverified
  cp "data/${NAME}/prepared/manifest.csv" "$MANIFEST"
fi

# 2. Mine all six families and verify the catalogs.
python -m constraint_mining.pipeline \
  --config "$CONFIG" --manifest "$MANIFEST" \
  --out "catalogs/${NAME}" --feature-version "$VERSION"
