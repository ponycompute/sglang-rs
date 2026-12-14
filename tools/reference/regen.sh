#!/bin/sh
# Recomputes crates/model/tests/data/*.json from models dumped by
#   SGLANG_RS_REF_DIR=$1 cargo test -p sglang-model dump_reference -- --ignored
set -e
dir="$1"
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../../crates/model/tests/data"
for m in "$dir"/*/; do
  name="$(basename "$m")"
  python3 -I "$here/hf_forward.py" "$m" "$m/tokens.json" "$out/$name.json"
  echo "$name"
done
