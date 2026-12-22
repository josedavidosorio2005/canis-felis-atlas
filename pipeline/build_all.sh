#!/bin/bash
# Rebuilds every model from its sources:  pipeline/build_all.sh
# Python 3.12 or later with numpy, scipy, trimesh, scikit-image, embreex, manifold3d, fast-simplification and pillow. Intermediate results go to $ATLAS_WORK.
set -e -o pipefail
cd "$(dirname "$0")"
export ATLAS_WORK="${ATLAS_WORK:-$PWD/trabajo}" OMP_NUM_THREADS=1
PY="${PYTHON:-python3} -W ignore"
mkdir -p "$ATLAS_WORK"
paso() { local t=$SECONDS; for p in "$@"; do $PY $p > "$ATLAS_WORK/${p%% *}.log" 2>&1 & done; for j in $(jobs -p); do wait "$j" || { echo "failed: $*"; tail -n 12 "$ATLAS_WORK"/*.log; exit 1; }; done; echo "$* $((SECONDS - t)) s"; }

paso sources.py
paso cat_bones.py dog_bones.py
paso coyote.py register.py
paso dog_skeleton.py
rm -f "$ATLAS_WORK/dog_skel0.pkl"; paso dog_pose.py       # standing pose
paso transfer.py
paso endocast.py
paso brain.py
paso nervous_build.py deep_build.py
paso "organs.py prep"
paso "lungs.py save"
paso vessels.py skin.py
paso landmarks.py
paso "export.py gato" ; paso "export.py perro"
paso web_export.py
node ../tools/pack.mjs "$ATLAS_WORK/web"
