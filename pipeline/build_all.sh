#!/bin/bash
# Rebuilds every model from its sources:  pipeline/build_all.sh
# Python 3.12 or later with numpy, scipy, trimesh, scikit-image, embreex, manifold3d, shapely, fast-simplification and pillow; the scans of the skull are simplified with meshoptimizer (npm install in the root). Intermediate results go to $ATLAS_WORK.
set -e -o pipefail
cd "$(dirname "$0")"
export ATLAS_WORK="${ATLAS_WORK:-$PWD/trabajo}" OMP_NUM_THREADS=1
PY="${PYTHON:-python3} -W ignore"
mkdir -p "$ATLAS_WORK"
paso() { local t=$SECONDS; for p in "$@"; do $PY $p > "$ATLAS_WORK/${p// /_}.log" 2>&1 & done; for j in $(jobs -p); do wait "$j" || { echo "failed: $*"; tail -n 12 "$ATLAS_WORK"/*.log; exit 1; }; done; echo "$* $((SECONDS - t)) s"; }

paso sources.py
paso cat_bones.py dog_bones.py
paso coyote.py register.py
paso dog_skeleton.py
rm -f "$ATLAS_WORK/dog_skel0.pkl"; paso dog_pose.py       # standing pose
paso transfer.py
rm -f "$ATLAS_WORK"/{cat_base,dog_skel,dog_muscles}_raw.pkl; paso tail.py       # the root of the tail is lifted, and hock.py seats talus and calcaneus by their joint faces
paso endocast.py
paso brain.py
paso nervous_build.py deep_build.py
paso "organs.py prep only"
paso larynx.py                                             # the scan of the larynx, cut into cartilages, folds and hyoid bones
paso ct_vessels.py heart.py                                # vessels of the belly, heart and great vessels, measured on the scans
paso organs.py
paso "lungs.py save"
paso vessels.py skin.py
paso "skull_scan.py perro" "skull_scan.py gato" "skull_scan.py jaw_perro jaw_gato" "skull_scan.py model"    # the head: real skulls bone by bone
paso "skull_trace.py perro" "skull_trace.py gato"
paso "skull_shell.py perro" "skull_shell.py gato"
paso skull_pieces.py
paso skull_map.py
paso skull_inside.py
paso skull_nose.py
paso landmarks.py
paso "export.py gato" ; paso "export.py perro"
paso web_export.py
node ../tools/pack.mjs "$ATLAS_WORK/web"
