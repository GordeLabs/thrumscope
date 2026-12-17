#!/bin/sh
# Fetch the CWRU bearing data (NumPy mirror of the Case Western Reserve University
# Bearing Data Center files) used for the real-data check in docs/RESULTS.md.
# Only the 12 kHz drive-end files and the normal baselines (~130 MB).
set -e
DEST=${1:-cwru}
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/srigas/CWRU_Bearing_NumPy "$DEST"
cd "$DEST"
git ls-tree -r --name-only HEAD | grep -E '(_Normal|_(IR|B|OR@6)_(7|14|21)_DE12)\.npz' | tr '\n' '\0' | xargs -0 git checkout HEAD --
echo "Now run: python tools/train_eval.py --cwru $DEST/Data"
