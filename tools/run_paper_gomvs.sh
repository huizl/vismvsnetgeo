#!/usr/bin/env bash
# Run from the same environment as the original DTU GoMVS evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."

data_root=${DATA_ROOT:-/home/disk_10T/lzh_data}
dtu="$data_root/dtu_training/mvs_training/dtu"
repo=${GOMVS_REPO:-"$PWD/../GoMVS"}
checkpoint=${GOMVS_CKPT:-"$repo/outputs/dtu_training/dtu_model_000012.ckpt"}
ucs="$PWD/outputs/dtu_external_b/ucs"
scans=()
case "${1:-scan1}" in
    scan1) scans=(--scans scan1); out="$PWD/outputs/gomvs_640_scan1" ;;
    all) out="$PWD/outputs/gomvs_640_all" ;;
    *) echo "Usage: bash tools/run_paper_gomvs.sh [scan1|all]" >&2; exit 2 ;;
esac

for file in "$checkpoint" "$repo/datasets/general_eval.py" "$ucs/runtime_protocol.json" \
            "$data_root/dtu_test_normal/scan1/000000_normal.npy" "$dtu/Cameras/pair.txt"; do
    if [[ ! -s "$file" ]]; then
        echo "Missing file: $file" >&2
        exit 1
    fi
done
revision=$(git --git-dir="$repo/.git" rev-parse HEAD)
benchmark=(python tools/run_paper_dtu_benchmark.py --dtu-root "$dtu" --outdir "$out")
"${benchmark[@]}" prepare "${scans[@]}"
CUDA_VISIBLE_DEVICES="${GPU:-3}" python tools/run_paper_external_forward.py GoMVS \
    --repo "$repo" --repo-revision "$revision" --checkpoint "$checkpoint" \
    --gomvs-dtu "$data_root/dtu_test" --normal-root "$data_root/dtu_test_normal" \
    --input "$out/input" --output "$out/gomvs"
"${benchmark[@]}" score --ucs-output "$ucs" --gomvs-output "$out/gomvs" --mask original
python - "$out/results_ucs_gomvs/depth_main_table.csv" <<'PY'
import csv
import sys

print("Model                 Full     Occlusion     Joint  (MAE, mm)")
with open(sys.argv[1], encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        print(f"{row['model']:19} {float(row['full_mae_mm']):7.3f} "
              f"{float(row['occlusion_mae_mm']):12.3f} {float(row['joint_mae_mm']):9.3f}")
PY
