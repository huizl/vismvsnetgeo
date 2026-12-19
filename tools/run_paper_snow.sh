#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=${SNOW_REPO:-"$PWD/../SnowMVSNet"}
out="$PWD/outputs/gomvs_640_all"
ckpt=${SNOW_CKPT:-"$PWD/checkpoints/official/snow/finalmodel.ckpt"}
dtu=${DTU_ROOT:-/home/disk_10T/lzh_data/dtu_training/mvs_training/dtu}
if [[ -z "${SNOW_CKPT:-}" ]]; then
  for f in "$repo/checkpoints/dtu/pretrained/finalmodel.ckpt" "$PWD/checkpoints/finalmodel.ckpt" "$PWD/checkpoints/snow_model.ckpt"; do
    if [[ -s "$f" ]]; then ckpt="$f"; break; fi
  done
fi
if [[ ! -s "$ckpt" ]]; then
  mkdir -p "$(dirname "$ckpt")"
  python -c 'import gdown' || { echo 'Install gdown with python -m pip install gdown or set SNOW_CKPT.' >&2; exit 1; }
  python -m gdown "https://drive.google.com/uc?id=1coX-HjAWgpHiAKEPsGczmi5JWnqI__Id" -O "$ckpt.part"
  python - "$ckpt.part" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
with p.open('rb') as f:
    if p.stat().st_size < 100000 or f.read(2) not in (b'PK', b'\x80\x02', b'\x80\x03', b'\x80\x04', b'\x80\x05'):
        raise ValueError('Not a checkpoint. Check the official Drive link.')
PY
  mv -- "$ckpt.part" "$ckpt"
fi
if [[ ! -d "$repo" ]]; then git clone --depth 1 https://github.com/melung/SnowMVSNet.git "$repo"; fi
for f in "$repo/test_mvs4.py" "$repo/datasets/general_eval4.py" "$out/input/input_protocol.json" "$PWD/outputs/dtu_external_b/ucs/runtime_protocol.json" "$dtu/Cameras/pair.txt"; do
  [[ -s "$f" ]] || { echo "Missing: $f" >&2; exit 1; }
done
rev=$(git --git-dir="$repo/.git" rev-parse HEAD)
printf '%s\n' '["--interval_scale","1.06","--inverse_depth","--group_cor"]' > "$out/snow_options.json"
CUDA_VISIBLE_DEVICES="${GPU:-3}" python tools/run_paper_external_forward.py SnowMVSNet \
  --repo "$repo" --repo-revision "$rev" --checkpoint "$ckpt" --snow-options "$out/snow_options.json" \
  --input "$out/input" --output "$out/snow"
python tools/run_paper_dtu_benchmark.py --dtu-root "$dtu" --outdir "$out" score \
  --ucs-output "$PWD/outputs/dtu_external_b/ucs" --snow-output "$out/snow" --mask original
python - "$out/results/depth_main_table.csv" <<'PY'
import csv,sys
with open(sys.argv[1],encoding='utf-8-sig') as f:
    r=next(r for r in csv.DictReader(f) if r['model']=='SnowMVSNet')
for region in ('full','occlusion','joint'):
    if int(r[region+'_paired_pixels']) != int(r[region+'_gt_pixels']):
        raise ValueError('Incomplete common coverage: '+region)
    print(region,format(float(r[region+'_mae_mm']),'.3f'),'mm')
PY
