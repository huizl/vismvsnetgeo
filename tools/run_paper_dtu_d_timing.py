"""Remeasure DTU forward and fusion costs for experiment D, reusing the existing depth maps."""
import argparse
from datetime import datetime
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from paper_tables import ROOT, write_csv
from run_paper_dtu_fusion import fuse_scan, historical_protocol
from run_paper_dtu_runtime import SELECTION, benchmark, load_inputs, summarize_fusion, summarize_runtime

OUTPUT = ROOT / 'outputs'
CACHES = {
    'range': 'paper_requested_models/dtu_fusion/View5/test/depth/range',
    'vis': 'paper_requested_models/dtu_fusion/View5/test/depth/vis',
    'oa': 'dtu_experiment_d/fusion/View5/test/depth/oa',
    'hyp': 'first_batch_existing_weights/dtu_fusion/View5/test/depth/Base+A+B+C',
}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_depths(protocols, samples):
    reference = {}
    for model, relative in CACHES.items():
        folder = OUTPUT / relative
        cached = read(folder / 'protocol.json')
        for key, value in protocols[model].items():
            if key == 'checkpoint':
                if PurePosixPath(cached[key]).parts[-2:] != Path(value).parts[-2:]:
                    raise ValueError(f'{folder}: checkpoint mismatch')
            elif key != 'name' and cached[key] != value:
                raise ValueError(f'{folder}: different {key}')
        for sample in samples:
            scan = sample['scan']
            views = read(folder / scan / 'views.json')
            pairs = {v['view']: v['sources'] for v in views}
            if len(views) != 49 or set(pairs) != set(range(49)) or pairs != reference.setdefault(scan, pairs):
                raise ValueError(f'{model}/{scan}: incomplete views or inconsistent source order')
            for ref, sources in pairs.items():
                if len(sources) != 4 or len(set(sources)) != 4 or ref in sources or not set(sources) <= pairs.keys():
                    raise ValueError(f'{model}/{scan}/{ref}: invalid source views')
                path = folder / scan / f'{ref:08d}.npz'
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Validate synchronized caches without a GPU')
    parser.add_argument('--dtu-root', type=Path, default=Path('/home/disk_10T/lzh_data/dtu_training/mvs_training/dtu'))
    parser.add_argument('--checkpoint-root', type=Path, default=ROOT / 'checkpoints/dtu')
    args = parser.parse_args()
    args.series, args.split, args.models = 'View5', 'test', list(CACHES)
    samples = read(SELECTION)
    scans = [s['scan'] for s in samples]
    if len(scans) != 22 or len(set(scans)) != 22:
        raise ValueError('Expected 22 distinct DTU test scans')
    options = read(ROOT / 'tools/paper_eval_args.example.json')
    protocols = historical_protocol(args, options)
    pairs = check_depths(protocols, samples)
    print('Validated 4 x 22 x 49 cached depth paths, protocols and source orders.', flush=True)
    if args.check_only:
        return

    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error('Expose exactly one GPU via CUDA_VISIBLE_DEVICES')
    for protocol in protocols.values():
        if not Path(protocol['checkpoint']).is_file():
            raise FileNotFoundError(protocol['checkpoint'])
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs, manifest = load_inputs(args.dtu_root, samples, 5, options)
    if tuple(inputs[0][0].shape) != (1, 5, 3, 512, 640):
        raise ValueError('Expected five-view 640 x 512 input')
    for spec in manifest:
        if spec['sources'] != pairs[spec['scan']][spec['view']] or spec['light'] != 3:
            raise ValueError(f'Forward and fusion inputs differ: {spec}')
    out = OUTPUT / 'dtu_experiment_d' / 'remeasure' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out, flush=True)
    fusion = SimpleNamespace(fusion_device='cuda', pixel_threshold=1.0, relative_threshold=0.01, min_consistent=2)
    settings = dict(gpu=torch.cuda.get_device_name(), pytorch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), configurations=protocols, samples=manifest,
                    image_tensor_shape=list(inputs[0][0].shape), warmup_per_round=10, repeats=3,
                    dtype='float32', tf32=False, autocast=False, cudnn_benchmark=False,
                    caches=CACHES, fusion=vars(fusion), series='View5')
    (out/'protocol.json').write_text(json.dumps(settings, indent=2), encoding='utf8')
    rows = []
    for offset in range(3):
        for name in args.models[offset:] + args.models[:offset]:
            print(f'Forward round {offset+1}/3: {name}', flush=True)
            batch = benchmark(SimpleNamespace(warmup=10, repeats=1), protocols[name], samples, inputs)
            rows.extend(dict(row, repeat=offset+1) for row in batch)
            torch.cuda.empty_cache()
    write_csv(out/'runtime_per_view.csv', rows)
    summary = summarize_runtime(rows, args.models)
    write_csv(out/'runtime_summary.csv', summary)
    for row in summary:
        print(row, flush=True)

    rows = []
    with TemporaryDirectory(dir=out) as scratch:
        # Warm CUDA linear algebra and file output before the first measured scan.
        ply = Path(scratch) / 'scan.ply'
        fuse_scan(OUTPUT / CACHES['vis'] / scans[0], ply, fusion, profile=True)
        ply.unlink()
        for i, scan in enumerate(scans):
            start = i % len(args.models)
            for name in args.models[start:] + args.models[:start]:
                torch.cuda.synchronize()
                metrics = fuse_scan(OUTPUT / CACHES[name] / scan, ply, fusion, profile=True)
                ply.unlink()
                rows.append(dict(series='View5', scan=scan, configuration=name, raw_model_type=name,
                                 raw_csv_code=protocols[name]['csv_code'], **metrics))
            print(f'Fusion {i+1}/22: {scan}', flush=True)
            write_csv(out/'fusion_per_scan.csv', rows)
    summary = summarize_fusion(out/'fusion_per_scan.csv', 'View5', scans, protocols)
    for row in summary:
        group = [r for r in rows if r['configuration'] == row['configuration']]
        for key in ('load_transfer_s', 'geometry_s', 'pack_write_s'):
            row['median_' + key] = float(np.median([r[key] for r in group]))
        print(row, flush=True)
    write_csv(out/'fusion_runtime_summary.csv', summary)
    print(f'Finished: {out}')


if __name__ == '__main__':
    main()
