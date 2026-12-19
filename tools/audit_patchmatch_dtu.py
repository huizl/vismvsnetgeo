"""Read-only audit of saved DTU depths. No inference or changes to paper scores."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

from run_paper_patchmatch import ROOT, SHA, SETTINGS, camera, checkpoint_hash, staged_pairs


def split(gt, mask, near, far, predictions):
    inside = (gt >= near) & (gt <= far)
    for group, keep in [('all', mask), ('inside', mask & inside), ('outside', mask & ~inside)]:
        if not keep.any():
            continue
        y = gt[keep].astype(float)
        sums = dict(pixels=len(y), outside_pixels=int((~inside[keep]).sum()),
                    distance_to_interval_mm=np.abs(y-y.clip(near, far)).sum())
        for name, pred in predictions.items():
            x = pred[keep].astype(float)
            if not (np.isfinite(x) & (x > 0)).all():
                raise ValueError(f'Invalid {name} depth on evaluated GT pixels')
            sums[name+'_abs_mm'] = np.abs(x-y).sum()
            sums[name+'_bias_mm'] = (x-y).sum()
            sums[name+'_over_100'] = int((np.abs(x-y) > 100).sum())
            sums[name+'_above_far'] = int((x > far).sum())
        yield group, sums


def server_view(args, scan, ref, sources, options):
    import cv2
    from run_paper_dtu_benchmark import prediction_files, align_depth, read_camera, read_pfm
    from run_paper_dtu_mask_sensitivity import make_masks
    from tools.eval_region_metrics_dtu_yao import (
        geometry_region_maps, percentile_mask, read_dtu_depth, read_train_camera, to_2d)
    root = str(args.dtu_root)
    gt = read_dtu_depth(root, scan, ref)
    with Image.open(args.dtu_root / 'Depths' / (scan+'_train') / f'depth_visual_{ref:04d}.png') as im:
        valid = (to_2d(np.asarray(im)) > 127.5) & np.isfinite(gt) & (gt > 0)
    geometry = geometry_region_maps(root, scan, ref, sources, gt,
                                    options['occ_abs_tol'], options['occ_rel_tol'])
    masks = make_masks(valid, geometry, percentile_mask, options['large_disp_pct'])['original']
    k, pose = read_train_camera(root, ref)
    pfm, cam = prediction_files('PatchmatchNet', args.out/'patchmatch', scan, ref)
    depth, scale = read_pfm(str(pfm))
    sk, sp = read_camera(cam)
    if depth.shape != (512, 640) or scale != 1 or not np.allclose(sp, pose, atol=1e-4, rtol=0):
        raise ValueError(f'{pfm}: unexpected shape, units or extrinsics')
    np.testing.assert_allclose(sk[:2], k[:2]*4, atol=1e-4, rtol=0)
    aligned = align_depth(depth, sk, k, gt.shape)
    # Integer camera-coordinate mapping is the official score. Resize is a sensitivity check only.
    np.testing.assert_allclose(aligned, depth[::4, ::4], atol=1e-3, rtol=0)
    return gt, valid, masks['joint_ge1'], masks['occluded_ge1'], dict(
        patch=aligned, patch_resize=cv2.resize(depth, gt.shape[::-1], interpolation=cv2.INTER_LINEAR))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-subset', action='store_true', help='Only view 13 GT and internal predictions')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/patchmatch_640_all')
    p.add_argument('--repo', type=Path, default=ROOT.parent/'PatchmatchNet')
    p.add_argument('--dtu-root', type=Path, default=Path('/home/disk_10T/lzh_data/dtu_training/mvs_training/dtu'))
    args = p.parse_args()
    results = args.out/'results_patchmatch_original'
    protocol = json.loads((results/'score_protocol.json').read_text())
    setup = protocol['input']
    scans = setup['scans']
    cache = ROOT/'outputs/first_batch_existing_weights'
    staged = ROOT/'outputs/gomvs_640_all/input' if args.local_subset else args.out/'input'
    if json.loads((staged/'input_protocol.json').read_text()) != setup or len(set(scans)) != 22:
        raise ValueError('Staged input differs from scoring protocol')
    pairs = staged_pairs(staged, scans)
    if checkpoint_hash(args.repo/'checkpoints/params_000007.ckpt') != SHA:
        raise ValueError('Unexpected checkpoint')
    if not args.local_subset:
        from run_paper_dtu_benchmark import original_pairs
        expected = original_pairs(args.dtu_root)
        meta = json.loads((args.out/'patchmatch/inference_protocol.json').read_text())
        if (meta['checkpoint_sha256'] != SHA or meta['input'] != setup or meta['settings'] != SETTINGS
                or meta['model'] != 'PatchmatchNet'):
            raise ValueError('Inference protocol mismatch')
        for file, sha in meta['source_sha256'].items():
            if checkpoint_hash(args.repo/'models'/file) != sha:
                raise ValueError('Model code changed: '+file)
    with (results/'depth_per_scan.csv').open(encoding='utf-8-sig') as stream:
        scores = {(r['scan'], r['region'], r['model']): r for r in csv.DictReader(stream)}
    regions = ('full', 'joint') if args.local_subset else ('full', 'occlusion', 'joint')
    totals = defaultdict(lambda: defaultdict(float))
    details = []
    for scan in scans:
        views = json.loads((cache/'dtu_fusion/View5/test/depth/Base'/scan/'views.json').read_text())
        if len(views) != 49 or {v['view'] for v in views} != set(range(49)):
            raise ValueError(f'{scan}: incomplete view list')
        for view in views:
            ref = view['view']
            if args.local_subset and ref != 13:
                continue
            ids = pairs[scan, ref]
            if ids != view['sources'] or (not args.local_subset and expected[ref] != ids):
                raise ValueError(f'{scan}/{ref}: source order mismatch')
            k, pose, near, far = camera(staged/scan/'cams'/f'{ref:08d}_cam.txt')
            if args.local_subset:
                path = cache/'dtu_matched_windows/test/View5/Base+B'/f'{scan}_view13_light3/arrays.npz'
                with np.load(path) as z:
                    gt = z['gt']
                    valid = z['valid'].astype(bool)
                    joint = valid & z['mask_large_disp_and_occluded'].astype(bool)
                preds = {}
            else:
                src = args.dtu_root/'Rectified'/f'{scan}_train'/f'rect_{ref+1:03d}_3_r5000.png'
                if checkpoint_hash(src) != checkpoint_hash(staged/scan/'images'/f'{ref:08d}.jpg'):
                    raise ValueError(f'{scan}/{ref}: image mismatch')
                gt, valid, joint, occ, preds = server_view(args, scan, ref, ids, protocol['geometry'])
            for key, label in [('Base', 'base'), ('Base+B', 'bus'), ('Base+A+B+C', 'full')]:
                with np.load(cache/'dtu_fusion/View5/test/depth'/key/scan/f'{ref:08d}.npz') as z:
                    np.testing.assert_allclose(z['intrinsics'][:2]*2, k[:2], rtol=0, atol=1e-4)
                    np.testing.assert_allclose(z['extrinsics'], pose, rtol=0, atol=1e-4)
                    depth = z['depth']
                    h, w = gt.shape
                    preds[label] = depth.reshape(h, 2, w, 2).mean(axis=(1, 3))
            masks = {'full': valid, 'joint': joint}
            if not args.local_subset:
                masks['occlusion'] = occ
            for region, mask in masks.items():
                for group, sums in split(gt, mask, near, far, preds):
                    details.append(dict(scan=scan, ref=ref, region=region, group=group, **sums))
                    for name, value in sums.items():
                        totals[scan, region, group][name] += value
        if not args.local_subset:
            for region in regions:
                t = totals[scan, region, 'all']
                for name, model in [('patch', 'PatchmatchNet'), ('full', 'Full')]:
                    entry = scores[scan, region, model]
                    if t['pixels'] != int(entry['paired_pixels']):
                        raise ValueError(f'{scan}: different GT support')
                    np.testing.assert_allclose(t[name+'_abs_mm']/t['pixels'], float(entry['mae_mm']),
                                               atol=1e-4, rtol=0)
        print('Checked', scan, flush=True)
    dest = args.out/('audit_view13' if args.local_subset else 'audit_all')
    dest.mkdir(exist_ok=True)
    summary = []
    for scan in ['ALL', *scans]:
        for region in regions:
            for group in ('all', 'inside', 'outside'):
                sums = defaultdict(float)
                for (s, r, g), fields in totals.items():
                    if scan in ('ALL', s) and r == region and g == group:
                        for name, value in fields.items():
                            sums[name] += value
                if not sums['pixels']:
                    continue
                n = int(sums.pop('pixels'))
                row = dict(scan=scan, region=region, group=group, pixels=n,
                           outside_fraction=sums.pop('outside_pixels')/n,
                           **{k: v/n for k, v in sums.items()})
                summary.append(row)
                if scan == 'ALL':
                    print(region, group, n, {k: round(v, 4) for k,v in row.items()
                                             if k.endswith('_abs_mm') or k == 'outside_fraction'})
    for name, rows in [('summary', summary), ('per_view_sums', details)]:
        with (dest/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(dest)


if __name__ == '__main__':
    main()
