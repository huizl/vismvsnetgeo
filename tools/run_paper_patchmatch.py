"""DTU PatchmatchNet accuracy only. Run with --mode scan1, then --mode all."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from run_paper_external_forward import checkpoint_hash, save_prediction, staged_pairs

ROOT = Path(__file__).resolve().parents[1]
SHA = '477b056c62355d82649cdd00a01086a34183ac11f2ce0ddabbf84efb0248d8d4'
SETTINGS = dict(patchmatch_interval_scale=[0.005, 0.0125, 0.025],
                propagation_range=[6, 4, 2], patchmatch_iteration=[1, 2, 2],
                patchmatch_num_sample=[8, 8, 16], propagate_neighbors=[0, 8, 16],
                evaluate_neighbors=[9, 9, 9])


def camera(path):
    lines = path.read_text(encoding='ascii').splitlines()
    pose = np.array([x.split() for x in lines[1:5]], dtype=np.float32)
    k = np.array([x.split() for x in lines[7:10]], dtype=np.float32)
    near, step = map(float, lines[11].split())
    far = near + 191 * step * 1.06
    if not (pose.shape == (4, 4) and k.shape == (3, 3) and 0 < near < far < np.inf):
        raise ValueError(path)
    return k, pose, near, far


def infer(args, setup, pairs):
    import torch
    sys.path.insert(0, str(args.repo))
    from models.net import PatchmatchNet
    from datasets.data_io import read_image, save_pfm

    model = PatchmatchNet(**SETTINGS)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model']
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    model.eval().cuda()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        for scan in setup['scans']:
            folder = args.input / scan
            cams, imgs = {}, {}
            for i in range(49):
                cams[i] = camera(folder / 'cams' / f'{i:08d}_cam.txt')
                image, _, _ = read_image(str(folder / 'images' / f'{i:08d}.jpg'))
                if image.shape != (512, 640, 3):
                    raise ValueError(f'{scan}/{i}: RGB dimensions differ')
                imgs[i] = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
            for ref in range(49):
                ids = [ref, *pairs[scan, ref]]
                k, pose, near, far = cams[ref]
                matrices = [torch.from_numpy(np.stack([cams[i][j] for i in ids])[None]).cuda()
                            for j in (0, 1)]
                torch.manual_seed(42 + int(scan[4:]) * 49 + ref)
                depth, _, _ = model([imgs[i].cuda() for i in ids], *matrices,
                                    torch.tensor([near], device='cuda'), torch.tensor([far], device='cuda'))
                depth = depth.squeeze().cpu().numpy()
                if depth.shape != (512, 640) or not np.isfinite(depth).all() or depth.min() <= 0:
                    raise ValueError(f'{scan}/{ref}: invalid depth {depth.shape}')
                cam = np.zeros((2, 4, 4), dtype=np.float32)
                cam[0], cam[1, :3, :3] = pose, k
                save_prediction(args, scan, ref, depth, cam, save_pfm)
            print(f'{scan}: 49 predictions saved', flush=True)
    record = dict(model=args.model, input=setup, checkpoint_sha256=SHA, settings=SETTINGS,
                  depth_range='near to near + 191 * interval * 1.06 mm', seed='42 + scan_id * 49 + ref',
                  source_sha256={f.name: checkpoint_hash(f) for f in (args.repo / 'models').glob('*.py')})
    (args.output / 'inference_protocol.json').write_text(json.dumps(record, indent=2), encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=ROOT.parent / 'PatchmatchNet')
    p.add_argument('--dtu-root', type=Path, default=Path('/home/disk_10T/lzh_data/dtu_training/mvs_training/dtu'))
    p.add_argument('--mode', choices=['scan1', 'all'], default='scan1')
    p.add_argument('--check-only', action='store_true', help='Verify the existing GoMVS staged inputs without CUDA')
    p.add_argument('--score-only', action='store_true')
    p.add_argument('--mask', choices=['original', 'comparable_sources'], default='original')
    args = p.parse_args()
    args.repo = args.repo.resolve()
    args.model = 'PatchmatchNet'
    args.checkpoint = args.repo / 'checkpoints/params_000007.ckpt'
    if checkpoint_hash(args.checkpoint) != SHA:
        raise ValueError('Expected the official params_000007.ckpt')
    out = ROOT / 'outputs' / ('patchmatch_640_' + args.mode)
    args.output = out / 'patchmatch'
    args.input = out / 'input'
    benchmark = [sys.executable, str(ROOT / 'tools/run_paper_dtu_benchmark.py'),
                 '--dtu-root', str(args.dtu_root.resolve()), '--outdir', str(out)]
    if args.check_only:
        args.input = ROOT / 'outputs/gomvs_640_all/input'
    elif not args.score_only:
        subprocess.run(benchmark + ['prepare'] + (['--scans', 'scan1'] if args.mode == 'scan1' else []),
                       check=True, cwd=ROOT)
    setup = json.loads((args.input / 'input_protocol.json').read_text(encoding='utf8'))
    scans = setup['scans']
    if (setup['image_wh'] != [640, 512] or setup['inference_views'] != 5 or setup['light'] != 3
            or len(set(scans)) != (22 if args.mode == 'all' or args.check_only else 1)):
        raise ValueError('Unexpected input settings')
    pairs = staged_pairs(args.input, scans)
    if args.check_only:
        from PIL import Image
        for scan, ref in pairs:
            camera(args.input / scan / 'cams' / f'{ref:08d}_cam.txt')
            with Image.open(args.input / scan / 'images' / f'{ref:08d}.jpg') as img:
                if img.mode != 'RGB' or img.size != (640, 512):
                    raise ValueError((scan, ref))
        print('Verified checkpoint and input views:', len(pairs))
        return
    if not args.score_only:
        infer(args, setup, pairs)
    subprocess.run(benchmark + ['score', '--patchmatch-output', str(args.output), '--mask', args.mask],
                   check=True, cwd=ROOT)
    table = out / ('results_patchmatch_' + args.mask) / 'depth_main_table.csv'
    with table.open(encoding='utf-8-sig') as f:
        result = next(r for r in csv.DictReader(f) if r['model'] == args.model)
    for region in ('full', 'occlusion', 'joint'):
        if result[region+'_paired_pixels'] != result[region+'_gt_pixels']:
            raise ValueError('Incomplete prediction coverage: ' + region)
        print(f"{region}: {float(result[region+'_mae_mm']):.3f} mm")


if __name__ == '__main__':
    main()
