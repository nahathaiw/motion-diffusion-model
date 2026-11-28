#!/usr/bin/env python3
"""
Extract SMPL parameters from MDM motion results.npy and save as HUGS-compatible npz.

Fits SMPL pose parameters to the joint XYZ positions via SMPLify-3D.
Runs on GPU if available (fast, ~10-30s); falls back to CPU (slow, ~5min).

Must be run from the motion-diffusion-model repo root so that relative model paths
(./body_models/...) resolve correctly.

Usage (standalone, file-based):
    cd /path/to/motion-diffusion-model
    python sample/extract_smpl_params.py \
        --motion_data save/.../results.npy \
        --output     save/.../hugs_smpl_original.npz

Usage (pipeline-bus mode, used by run_text2hugs.py by default): pass
--bus-pull/--bus-push/--bus-run-id/--pipeline-bus-path instead of
--motion_data/--output to read results.npy from and write the extracted npz
to the pipeline bus (scripts/gst_stream_server.py in the main pipeline repo)
instead of disk. --pipeline-bus-path is required for bus mode since
pipeline_bus.py lives in that other repo, not here. --motion_data/--output
still work standalone and can be combined with --bus-push (--archive) to
also keep the conventional on-disk copy.
"""

import io
import os
import sys
import numpy as np
import torch
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visualize.joints2smpl.src import config
from visualize.joints2smpl.src.smplify import SMPLify3D
import smplx
import h5py


def compute_smpl_params(results: dict, device_id=0, cuda=True, num_iters=150) -> dict:
    """Pure compute: fit SMPL pose parameters to MDM's joint XYZ positions via
    SMPLify-3D. Takes an already-loaded MDM `results` dict (results['motion'],
    results['lengths']), returns a dict of output arrays -- no path/file I/O
    here, so this is reusable from both file-based and bus-based main()."""
    motion = results['motion']           # (num_samples, 22, 3, nframes)
    length = int(results['lengths'][0])
    print(f"Motion shape: {motion.shape}  |  valid frames: {length}")

    joints = motion[0].transpose(2, 0, 1)[:length]   # (T, 22, 3)
    nframes = joints.shape[0]

    device = torch.device(f"cuda:{device_id}" if cuda and torch.cuda.is_available() else "cpu")
    print(f"Fitting SMPL ({nframes} frames, {num_iters} iters) on {device}")

    smplmodel = smplx.create(
        config.SMPL_MODEL_DIR,
        model_type="smpl", gender="neutral", ext="pkl",
        batch_size=nframes,
    ).to(device)

    file = h5py.File(config.SMPL_MEAN_FILE, 'r')
    init_pose  = torch.from_numpy(file['pose'][:]).unsqueeze(0).repeat(nframes, 1).float().to(device)
    init_shape = torch.from_numpy(file['shape'][:]).unsqueeze(0).repeat(nframes, 1).float().to(device)
    cam_zero   = torch.Tensor([0.0, 0.0, 0.0]).unsqueeze(0).to(device)

    smplify = SMPLify3D(
        smplxmodel=smplmodel,
        batch_size=nframes,
        joints_category="AMASS",
        num_iters=num_iters,
        device=device,
    )

    keypoints_3d = torch.tensor(joints, dtype=torch.float32).to(device)
    confidence   = torch.ones(22).to(device)

    _, _, new_opt_pose, new_opt_betas, _, _ = smplify(
        init_pose.detach(),
        init_shape.detach(),
        cam_zero.detach(),
        keypoints_3d,
        conf_3d=confidence,
    )

    poses = new_opt_pose.detach().cpu().numpy()
    betas = new_opt_betas[0].detach().cpu().numpy()[:10]

    global_orient = poses[:, :3].astype(np.float32)
    body_pose     = poses[:, 3:].astype(np.float32)
    transl        = joints[:, 0, :].astype(np.float32)

    print(f"\nSMPL parameters extracted:")
    print(f"  global_orient : {global_orient.shape}")
    print(f"  body_pose     : {body_pose.shape}")
    print(f"  transl        : {transl.shape}")
    print(f"  betas         : {betas.shape}")

    return dict(global_orient=global_orient, body_pose=body_pose, transl=transl, betas=betas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--motion_data', '-m', default=None)
    parser.add_argument('--output', '-o', default=None)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--num_iters', type=int, default=150,
                        help='SMPLify-3D iterations (default: 150; use 50 for faster/slightly rougher fit)')
    parser.add_argument('--bus-pull', default=None, metavar='STAGE',
                        help='Pull results.npy from the pipeline bus (stage name) instead of --motion_data')
    parser.add_argument('--bus-push', default=None, metavar='STAGE',
                        help='Push the extracted npz onto the pipeline bus (stage name) instead of/in addition to --output')
    parser.add_argument('--bus-run-id', default=None)
    parser.add_argument('--bus-host', default='127.0.0.1')
    parser.add_argument('--bus-port', type=int, default=9977)
    parser.add_argument('--bus-timeout', type=float, default=120.0)
    parser.add_argument('--pipeline-bus-path', default=None,
                        help='Directory containing pipeline_bus.py (lives in the main pipeline repo, not here)')
    parser.add_argument('--phase-timing-out', default=None, type=Path,
                        help='Write read/compute/write phase timings (JSON) to this path')
    args = parser.parse_args()

    if not args.bus_pull and not args.motion_data:
        parser.error('one of --motion_data or --bus-pull is required')

    bus = phases = None
    if args.pipeline_bus_path and args.pipeline_bus_path not in sys.path:
        sys.path.insert(0, args.pipeline_bus_path)

    if args.bus_pull or args.bus_push:
        if not args.pipeline_bus_path:
            parser.error('--pipeline-bus-path is required with --bus-pull/--bus-push')
        import pipeline_bus as bus

    if args.phase_timing_out:
        if not args.pipeline_bus_path:
            # PhaseTimer lives alongside pipeline_bus.py in the main repo.
            parser.error('--phase-timing-out requires --pipeline-bus-path (for pipeline_profiling.py)')
        from pipeline_profiling import PhaseTimer
        phases = PhaseTimer()

    import contextlib
    null_ctx = contextlib.nullcontext

    cuda = (not args.cpu) and torch.cuda.is_available()

    # Init (interpreter start, imports) done. The SMPL body model is built inside
    # compute_smpl_params because its batch size is the clip length, so that
    # setup is counted as runtime.
    _ready_file = os.environ.get('PIPELINE_READY_FILE')
    if _ready_file:
        import time as _time
        with open(_ready_file, 'w') as _f:
            _f.write(repr(_time.time()))

    with (phases.phase('read') if phases else null_ctx()):
        if args.bus_pull:
            payload = bus.pull(args.bus_run_id, args.bus_pull, timeout=args.bus_timeout,
                                host=args.bus_host, port=args.bus_port)
            results = np.load(io.BytesIO(payload), allow_pickle=True).item()
        else:
            motion_path = Path(args.motion_data)
            print(f"Loading MDM results from: {motion_path}")
            results = np.load(str(motion_path), allow_pickle=True).item()

    with (phases.phase('compute') if phases else null_ctx()):
        out = compute_smpl_params(
            results, device_id=args.device_id, cuda=cuda, num_iters=args.num_iters,
        )

    with (phases.phase('write') if phases else null_ctx()):
        if args.bus_push:
            buf = io.BytesIO()
            np.savez(buf, **out)
            bus.push(args.bus_run_id, args.bus_push, buf.getvalue(),
                     archive=bool(args.output), archive_path=args.output,
                     host=args.bus_host, port=args.bus_port)
            print(f"\n✓ Pushed extracted SMPL params to bus: run={args.bus_run_id} stage={args.bus_push}")
        elif args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(str(output_path), **out)
            print(f"\n✓ Saved to: {output_path}")
        else:
            motion_path = Path(args.motion_data)
            output_path = motion_path.parent / 'hugs_smpl_original.npz'
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(str(output_path), **out)
            print(f"\n✓ Saved to: {output_path}")

    if phases:
        phases.save(args.phase_timing_out)


if __name__ == '__main__':
    main()
