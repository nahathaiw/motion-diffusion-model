#!/usr/bin/env python3
"""
Streaming coordinate converter (--frame-pipeline mode of run_text2hugs.py).

Per-frame version of extract_smpl_params.py (SMPLify-3D fit) followed by
rotate_hugs_motion_v2.py (Y-up -> Z-up), fused into one long-lived process so
a frame goes MDM joints -> SMPL params -> rotated SMPL params with no process
start-up or file in between:

    bus "mdm_joints_seq"  --pull-->  fit + rotate  --push-->  bus "smpl_motion_seq"

The process is started at t=0 (SMPL model, GMM prior and CUDA context are set
up while STT/LLM/MDM are still working) and then blocks on the first item.

Stream format (both directions; see generate.py::_emit_frames_to_bus):
  item 0   header : n_frames, root_traj (T,3) [in] / transl_mean (3,) [out], text
  item 1.. frames : idx, joints (22,3) [in] / global_orient, body_pose, transl, betas [out]
  then end-of-stream

Frames are fit in windows of --window frames (one batched SMPLify call per
window; --window 1 = strictly per-frame). A batch-1 SMPLify call costs about as
much wall time as a batch-8 one (it is GPU-launch-bound, ~4-5 s either way), so
a window gives up to ~W times the throughput at the price of W frames of latency.
The first window is fit from the SMPL mean pose with the full --num_iters and
also optimizes the shape (betas). Every later window is warm-started from the
previous window's last pose, keeps those betas fixed (SMPLify3D's seq_ind > 0
path) and uses --warm_iters (SMPLify3D's cost grows ~quadratically with iterations; at
W=16, 16 warm iterations reach the same per-frame loss as 30 or 150, 8 is ~35% worse, 5 is unusable). The warm start doubles as temporal smoothness.

The rotation / centering / ground-snap is the *same code* as the batch
pipeline (rotate_hugs_motion_v2.rotate_motion). Centering and ground snap are
trajectory-level statistics, so they are derived once from the header's
root_traj and applied to every frame as a constant offset -- identical to
what the batch rotate step does on the whole clip.

Must be run from the motion-diffusion-model repo root (relative model paths).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import io
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visualize.joints2smpl.src import config
from visualize.joints2smpl.src.smplify import SMPLify3D
import smplx
import h5py


def run_ik(args, bus, bkw, phases, smplmodel, rotate_motion, rot_kw, offset, pack, n_frames):
    """Analytic IK, one frame at a time. The first --ik-beta-frames frames are buffered so the SMPL
    shape can be fit once (a DiP chunk arrives all at once, so this adds no waiting); every frame
    after that is converted and pushed the moment it arrives."""
    from sample.analytic_ik import joints_to_smpl_pose, smpl_rest_joints, fit_betas
    log, rest, betas = [], None, None
    pending = []                       # [(idx, joints, pull epoch)] waiting for the shape fit
    eos = False

    def convert(idx, joints, in_epoch):
        t0 = time.perf_counter()
        with phases.phase('compute'):
            go, bp = joints_to_smpl_pose(joints[None], rest)
            out = rotate_motion(dict(global_orient=go, body_pose=bp, transl=joints[0:1], betas=betas),
                                **rot_kw, center=False, tx=0, ty=0, tz=0, ground=None)
            out['transl'] = out['transl'] + offset
        fit_s = time.perf_counter() - t0
        with phases.phase('write'):
            bus.seq_push(args.bus_run_id, args.out_stage,
                         pack(idx=np.int64(idx), global_orient=out['global_orient'][0],
                              body_pose=out['body_pose'][0], transl=out['transl'][0], betas=out['betas']), **bkw)
        log.append(dict(idx=idx, in_epoch=in_epoch, out_epoch=time.time(), fit_s=round(fit_s, 5), window=1))

    while not eos:
        with phases.phase('read'):
            raw = bus.seq_pull(args.bus_run_id, args.in_stage, timeout=args.bus_timeout, **bkw)
        if raw is None:
            eos = True
        else:
            item = np.load(io.BytesIO(raw))
            pending.append((int(item['idx']), item['joints'].astype(np.float32), time.time()))
        if rest is None and (len(pending) >= min(args.ik_beta_frames, n_frames) or (eos and pending)):
            with phases.phase('compute'):
                betas = fit_betas(smplmodel, np.stack([p[1] for p in pending]))
                rest = smpl_rest_joints(smplmodel, betas)
        if rest is not None:
            for idx, joints, in_epoch in pending:
                convert(idx, joints, in_epoch)
            pending = []
    print(f"IK: converted {len(log)}/{n_frames} frames -> bus stage {args.out_stage}")
    if args.frame_log_out:
        Path(args.frame_log_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.frame_log_out).write_text(json.dumps(log))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bus-run-id', required=True)
    p.add_argument('--in-stage', required=True, help='bus stream with MDM joint frames')
    p.add_argument('--out-stage', required=True, help='bus stream to push rotated SMPL frames to')
    p.add_argument('--bus-host', default='127.0.0.1')
    p.add_argument('--bus-port', type=int, default=9977)
    p.add_argument('--bus-timeout', type=float, default=600.0)
    p.add_argument('--pipeline-bus-path', required=True,
                   help='Directory with pipeline_bus.py, pipeline_profiling.py, rotate_hugs_motion_v2.py')
    p.add_argument('--device_id', type=int, default=0)
    p.add_argument('--num_iters', type=int, default=150, help='SMPLify iterations for frame 0 (cold start)')
    p.add_argument('--warm_iters', type=int, default=16, help='SMPLify iterations for warm-started windows (all but the first)')
    p.add_argument('--method', choices=['smplify', 'ik'], default='smplify',
                   help="'ik': analytic joints->SMPL (sample/analytic_ik.py), no optimization, strictly per-frame; "
                        "shape betas are fit once from the first --ik-beta-frames frames. 'smplify': windowed SMPLify-3D.")
    p.add_argument('--ik-beta-frames', type=int, default=40,
                   help="--method ik: frames buffered at the start to fit the SMPL shape (DiP's first chunk = 40)")
    p.add_argument('--window', type=int, default=16, help='frames fit per batched SMPLify call (1 = per-frame)')
    p.add_argument('--rx', type=float, default=90.0)
    p.add_argument('--ry', type=float, default=0.0)
    p.add_argument('--rz', type=float, default=180.0)
    p.add_argument('--center', action='store_true')
    p.add_argument('--tx', type=float, default=0.0)
    p.add_argument('--ty', type=float, default=0.0)
    p.add_argument('--tz', type=float, default=0.0)
    p.add_argument('--ground', type=float, default=None)
    p.add_argument('--phase-timing-out', type=Path, default=None)
    p.add_argument('--frame-log-out', type=Path, default=None,
                   help='Write per-frame {idx, in_epoch, out_epoch, fit_s, loss} JSON here')
    args = p.parse_args()

    sys.path.insert(0, args.pipeline_bus_path)
    import io
    import pipeline_bus as bus
    from pipeline_profiling import PhaseTimer, mark_ready, mark_started
    from rotate_hugs_motion_v2 import rotate_motion

    phases = PhaseTimer()
    bkw = dict(host=args.bus_host, port=args.bus_port)

    def pack(**arrays):
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return buf.getvalue()

    # ---- init: everything that doesn't depend on the clip ----
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    W = max(1, args.window)
    smplmodel = smplx.create(config.SMPL_MODEL_DIR, model_type="smpl", gender="neutral",
                             ext="pkl", batch_size=W).to(device)
    mean = h5py.File(config.SMPL_MEAN_FILE, 'r')
    mean_pose = torch.from_numpy(mean['pose'][:]).unsqueeze(0).float().to(device)    # (1, 72)
    mean_shape = torch.from_numpy(mean['shape'][:]).unsqueeze(0).float().to(device)  # (1, 10)
    cam_zero = torch.zeros(1, 3, device=device)
    confidence = torch.ones(22, device=device)
    smplify = None if args.method == 'ik' else SMPLify3D(
        smplxmodel=smplmodel, batch_size=W, joints_category="AMASS", num_iters=args.num_iters, device=device)
    mark_ready()

    # ---- header ----
    raw = bus.seq_pull(args.bus_run_id, args.in_stage, timeout=args.bus_timeout, **bkw)
    if raw is None:
        raise SystemExit("input stream ended before its header")
    mark_started()
    hdr = np.load(io.BytesIO(raw), allow_pickle=True)
    n_frames = int(hdr['n_frames'])
    root_traj = hdr['root_traj'].astype(np.float32)

    # Trajectory-level centering / ground snap, via the batch code on the root path only:
    # offset = (what rotate_motion gives for the whole clip) - (plain rotation of the clip).
    rot_kw = dict(rx=args.rx, ry=args.ry, rz=args.rz)
    dummy = dict(global_orient=np.zeros((n_frames, 3), np.float32),
                 body_pose=np.zeros((n_frames, 69), np.float32),
                 transl=root_traj, betas=np.zeros(10, np.float32))
    full = rotate_motion(dummy, **rot_kw, center=args.center, tx=args.tx, ty=args.ty, tz=args.tz,
                         ground=args.ground)['transl']
    plain = rotate_motion(dummy, **rot_kw, center=False, tx=0, ty=0, tz=0, ground=None)['transl']
    offset = (full - plain)[0]
    assert np.allclose(full - plain, offset, atol=1e-4), "centering/ground offset is not constant"
    bus.seq_push(args.bus_run_id, args.out_stage,
                 pack(n_frames=np.int64(n_frames), transl_mean=full.mean(axis=0).astype(np.float32),
                      text=hdr['text']), **bkw)

    if args.method == 'ik':
        run_ik(args, bus, bkw, phases, smplmodel, rotate_motion, rot_kw, offset, pack, n_frames)
        bus.seq_end(args.bus_run_id, args.out_stage, **bkw)
        if args.phase_timing_out:
            phases.save(args.phase_timing_out)
        return

    # ---- frames, W at a time ----
    prev_pose, prev_shape = mean_pose, mean_shape     # warm start, (1, 72) / (1, 10)
    log = []
    n_done = 0
    eos = False
    while not eos:
        window = []     # [(idx, joints (22,3), pull epoch)]
        with phases.phase('read'):
            while len(window) < W:
                raw = bus.seq_pull(args.bus_run_id, args.in_stage, timeout=args.bus_timeout, **bkw)
                if raw is None:
                    eos = True
                    break
                item = np.load(io.BytesIO(raw))
                window.append((int(item['idx']), item['joints'].astype(np.float32), time.time()))
        if not window:
            break
        n = len(window)

        t0 = time.perf_counter()
        with phases.phase('compute'):
            first = (n_done == 0)
            smplify.num_iters = args.num_iters if first else args.warm_iters
            # pad a short final window by repeating its last frame (the model has fixed batch size W)
            joints = np.stack([w[1] for w in window] + [window[-1][1]] * (W - n))
            kp = torch.from_numpy(joints).to(device)
            _, _, pose, betas, _, fit_loss = smplify(
                prev_pose.expand(W, -1).contiguous(), prev_shape.expand(W, -1).contiguous(), cam_zero,
                kp, conf_3d=confidence, seq_ind=0 if first else 1)
            pose = pose.detach()
            pose_np = pose.cpu().numpy()[:n]
            if first:
                prev_shape = betas.detach()[:1]       # same choice as extract_smpl_params.py: betas[0]
            prev_pose = pose[n - 1:n]
            betas_np = prev_shape[0].cpu().numpy()[:10].astype(np.float32)
            frames = dict(global_orient=pose_np[:, :3].astype(np.float32),
                          body_pose=pose_np[:, 3:].astype(np.float32),
                          transl=joints[:n, 0, :],
                          betas=betas_np)
            out = rotate_motion(frames, **rot_kw, center=False, tx=0, ty=0, tz=0, ground=None)
            out['transl'] = out['transl'] + offset
        fit_s = time.perf_counter() - t0

        with phases.phase('write'):
            for k, (idx, _, in_epoch) in enumerate(window):
                bus.seq_push(args.bus_run_id, args.out_stage,
                             pack(idx=np.int64(idx), global_orient=out['global_orient'][k],
                                  body_pose=out['body_pose'][k], transl=out['transl'][k],
                                  betas=out['betas']), **bkw)
                log.append(dict(idx=idx, in_epoch=in_epoch, out_epoch=time.time(),
                                fit_s=round(fit_s, 4), window=n, loss=float(fit_loss.mean())))
        n_done += n

    bus.seq_end(args.bus_run_id, args.out_stage, **bkw)
    print(f"Converted {n_done}/{n_frames} frames -> bus stage {args.out_stage}")
    if args.phase_timing_out:
        phases.save(args.phase_timing_out)
    if args.frame_log_out:
        Path(args.frame_log_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.frame_log_out).write_text(json.dumps(log))


if __name__ == '__main__':
    main()
