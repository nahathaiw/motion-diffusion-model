"""
Analytic joints -> SMPL pose (no optimization).

Replaces the SMPLify-3D fit for the streaming converter. Given the 22 body joints MDM / DiP
produce, it recovers SMPL's axis-angle pose by walking down the kinematic tree and, for each
joint, taking the smallest rotation that turns its rest-pose bone onto the observed bone
direction (swing only: bone twist is not observable from joint positions, so it stays 0).
The root orientation comes from a Kabsch (SVD) fit of the pelvis / hips / spine vectors.
A few matrix ops per frame instead of ~100 LBFGS iterations, and it works on a whole
(T, 22, 3) array at once.

Conventions: SMPL forward kinematics, G_j = G_parent @ R_j, and the bone from joint j to
its child c is  J_c - J_j = G_j @ (Jrest_c - Jrest_j).

Leaf joints (feet, head, wrists) get identity: their orientation isn't determined by the
22 joint positions.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# SMPL body joints 0..21 (pelvis, L/R hip, spine1, L/R knee, spine2, L/R ankle, spine3, L/R foot,
# neck, L/R collar, head, L/R shoulder, L/R elbow, L/R wrist)
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# bone that defines each joint's rotation (None = leaf, or the root which is fit separately)
MAIN_CHILD = {1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15,
              13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21}
_ROOT_VECS = [1, 2, 3, 6, 9]     # joints whose offset from the pelvis fixes the root orientation


def smpl_rest_joints(smpl_model, betas=None):
    """(22, 3) rest-pose joint positions of an smplx SMPL model for the given betas (default 0)."""
    import torch
    with torch.no_grad():
        v = smpl_model.v_template
        if betas is not None:
            b = torch.as_tensor(betas, dtype=v.dtype, device=v.device).reshape(-1)
            v = v + torch.einsum('l,vcl->vc', b, smpl_model.shapedirs[:, :, :b.numel()])
        j = smpl_model.J_regressor @ v
    return j[:22].cpu().numpy().astype(np.float64)


def _min_rotation(a, b):
    """Smallest rotation matrices taking unit vector a (3,) -> each unit vector in b (T, 3)."""
    a = a / np.linalg.norm(a)
    axis = np.cross(np.broadcast_to(a, b.shape), b)
    sin = np.linalg.norm(axis, axis=-1)
    cos = b @ a
    angle = np.arctan2(sin, cos)
    unit = axis / np.maximum(sin, 1e-9)[:, None]
    return Rotation.from_rotvec(unit * angle[:, None]).as_matrix()


def joints_to_smpl_pose(joints, rest):
    """joints (T, 22, 3), rest (22, 3) -> (global_orient (T, 3), body_pose (T, 69)) axis-angle."""
    local, _ = _ik(joints, rest)
    T = local.shape[0]
    aa = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(T, 22, 3)
    body_pose = np.concatenate([aa[:, 1:].reshape(T, 63), np.zeros((T, 6))], axis=1)  # + 2 hand joints
    return aa[:, 0].astype(np.float32), body_pose.astype(np.float32)


def _ik(joints, rest):
    """Local and global rotation matrices, each (T, 22, 3, 3)."""
    joints = np.asarray(joints, dtype=np.float64)
    T = joints.shape[0]
    rv = rest[_ROOT_VECS] - rest[0]                                   # (5, 3)
    ov = joints[:, _ROOT_VECS] - joints[:, :1]                        # (T, 5, 3)
    H = np.einsum('ki,tkj->tij', rv, ov)                              # sum_k rv_k ov_k^T
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.transpose(0, 2, 1) @ U.transpose(0, 2, 1)))
    D = np.zeros((T, 3, 3)); D[:, 0, 0] = D[:, 1, 1] = 1; D[:, 2, 2] = d
    G = np.zeros((T, 22, 3, 3))
    local = np.tile(np.eye(3), (T, 22, 1, 1))
    G[:, 0] = local[:, 0] = Vt.transpose(0, 2, 1) @ D @ U.transpose(0, 2, 1)

    for j in range(1, 22):
        Gp = G[:, PARENTS[j]]
        c = MAIN_CHILD.get(j)
        if c is not None:
            bone = joints[:, c] - joints[:, j]
            d_loc = np.einsum('tji,tj->ti', Gp, bone)                 # G_parent^T @ bone
            d_loc /= np.maximum(np.linalg.norm(d_loc, axis=-1, keepdims=True), 1e-9)
            local[:, j] = _min_rotation(rest[c] - rest[j], d_loc)
        G[:, j] = Gp @ local[:, j]

    return local, G


def fit_betas_from_bones(smpl_model, joints_frame, reg=1e-2):
    """SMPL shape (10 betas) whose rest skeleton has the same bone lengths as one observed pose.
    Bone lengths don't depend on pose, so one frame is enough; rest joints are linear in betas
    (J = J_regressor @ (v_template + shapedirs @ betas)), so this is a tiny 10-parameter
    least-squares problem (a few ms), run once per clip instead of SMPLify's per-frame fit."""
    import torch
    from scipy.optimize import least_squares
    with torch.no_grad():
        n = smpl_model.shapedirs.shape[-1]
        J0 = (smpl_model.J_regressor @ smpl_model.v_template)[:22].cpu().numpy().astype(np.float64)
        B = torch.einsum('jv,vcl->jcl', smpl_model.J_regressor, smpl_model.shapedirs)[:22].cpu().numpy().astype(np.float64)
    child = np.arange(1, 22)
    parent = np.array(PARENTS[1:])
    obs = np.linalg.norm(joints_frame[child] - joints_frame[parent], axis=-1)

    def resid(b):
        J = J0 + B @ b
        return np.concatenate([np.linalg.norm(J[child] - J[parent], axis=-1) - obs, np.sqrt(reg) * b])

    return least_squares(resid, np.zeros(n)).x.astype(np.float32)[:10]


def fit_betas(smpl_model, joints, n_frames=6, reg=1e-3):
    """SMPL shape (10 betas) that lets the IK + forward kinematics reproduce the observed joints best.
    joints: (T, 22, 3); up to n_frames evenly spread frames are used (the first chunk when streaming).
    Rest joints are linear in betas, and each residual evaluation is a few numpy ops on a handful of
    frames, so this one-time 10-parameter least-squares takes well under a second -- it replaces the
    per-frame shape optimization in SMPLify."""
    import torch
    from scipy.optimize import least_squares
    joints = np.asarray(joints, dtype=np.float64)
    pick = joints[np.linspace(0, len(joints) - 1, min(n_frames, len(joints))).astype(int)]
    with torch.no_grad():
        n = min(10, smpl_model.shapedirs.shape[-1])
        J0 = (smpl_model.J_regressor @ smpl_model.v_template)[:22].cpu().numpy().astype(np.float64)
        B = torch.einsum('jv,vcl->jcl', smpl_model.J_regressor, smpl_model.shapedirs[:, :, :n])[:22].cpu().numpy().astype(np.float64)
    target = pick - pick[:, :1]

    def resid(b):
        rest = J0 + B @ b
        _, G = _ik(pick, rest)
        pos = np.zeros_like(pick)
        for j in range(1, 22):
            p = PARENTS[j]
            pos[:, j] = pos[:, p] + np.einsum('tij,j->ti', G[:, p], rest[j] - rest[p])
        return np.concatenate([(pos - target).ravel(), np.sqrt(reg) * b])

    return least_squares(resid, np.zeros(n), diff_step=1e-3).x.astype(np.float32)
