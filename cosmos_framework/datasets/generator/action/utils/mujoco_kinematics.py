# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""MuJoCo arm kinematics without a simulator or rendering dependency."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.optimize import lsq_linear

# Damped least-squares IK defaults, inherited from the YAM serving solver. FK is exact -- one
# mj_forward call -- so none of these apply to it.
#
# Convergence is checked in task space, not on the joint step: a nearly-zero joint step
# also happens at a singularity or a joint limit, where the pose error is still large.
#
# The tolerance doubles as a DEAD-BAND: `solve()` returns its seed unchanged when already
# within tolerance and `solve_trajectory` seeds from the previous solution, so a commanded
# step under it yields the previous joints EXACTLY. It must therefore stay under the
# policy's own per-step motion. At 1e-3, 59.8% of one checkpoint's steps came back as
# bit-identical zeros and the arm froze; at 1e-4, none. 1e-4 also matches i2rt's solver.
# Holding rot_tol at the same figure costs 0.1 iterations on average over 300 real targets
# and changes nothing else (300/300 converged either way).
_DEFAULT_POS_TOL = 1e-4  # m
_DEFAULT_ROT_TOL = 1e-4  # rad
_DEFAULT_MAX_ITERS = 100
# Damping trades accuracy for conditioning near singularities. Large enough that the
# YAM's wrist-alignment singularity yields a bounded step rather than a joint blow-up.
_DEFAULT_DAMPING = 1e-3
# Cap on the per-iteration joint step, so a large initial error cannot take the solver
# across a joint's range in one jump and land it on a different branch.
_MAX_JOINT_STEP = 0.2  # rad


@dataclass(frozen=True)
class IKResult:
    """One arm's IK solution and how well it actually hit the target."""

    qpos: np.ndarray  # [J] joint angles, clamped to the model's joint ranges
    converged: bool
    pos_error: float  # m
    rot_error: float  # rad
    iterations: int


def _rotation_log(rotation: np.ndarray) -> np.ndarray:
    """Log map of a rotation matrix -> rotation vector [3] (axis * angle)."""
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    cos_theta = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    # Float32 pose matrices can round their trace to 3 while their skew part still
    # represents a rotation above rot_tol. arccos would report zero and falsely
    # accept the IK seed. atan2 retains the first-order small-angle information.
    theta = float(np.arctan2(np.linalg.norm(skew) / 2.0, cos_theta))
    if theta < 1e-9:
        return np.zeros(3)
    if theta > np.pi - 1e-6:
        # Near pi the skew part vanishes, so the axis has to come from the symmetric part:
        # (R - cos(theta) I) / (1 - cos(theta)) == outer(axis, axis) there. The diagonal
        # gives each |axis_i|, but the SIGNS ONLY LIVE IN THE OFF-DIAGONALS -- taking a
        # square root per component would force every entry nonnegative and silently
        # return a different rotation (a pi turn about (1,-1,0) would come back as
        # (1,1,0)). So read the row of the largest component, which fixes the relative
        # signs, and normalize.
        outer = (rotation - cos_theta * np.eye(3)) / (1.0 - cos_theta)
        dominant = int(np.argmax(np.diag(outer)))
        axis = outer[dominant] / np.sqrt(max(outer[dominant, dominant], 1e-12))
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        # Only the GLOBAL sign is genuinely ambiguous at exactly pi. Just below pi the
        # skew part is small but still signed, so use it to stay continuous with the
        # branch below; at exactly pi it is zero and either sign is the same rotation.
        if float(axis @ skew) < 0.0:
            axis = -axis
        return axis * theta
    return skew * (theta / (2.0 * np.sin(theta)))


class MujocoArmKinematics:
    """Fixed-base arm FK/IK, shared by YAM training and policy-side pose decoding."""

    def __init__(self, model: Any, *, ee_site: str, joint_names: tuple[str, ...], base_body: str) -> None:
        import mujoco

        self.model: Any = model
        self.arm_joint_count: int = len(joint_names)
        self.data: Any = mujoco.MjData(self.model)
        self.ee_site: str = ee_site
        self.ee_site_id: int = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site)
        if self.ee_site_id < 0:
            raise RuntimeError(f"MJCF is missing site {ee_site!r}.")

        qpos_addr: list[int] = []
        for joint_name in joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                raise RuntimeError(f"MJCF is missing joint {joint_name!r}.")
            qpos_addr.append(int(self.model.jnt_qposadr[joint_id]))
        self.arm_qpos_addr: np.ndarray = np.asarray(qpos_addr, dtype=np.int64)  # [J]

        # The single-arm model's base body. FK reports poses in world; the action is in
        # the arm base frame. The base is static, so resolve the transform once.
        base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, base_body)
        if base_id < 0:
            raise RuntimeError(f"MJCF is missing body {base_body!r}.")
        self._base_body_id = int(base_id)

        self.data.qpos[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        base_world = np.eye(4)
        base_world[:3, 3] = self.data.xpos[self._base_body_id]
        base_world[:3, :3] = self.data.xmat[self._base_body_id].reshape(3, 3)
        self._base_world = base_world  # [4,4] arm-base -> world
        self._world_base = np.linalg.inv(base_world)  # [4,4] world -> arm-base

        # Arm joint ids, resolved once: ``MujocoArmKinematics`` stores qpos addresses, while
        # joint limits are indexed by joint id and the Jacobian by DOF address.
        jnt_ids = [int(np.argmax(self.model.jnt_qposadr == addr)) for addr in self.arm_qpos_addr]
        self._arm_dof_addr = self.model.jnt_dofadr[jnt_ids]  # [J], columns of mj_jacSite

        # Joint limits, so a solution is never returned outside the arm's real range.
        limited = self.model.jnt_limited[jnt_ids].astype(bool)  # [J]
        ranges = self.model.jnt_range[jnt_ids]  # [J,2]
        self._q_lower = np.where(limited, ranges[:, 0], -np.inf).astype(np.float64)
        self._q_upper = np.where(limited, ranges[:, 1], np.inf).astype(np.float64)

        # Scratch buffers for mj_jacSite, reused across the many solves in a chunk.
        self._jac_pos = np.zeros((3, self.model.nv))
        self._jac_rot = np.zeros((3, self.model.nv))

    def ee_site_poses(self, arm_joints: torch.Tensor | np.ndarray) -> np.ndarray:  # [T,J] -> [T,4,4]
        """Run MuJoCo FK for one arm's joints and return the configured site poses."""
        import mujoco

        arm_q = (
            arm_joints.detach().cpu().numpy().astype(np.float32)
            if isinstance(arm_joints, torch.Tensor)
            else np.asarray(arm_joints, dtype=np.float32)
        )  # [T,J]
        if arm_q.ndim != 2 or arm_q.shape[-1] != self.arm_joint_count:
            raise ValueError(f"Arm FK expects [T,{self.arm_joint_count}] arm joints, got {tuple(arm_q.shape)}.")

        poses = np.tile(np.eye(4, dtype=np.float32), (len(arm_q), 1, 1))  # [T,4,4]
        for t, q in enumerate(arm_q):
            self.data.qpos[:] = 0.0  # [nq]
            self.data.qpos[self.arm_qpos_addr] = q  # [J]
            mujoco.mj_forward(self.model, self.data)
            poses[t, :3, 3] = self.data.site_xpos[self.ee_site_id]  # [3]
            poses[t, :3, :3] = self.data.site_xmat[self.ee_site_id].reshape(3, 3)  # [3,3]
        return poses

    @property
    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lower, upper)`` joint ranges, ``[J]`` each. Unlimited joints are +-inf."""
        return self._q_lower.copy(), self._q_upper.copy()

    def fk(self, arm_joints: np.ndarray) -> np.ndarray:
        """One arm's joints -> ``EE site`` pose ``[4,4]`` in the arm base frame.

        ``ee_site_poses`` returns world poses. The dataset only ever uses
        a single-arm model whose base sits at the world origin, so the two coincide
        there; this rebases explicitly so the module does not silently depend on that.
        """
        pose_world = self.ee_site_poses(np.asarray(arm_joints, dtype=np.float32).reshape(1, self.arm_joint_count))[0]
        return self._world_base @ pose_world

    def solve(
        self,
        target_pose: np.ndarray,  # [4,4] EE site in the arm base frame
        q_init: np.ndarray,  # [J] warm start, normally the measured joints
        *,
        pos_tol: float = _DEFAULT_POS_TOL,
        rot_tol: float = _DEFAULT_ROT_TOL,
        max_iters: int = _DEFAULT_MAX_ITERS,
        damping: float = _DEFAULT_DAMPING,
    ) -> IKResult:
        """Solve for the joints that put the EE site at ``target_pose``.

        Returns the best iterate found. A non-converged result is still the closest
        reachable pose the solver reached, which for an unreachable target is the
        useful thing to command -- callers decide whether to trust it by checking
        ``converged`` and the two error terms.

        ``max_iters`` bounds EVALUATIONS, not applied steps, and the result is always
        an iterate whose error was actually measured -- so ``pos_error``/``rot_error``
        never describe a pose the solver only predicted. The consequence is that
        ``max_iters=1`` returns the seed: it evaluates, steps, and stops before
        measuring the step. Anything from 2 up behaves as expected, and the default
        of 100 is far above the 3 or so this needs when warm-started.
        """
        import mujoco

        target = np.asarray(target_pose, dtype=np.float64).reshape(4, 4)
        target_world = self._base_world @ target
        target_pos = target_world[:3, 3]
        target_rot = target_world[:3, :3]

        q = np.clip(np.asarray(q_init, dtype=np.float64).reshape(self.arm_joint_count), self._q_lower, self._q_upper)

        jac_pos, jac_rot, dof_addr = self._jac_pos, self._jac_rot, self._arm_dof_addr
        best = None
        iterations = 0
        for iterations in range(1, max_iters + 1):
            self.data.qpos[:] = 0.0
            self.data.qpos[self.arm_qpos_addr] = q
            mujoco.mj_forward(self.model, self.data)

            cur_pos = self.data.site_xpos[self.ee_site_id].copy()
            cur_rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

            err_pos = target_pos - cur_pos
            err_rot = _rotation_log(cur_rot.T @ target_rot)
            err_rot = cur_rot @ err_rot  # body-frame residual -> world, to match the Jacobian

            pos_error = float(np.linalg.norm(err_pos))
            rot_error = float(np.linalg.norm(err_rot))
            if best is None or (pos_error + rot_error) < (best[1] + best[2]):
                best = (q.copy(), pos_error, rot_error)
            if pos_error < pos_tol and rot_error < rot_tol:
                return IKResult(q.copy(), True, pos_error, rot_error, iterations)

            mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, self.ee_site_id)
            jac = np.vstack([jac_pos[:, dof_addr], jac_rot[:, dof_addr]])  # [6,J]
            err = np.concatenate([err_pos, err_rot])  # [6]

            # Damped least squares: (J^T J + lambda^2 I)^-1 J^T e, in the joint-space form.
            dq = np.linalg.solve(jac.T @ jac + (damping**2) * np.eye(self.arm_joint_count), jac.T @ err)
            step = float(np.max(np.abs(dq)))
            if step > _MAX_JOINT_STEP:
                dq *= _MAX_JOINT_STEP / step
            if np.any(q + dq < self._q_lower) or np.any(q + dq > self._q_upper):
                # Clipping a coupled, unconstrained step can repeatedly discard one
                # joint's contribution while the others stall at a nonzero error.
                # Solve the same damped linear problem with feasible step bounds.
                dq = lsq_linear(
                    np.vstack([jac, damping * np.eye(self.arm_joint_count)]),
                    np.concatenate([err, np.zeros(self.arm_joint_count)]),
                    bounds=(
                        np.maximum(self._q_lower - q, -_MAX_JOINT_STEP),
                        np.minimum(self._q_upper - q, _MAX_JOINT_STEP),
                    ),
                    method="bvls",
                    tol=1e-12,
                    max_iter=20,
                ).x
            q = np.clip(q + dq, self._q_lower, self._q_upper)

        assert best is not None
        q_best, pos_error, rot_error = best
        return IKResult(q_best, pos_error < pos_tol and rot_error < rot_tol, pos_error, rot_error, iterations)

    def solve_trajectory(
        self,
        target_poses: np.ndarray,  # [T,4,4] in the arm base frame
        q_init: np.ndarray,  # [J] measured joints at the start of the chunk
        **kwargs,
    ) -> tuple[np.ndarray, list[IKResult]]:
        """Solve a chunk of targets, each warm-started from the previous solution.

        Chaining the seed is what keeps the chunk on one IK branch: solving each target
        independently from the measured joints lets neighbouring targets land in
        different elbow/wrist configurations, which is a discontinuity the arm would
        try to track as a jump.
        """
        poses = np.asarray(target_poses, dtype=np.float64).reshape(-1, 4, 4)
        q = np.asarray(q_init, dtype=np.float64).reshape(self.arm_joint_count)
        solutions = np.empty((len(poses), self.arm_joint_count), dtype=np.float32)
        results: list[IKResult] = []
        for t, pose in enumerate(poses):
            result = self.solve(pose, q, **kwargs)
            solutions[t] = result.qpos
            results.append(result)
            q = result.qpos
        return solutions, results
