"""
graph.py - batch factor-graph optimisation over keyframe poses and marker poses.

Variables
---------
    X_k = T_W_Ck   keyframe camera poses           (6 params: rotation vector, position)
    L_m = T_W_Mm   marker poses                     (6 params) - free in 'slam' mode,
                                                     fixed in 'anchored' mode
    v_e            mean speed on keyframe edge e    (m/s, >= 0) - carries metric scale

Factors (every residual is divided by its standard deviation, so the cost is
a sum of squared Mahalanobis distances under a diagonal-Gaussian model):

    VO rotation      log( R_vo^T  R_i^T R_j )                       / sigma_vo_rot
    VO translation   R_i^T (p_j - p_i) - v_e dt_e u_e               / sigma_vo_trans
                     (low-parallax edge: u_e = 0, sigma_still -> "barely moved")
    IMU rotation     log( R_imu^T R_i^T R_j )                       / sigma_imu
    gravity          R_i^T e_z  -  g_i   (g_i: accelerometer up-vector in camera i)
    accel (speed)    (v_{e+1} - v_e) - (a_W . d) dt                 / sigma_accel_dv
                     a_W = R_j f_c - g_W: accelerometer specific force rotated to the
                     world, gravity removed, projected on the walking direction d
    speed smooth     v_e - v_{e+1}                                  / sigma_speed_smooth
    speed prior      v_e - v_nominal                                / sigma_speed_prior
    marker           Z_ki ~ T_Ck_Mm = X_k^-1 L_m
                     rot:   log( R_z^T R_pred )                     / sigma_rot
                     trans: d = t_pred - t_z, split along the viewing ray
                            (sigma = c_d * dist^2) and across it (sigma = c_l * dist)
    gauge            prior on X_0 (baseline, slam); none in anchored mode (fixed markers)
    baseline scale   v of the first moving edge = v_nominal (the usual monocular gauge:
                     without markers metric scale is unobservable; evaluation fits it
                     with a Sim(3) alignment)

Solved with scipy.optimize.least_squares (trust-region reflective, sparse
finite-difference Jacobian, Huber loss on whitened residuals), then one pass
of chi-square gating removes marker outliers and the problem is re-solved.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from . import se3
from .frontend import FrontEnd

MODES = ("baseline", "slam", "anchored")


@dataclass
class GraphResult:
    mode: str
    kf_t: np.ndarray
    poses: np.ndarray                       # (K, 4, 4) T_world_cam
    speeds: np.ndarray
    markers: dict[int, np.ndarray]          # id -> T_world_marker (estimated or fixed)
    marker_fixed: dict[int, bool]
    marker_sigma_pos: dict[int, list]
    marker_nobs: dict[int, int]
    obs_table: list[dict]                   # per marker observation residuals at the solution
    summary: dict = field(default_factory=dict)


def _R0_from_gravity(g):
    """World-from-camera rotation with world z = up, camera forward horizontal along +x."""
    if g is None or not np.all(np.isfinite(g)):
        return np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    r3 = g / np.linalg.norm(g)
    fwd = np.array([0, 0, 1.0]) - r3[2] * r3
    if np.linalg.norm(fwd) < 1e-3:
        fwd = np.array([1.0, 0, 0]) - r3[0] * r3
    r1 = fwd / np.linalg.norm(fwd)
    r2 = np.cross(r3, r1)
    return np.vstack([r1, r2, r3])


class PoseGraph:
    def __init__(self, fe: FrontEnd, cfg: dict, mode: str, fixed_markers: dict[int, np.ndarray] | None = None,
                 use_markers: bool | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.fe, self.cfg, self.mode = fe, cfg, mode
        g = cfg["graph"]
        self.g = g
        self.K = len(fe.kf_t)
        self.E = len(fe.edges)
        self.fixed = dict(fixed_markers or {}) if mode == "anchored" else {}
        if mode == "anchored" and not self.fixed:
            raise ValueError("anchored mode needs a marker map")
        self.use_markers = (mode != "baseline") if use_markers is None else use_markers
        self.v_nom = float(g["nominal_speed_mps"])

        # ---- marker observations at keyframes --------------------------------
        obs = self.fe.kf_observations() if self.use_markers else []
        self.obs = obs
        ids = sorted({o.marker_id for _, o in obs})
        self.free_ids = [m for m in ids if m not in self.fixed]
        self.mi = {m: k for k, m in enumerate(self.free_ids)}
        self.n_pose = 6 * self.K
        self.n_mark = 6 * len(self.free_ids)
        self.n_x = self.n_pose + self.n_mark + self.E
        self.active = np.ones(len(obs), bool)
        self._build_static()

    # ------------------------------------------------------------------ setup
    def _build_static(self):
        g, fe = self.g, self.fe
        E = self.E
        self.eI = np.array([e.i for e in fe.edges], int)
        self.eJ = np.array([e.j for e in fe.edges], int)
        self.eDT = np.array([e.dt for e in fe.edges], float)
        self.eLow = np.array([e.low_parallax for e in fe.edges], bool)
        self.eU = np.array([np.zeros(3) if e.low_parallax else e.u for e in fe.edges]).reshape(E, 3)
        self.eRvo = Rotation.from_matrix(np.array([e.R_vo for e in fe.edges])) if E else None
        self.vo_rot_on = np.array([e.vo_ok for e in fe.edges], bool)
        self.eRimu = Rotation.from_matrix(np.array([e.R_imu if e.R_imu is not None else np.eye(3)
                                                    for e in fe.edges])) if E else None
        self.imu_on = np.array([e.R_imu is not None for e in fe.edges], bool)
        nominal = self.v_nom * self.eDT
        self.sig_vo_t = np.where(self.eLow, g["sigma_still_trans"],
                                 np.maximum(g["sigma_vo_trans_min"], g["sigma_vo_trans_rel"] * nominal))
        self.sig_imu = g["sigma_imu_rot"] + 0.01 * self.eDT
        self.smooth_pairs = np.array([k for k in range(E - 1) if not self.eLow[k] and not self.eLow[k + 1]], int)
        acc = fe.acc_pair if fe.acc_pair is not None else np.full((max(E - 1, 0), 3), np.nan)
        self.acc_pairs = np.array([k for k in self.smooth_pairs if np.all(np.isfinite(acc[k]))], int)
        self.acc_f = acc[self.acc_pairs] if len(self.acc_pairs) else np.zeros((0, 3))
        self.acc_dt = fe.dt_pair[self.acc_pairs] if len(self.acc_pairs) else np.zeros(0)
        self.grav_k = np.where(np.all(np.isfinite(fe.grav_cam), axis=1))[0]
        self.grav_v = fe.grav_cam[self.grav_k]
        # markers
        n = len(self.obs)
        self.oK = np.array([k for k, _ in self.obs], int)
        self.oId = np.array([o.marker_id for _, o in self.obs], int)
        self.oRz = Rotation.from_matrix(np.array([o.T_cam_marker[:3, :3] for _, o in self.obs])) if n else None
        self.otz = np.array([o.T_cam_marker[:3, 3] for _, o in self.obs]).reshape(n, 3)
        d = np.linalg.norm(self.otz, axis=1) if n else np.zeros(0)
        self.oRay = self.otz / np.maximum(d, 1e-9)[:, None] if n else np.zeros((0, 3))
        self.sig_par = np.maximum(0.003, g["sigma_marker_depth_per_m2"] * d ** 2)
        self.sig_perp = np.maximum(0.002, g["sigma_marker_lateral_per_m"] * d)
        self.sig_mr = np.array([g["sigma_marker_rot_ambiguous"] if o.ambiguous else g["sigma_marker_rot"]
                                for _, o in self.obs]) if n else np.zeros(0)
        self.oFree = np.array([m in self.mi for m in self.oId], bool) if n else np.zeros(0, bool)
        self.oCol = np.array([self.mi.get(m, -1) for m in self.oId], int) if n else np.zeros(0, int)
        if n:
            Tf = [self.fixed.get(m, np.eye(4)) for m in self.oId]
            self.oRfix = Rotation.from_matrix(np.array([T[:3, :3] for T in Tf]))
            self.otfix = np.array([T[:3, 3] for T in Tf])
        self.has_pose_prior = self.mode in ("baseline", "slam")
        moving = np.where(~self.eLow)[0]
        self.gauge_edge = int(moving[0]) if len(moving) else 0

    # ------------------------------------------------------- initial estimate
    def initial_guess(self) -> np.ndarray:
        fe = self.fe
        R = [None] * self.K
        p = np.zeros((self.K, 3))
        g0 = fe.grav_cam[0] if np.all(np.isfinite(fe.grav_cam[0])) else None
        R[0] = _R0_from_gravity(g0)
        for e in fe.edges:
            Rrel = e.R_imu if e.R_imu is not None else (e.R_vo if e.vo_ok else np.eye(3))
            R[e.j] = R[e.i] @ Rrel
            step = np.zeros(3) if e.low_parallax else self.v_nom * e.dt * e.u
            p[e.j] = p[e.i] + R[e.i] @ step
        T = np.array([se3.make_T(R[k], p[k]) for k in range(self.K)])
        if self.mode == "anchored":
            first = next(((k, o) for k, o in self.obs if o.marker_id in self.fixed and not o.ambiguous), None) \
                or next(((k, o) for k, o in self.obs if o.marker_id in self.fixed), None)
            if first is not None:
                k, o = first
                T_wc = self.fixed[o.marker_id] @ se3.inv(o.T_cam_marker)   # handout eq.: W_T_C = W_T_M (C_T_M)^-1
                C = T_wc @ se3.inv(T[k])
                T = np.array([C @ Tk for Tk in T])
        self.T0 = T[0].copy()
        self.pregated = self.pregate(T) if len(self.obs) else []
        self.Rref = Rotation.from_matrix(T[:, :3, :3])
        self.pref = T[:, :3, 3].copy()
        Ms = []
        for m in self.free_ids:
            Ms.append(self._robust_marker_init(m, T))       # handout eq.: W_T_M = W_T_C C_T_M
        Ms = np.array(Ms).reshape(-1, 4, 4)
        self.MRref = Rotation.from_matrix(Ms[:, :3, :3]) if len(Ms) else None
        self.Mtref = Ms[:, :3, 3].copy()
        x = np.zeros(self.n_x)
        x[self.n_pose + self.n_mark:] = self.v_nom
        return x

    def _implied(self, m, T):
        idx = [n for n, (k, o) in enumerate(self.obs) if o.marker_id == m and self.active[n]]
        return idx, [T[self.obs[n][0]] @ self.obs[n][1].T_cam_marker for n in idx]

    def _robust_marker_init(self, m, T):
        """Medoid of the marker poses implied by every observation (W_T_C C_T_M), not the first one:
        a single bad first detection must not decide where the optimiser starts."""
        idx, Ts = self._implied(m, T)
        if len(Ts) == 1:
            return Ts[0]
        R = Rotation.from_matrix(np.array([X[:3, :3] for X in Ts]))
        P = np.array([X[:3, 3] for X in Ts])
        cost = [np.sum(np.linalg.norm((R[i].inv() * R).as_rotvec(), axis=1)) for i in range(len(Ts))]
        i = int(np.argmin(cost))
        return se3.make_T(R[i].as_matrix(), np.median(P, axis=0))

    def pregate(self, T, max_rot_deg=25.0):
        """Reject observations whose implied marker ORIENTATION disagrees with that marker's medoid.
        Dead-reckoned orientation is accurate (gyro), so this catches IPPE flips and mis-reads
        before they can bend the first solve. Ambiguous detections are exempt (down-weighted anyway)."""
        rejected = []
        for m in sorted({o.marker_id for _, o in self.obs}):
            idx, Ts = self._implied(m, T)
            if len(Ts) < 3:
                continue
            R = Rotation.from_matrix(np.array([X[:3, :3] for X in Ts]))
            cost = [np.sum(np.linalg.norm((R[i].inv() * R).as_rotvec(), axis=1)) for i in range(len(Ts))]
            ref = R[int(np.argmin(cost))]
            dev = np.degrees(np.linalg.norm((ref.inv() * R).as_rotvec(), axis=1))
            for n, d in zip(idx, dev):
                if d > max_rot_deg and not self.obs[n][1].ambiguous:
                    self.active[n] = False
                    rejected.append({"t": float(self.fe.kf_t[self.obs[n][0]]), "id": int(m),
                                     "rot_dev_deg": round(float(d), 1), "stage": "pre-gate"})
        return rejected

    def _absorb(self, x):
        """Fold the increments into the reference estimate (re-linearise on the manifold)."""
        P = x[: self.n_pose].reshape(self.K, 6)
        self.Rref = self.Rref * Rotation.from_rotvec(P[:, :3])
        self.pref = self.pref + P[:, 3:]
        if self.n_mark:
            Mk = x[self.n_pose: self.n_pose + self.n_mark].reshape(-1, 6)
            self.MRref = self.MRref * Rotation.from_rotvec(Mk[:, :3])
            self.Mtref = self.Mtref + Mk[:, 3:]
        y = np.zeros_like(x)
        y[self.n_pose + self.n_mark:] = x[self.n_pose + self.n_mark:]
        return y

    # -------------------------------------------------------------- residuals
    def _unpack(self, x):
        """Poses and markers as reference * exp(increment): no rotation-vector singularity."""
        P = x[: self.n_pose].reshape(self.K, 6)
        R = self.Rref * Rotation.from_rotvec(P[:, :3])
        p = self.pref + P[:, 3:]
        if self.n_mark:
            Mk = x[self.n_pose: self.n_pose + self.n_mark].reshape(-1, 6)
            MR = self.MRref * Rotation.from_rotvec(Mk[:, :3])
            Mt = self.Mtref + Mk[:, 3:]
        else:
            MR, Mt = None, np.zeros((0, 3))
        v = x[self.n_pose + self.n_mark:]
        return R, p, (MR, Mt), v

    def residuals(self, x, parts=False):
        R, p, Mk, v = self._unpack(x)
        g = self.g
        out = {}
        if self.E:
            Ri, Rj = R[self.eI], R[self.eJ]
            Rrel = Ri.inv() * Rj
            vo_r = (self.eRvo.inv() * Rrel).as_rotvec() / g["sigma_vo_rot"]
            vo_r[~self.vo_rot_on] = 0.0
            out["vo_rot"] = vo_r.ravel()
            pred = Ri.inv().apply(p[self.eJ] - p[self.eI])
            meas = (v * self.eDT)[:, None] * self.eU
            out["vo_trans"] = ((pred - meas) / self.sig_vo_t[:, None]).ravel()
            imu_r = (self.eRimu.inv() * Rrel).as_rotvec() / self.sig_imu[:, None]
            imu_r[~self.imu_on] = 0.0
            out["imu_rot"] = imu_r.ravel()
            if len(self.acc_pairs) and self.g.get("use_accel_speed", True):
                k = self.acc_pairs
                a_w = R[self.eJ[k]].apply(self.acc_f) - np.array([0.0, 0.0, 9.81])
                d = R[self.eI[k]].apply(self.eU[k]) + R[self.eI[k + 1]].apply(self.eU[k + 1])
                d = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
                dv = np.sum(a_w * d, axis=1) * self.acc_dt
                out["accel_speed"] = ((v[k + 1] - v[k]) - dv) / g["sigma_accel_dv"]
            if len(self.smooth_pairs):
                out["speed_smooth"] = (v[self.smooth_pairs] - v[self.smooth_pairs + 1]) / g["sigma_speed_smooth"]
            out["speed_prior"] = (v - self.v_nom) / g["sigma_speed_prior"]
            if self.mode == "baseline":
                out["scale_gauge"] = np.array([(v[self.gauge_edge] - self.v_nom) / 1e-3])
        if len(self.grav_k):
            up = R[self.grav_k].inv().apply(np.array([0.0, 0.0, 1.0]))
            out["gravity"] = ((up - self.grav_v) / g["sigma_gravity"]).ravel()
        if self.has_pose_prior:
            out["prior"] = np.concatenate([
                (Rotation.from_matrix(self.T0[:3, :3]).inv() * R[0]).as_rotvec(),
                p[0] - self.T0[:3, 3]]) / g["sigma_first_pose"]
        if len(self.obs):
            Rk = R[self.oK]
            MR, Mt = Mk
            Rm_q = self.oRfix.as_quat()
            tm = self.otfix.copy()
            if self.n_mark:
                fr = self.oFree
                Rm_q[fr] = MR[self.oCol[fr]].as_quat()
                tm[fr] = Mt[self.oCol[fr]]
            Rm = Rotation.from_quat(Rm_q)
            Rpred = Rk.inv() * Rm
            tpred = Rk.inv().apply(tm - p[self.oK])
            rr = (self.oRz.inv() * Rpred).as_rotvec() / self.sig_mr[:, None]
            d = tpred - self.otz
            par = np.sum(d * self.oRay, axis=1)
            perp = d - par[:, None] * self.oRay
            rm = np.column_stack([rr, par / self.sig_par, perp / self.sig_perp[:, None]])
            rm[~self.active] = 0.0
            out["marker"] = rm.ravel()
        if parts:
            return out
        return np.concatenate([out[k] for k in out])

    # --------------------------------------------------------------- sparsity
    def sparsity(self):
        rows = []
        pose = lambda k: list(range(6 * k, 6 * k + 6))
        vcol = lambda e: self.n_pose + self.n_mark + e
        if self.E:
            for e in range(self.E):
                rows += [pose(self.eI[e]) + pose(self.eJ[e])] * 3                     # vo_rot
            for e in range(self.E):
                rows += [pose(self.eI[e]) + pose(self.eJ[e]) + [vcol(e)]] * 3         # vo_trans
            for e in range(self.E):
                rows += [pose(self.eI[e]) + pose(self.eJ[e])] * 3                     # imu_rot
            if len(self.acc_pairs) and self.g.get("use_accel_speed", True):
                for k in self.acc_pairs:
                    rows.append([vcol(k), vcol(k + 1)] + pose(self.eJ[k]) + pose(self.eI[k]) + pose(self.eI[k + 1]))
            for k in self.smooth_pairs:
                rows.append([vcol(k), vcol(k + 1)])
            rows += [[vcol(e)] for e in range(self.E)]                                # speed prior
            if self.mode == "baseline":
                rows.append([vcol(self.gauge_edge)])
        for k in self.grav_k:
            rows += [pose(k)] * 3
        if self.has_pose_prior:
            rows += [pose(0)] * 6
        for n in range(len(self.obs)):
            cols = pose(self.oK[n])
            if self.oFree[n]:
                c = self.n_pose + 6 * self.oCol[n]
                cols = cols + list(range(c, c + 6))
            rows += [cols] * 7
        S = lil_matrix((len(rows), self.n_x), dtype=np.int8)
        for r, cols in enumerate(rows):
            S[r, cols] = 1
        return S

    # ------------------------------------------------------------------ solve
    def solve(self, progress=None) -> GraphResult:
        t0 = time.perf_counter()
        x0 = self.initial_guess()
        S = self.sparsity()
        assert S.shape[0] == len(self.residuals(x0)), "sparsity / residual size mismatch"
        lb = np.full(self.n_x, -np.inf)
        lb[self.n_pose + self.n_mark:] = 0.0
        ub = np.full(self.n_x, np.inf)
        kw = dict(jac_sparsity=S, method="trf", loss="huber", f_scale=1.0, x_scale="jac",
                  bounds=(lb, ub), max_nfev=int(self.g["max_nfev"]))
        if progress:
            progress(0.1, f"optimising {self.mode}: {self.K} poses, {len(self.free_ids)} free markers, "
                          f"{int(self.active.sum())} marker observations")
        self.cost_initial_parts = self.residuals(x0, parts=True)
        x, nfev = x0, 0

        self.converged = False

        def outer(x, rounds=6, loss="huber"):
            nonlocal nfev
            sol, last = None, None
            for _ in range(rounds):
                sol = least_squares(self.residuals, x, **dict(kw, loss=loss))
                nfev += sol.nfev
                step = np.abs(sol.x[: self.n_pose + self.n_mark]).max(initial=0.0)
                x = self._absorb(sol.x)
                sol.x = x
                # converged when a whole re-linearisation round barely moves anything or
                # no longer lowers the cost (relative change below 1e-4)
                if step < 1e-5 or (last is not None and abs(last - sol.cost) <= 1e-4 * max(last, 1e-12)):
                    self.converged = True
                    break
                last = sol.cost
            else:
                self.converged = False
            return sol, x

        sol, x = outer(x, rounds=4, loss="linear")      # converge from the dead-reckoned guess
        sol, x = outer(x)                               # then robustify
        dropped = list(self.pregated)
        if len(self.obs):
            chi2 = self._marker_chi2(x)
            bad = (chi2 > float(self.g["outlier_chi2"])) & self.active
            if bad.any():
                dropped += [{"t": float(self.fe.kf_t[self.oK[n]]), "id": int(self.oId[n]),
                             "chi2": round(float(chi2[n]), 1), "stage": "chi2"} for n in np.where(bad)[0]]
                self.active &= ~bad
                if progress:
                    progress(0.6, f"re-solving without {int(bad.sum())} outlier observation(s)")
                sol, x = outer(x)
        sol.nfev = nfev
        return self._result(sol, x0, dropped, time.perf_counter() - t0)

    def _marker_chi2(self, x):
        rm = self.residuals(x, parts=True).get("marker")
        if rm is None:
            return np.zeros(0)
        return np.sum(rm.reshape(-1, 7) ** 2, axis=1)

    def _result(self, sol, x0, dropped, elapsed) -> GraphResult:
        R, p, Mk, v = self._unpack(sol.x)
        poses = np.array([se3.make_T(R[k].as_matrix(), p[k]) for k in range(self.K)])
        markers, fixed_flag, sig = {}, {}, {}
        for m, T in self.fixed.items():
            markers[m], fixed_flag[m], sig[m] = T.copy(), True, [0.0, 0.0, 0.0]
        cov_ok = False
        if self.n_mark:
            try:
                J = sol.jac
                H = (J.T @ J).toarray() if hasattr(J, "toarray") else J.T @ J
                if H.shape[0] <= 4000:
                    C = np.linalg.pinv(H)
                    cov_ok = True
            except Exception:
                pass
        MR, Mt = Mk
        for m, c in self.mi.items():
            markers[m] = se3.make_T(MR[c].as_matrix(), Mt[c])
            fixed_flag[m] = False
            if cov_ok:
                i = self.n_pose + 6 * c + 3
                sig[m] = np.sqrt(np.clip(np.diag(C)[i:i + 3], 0, None)).round(5).tolist()
            else:
                sig[m] = None
        nobs = {m: int(((self.oId == m) & self.active).sum()) for m in markers}
        # per-observation residuals in metric units, for diagnostics / loop-closure analysis
        table = []
        for n, (k, o) in enumerate(self.obs):
            T_pred = se3.inv(poses[k]) @ markers[o.marker_id]
            et, er = se3.pose_error(T_pred, o.T_cam_marker)
            table.append({"t": float(self.fe.kf_t[k]), "kf": int(k), "id": int(o.marker_id),
                          "dist_m": float(o.distance), "trans_err_m": et, "rot_err_deg": float(np.degrees(er)),
                          "ambiguous": bool(o.ambiguous), "used": bool(self.active[n])})
        parts = self.residuals(sol.x, parts=True)
        parts0 = self.cost_initial_parts
        rms = {k: float(np.sqrt(np.mean(v_ ** 2))) if len(v_) else 0.0 for k, v_ in parts.items()}
        rms0 = {k: float(np.sqrt(np.mean(v_ ** 2))) if len(v_) else 0.0 for k, v_ in parts0.items()}
        summary = {"mode": self.mode, "success": bool(getattr(self, "converged", sol.success)),
                   "message": sol.message,
                   "nfev": int(sol.nfev), "cost_initial": float(0.5 * np.sum(np.concatenate(list(parts0.values())) ** 2)),
                   "cost_final": float(sol.cost), "whitened_rms_initial": rms0, "whitened_rms_final": rms,
                   "keyframes": self.K, "edges": self.E, "free_markers": len(self.free_ids),
                   "fixed_markers": len(self.fixed), "marker_observations": len(self.obs),
                   "marker_observations_used": int(self.active.sum()), "outliers_dropped": dropped,
                   "speed_mean_mps": float(v.mean()) if len(v) else None,
                   "optimisation_s": round(elapsed, 2)}
        return GraphResult(self.mode, self.fe.kf_t.copy(), poses, v.copy(), markers, fixed_flag, sig, nobs,
                           table, summary)


def optimise(fe: FrontEnd, cfg: dict, mode: str, fixed_markers=None, progress=None) -> GraphResult:
    return PoseGraph(fe, cfg, mode, fixed_markers).solve(progress)
