import os
import numpy as np
import pinocchio as pin
import xml.etree.ElementTree as ET
from itertools import product

from solvers.mimic_constraints import mimic_feasible_position_bounds, ordered_mimic_couplings
from solvers.mujoco_mink_ik_solver import JointMimicCouplingLimit, MujocoMinkStage12Solver
from robot.robot_semantics import load_inspire_mimic_rules, load_robot_semantics
from solvers.task_ik_solver import FramePointTask, JointPostureTask

try:
    import trimesh
except Exception:
    trimesh = None

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_CHAIN_LABELS = ("j1", "j2", "j3", "tip")


class HandRetargeter:
    """Stage-2 micro solver for local hand-shape retargeting.

    The macro stage owns the body and wrist pose. This solver starts from that
    pose, opens only articulated finger driver/mimic DoFs, and fits the true
    demonstration hand shape in the wrist/palm frame.
    """

    def __init__(self, urdf_path: str, hand_side: str = 'L', *, ik_backend: MujocoMinkStage12Solver | None = None):
        self.urdf_path = urdf_path
        self.urdf_dir = os.path.dirname(os.path.abspath(urdf_path))
        self.model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.q_to_v, self.v_to_q = self._build_q_velocity_maps()
        self.semantics = load_robot_semantics(urdf_path, model=self.model)
        try:
            self.urdf_root = ET.parse(urdf_path).getroot()
        except Exception:
            self.urdf_root = None

        if hand_side in ['L', 'Left', 'left']:
            self.side = 'L'
        elif hand_side in ['R', 'Right', 'right']:
            self.side = 'R'
        else:
            raise ValueError(f"hand_side must be 'L' or 'R', got {hand_side}")

        side_key = self.side.lower()

        # Palm / wrist base frame
        palm_name = self.semantics.require_frame(f'{side_key}_hand')
        self.palm_id = self.model.getFrameId(palm_name)

        # Fingertip frames (best-effort)
        self.tip_ids = {}
        self.tip_local_offsets = {}
        for k in FINGER_NAMES:
            chosen_name = self.semantics.optional_frame(f'{side_key}_{k}_tip')
            if chosen_name is not None:
                fid = self.model.getFrameId(chosen_name)
                self.tip_ids[k] = fid
                self.tip_local_offsets[k] = self._estimate_tip_local_offset(chosen_name)
        self.chain_frame_ids = self._build_chain_frame_ids()

        driver_keys = [
            f'{side_key}_thumb_yaw_driver',
            f'{side_key}_thumb_pitch_driver',
            f'{side_key}_index_driver',
            f'{side_key}_middle_driver',
            f'{side_key}_ring_driver',
            f'{side_key}_pinky_driver',
        ]
        driver_names = [self.semantics.require_joint(key) for key in driver_keys]
        self.primary_finger_names = ("thumb", "thumb", "index", "middle", "ring", "pinky")
        self.primary_joint_names = [str(name) for name in driver_names]
        self.primary_idx = []
        for name in self.primary_joint_names:
            if not self.model.existJointName(name):
                raise ValueError(f"Cannot find Inspire driver joint: {name}")
            jid = self.model.getJointId(name)
            j = self.model.joints[jid]
            if j.nq != 1:
                raise ValueError(f"Driver joint must be 1-DoF: {name}")
            self.primary_idx.append(j.idx_q)

        self.primary_set = set(self.primary_joint_names)
        self.mimic_map = self._load_mimic_map(urdf_path, joint_names=set(self.semantics.require_joint_group(f'{side_key}_fingers')))
        self.mimic_q_indices, self.mimic_couplings = self._build_mimic_couplings()
        self.mimic_feasible_lower, self.mimic_feasible_upper = mimic_feasible_position_bounds(self.model.lowerPositionLimit, self.model.upperPositionLimit, self.mimic_couplings)
        self.primary_bounds = tuple((float(self.mimic_feasible_lower[index]), float(self.mimic_feasible_upper[index])) for index in self.primary_idx)
        self.ik_backend = MujocoMinkStage12Solver(self.model, urdf_path) if ik_backend is None else ik_backend
        if int(self.ik_backend.pin_model.nq) != int(self.model.nq) or tuple(str(name) for name in self.ik_backend.pin_model.names) != tuple(str(name) for name in self.model.names):
            raise ValueError("Micro and shared Stage12 backends must use the same Pinocchio joint topology")
        self.mimic_coupling_limit = self._build_exact_mimic_coupling_limit()

        self.theta_neutral = self._build_neutral_prior()
        self.num_solves = 0
        self.tip_targets_local_prev = None
        self.chain_targets_local_prev = None


        self.pose_delta = 0.015

        self.w_pose_match = 9000.0
        self.w_chain_match = 4500.0
        self.w_chain_dir = 900.0
        self.w_chain_shape = 1100.0
        self.w_pose_dir = 1000.0
        self.w_pose_shape = 800.0
        self.w_bc_joint = 170.0
        self.w_thumb_support = 1200.0
        self.w_joint_center = 12.0
        self.bc_blend_k = 12
        self.bc_blend_temp = 0.06

        # temporal regularization
        self.w_smooth = 460.0
        self.w_accel = 180.0

        self.theta_ref_step = np.array([0.12, 0.12, 0.10, 0.10, 0.10, 0.10], dtype=float)
        self.theta_slew_base = np.array([0.16, 0.16, 0.12, 0.12, 0.12, 0.12], dtype=float)
        self.theta_slew_max = np.array([0.28, 0.28, 0.22, 0.22, 0.22, 0.22], dtype=float)

        self.bc_fingers = [k for k in ['thumb', 'index', 'middle', 'ring', 'pinky'] if k in self.tip_ids]
        self.bc_pairs = [
            (a, b) for a, b in [
                ('thumb', 'index'), ('thumb', 'middle'), ('index', 'middle'),
                ('middle', 'ring'), ('ring', 'pinky'), ('index', 'pinky')
            ] if a in self.bc_fingers and b in self.bc_fingers
        ]
        self.driver_curl_calib = self._build_driver_curl_calibration()
        self.theta_neutral = self._build_hand_rest_prior()
        self.theta_prev = self.theta_neutral.copy()
        self.theta_prev2 = self.theta_neutral.copy()
        self.theta_shape_ref_prev = self.theta_neutral.copy()
        self.driver_shape_calib = self._build_driver_shape_calibration()
        self.thumb_geom_table = self._build_thumb_geom_table()
        self.finger_geom_tables = self._build_finger_geom_tables()
        self.thumb_geom_batch = self._pack_geom_table(self.thumb_geom_table, 'theta2')
        self.finger_geom_batches = {finger: self._pack_geom_table(table, 'theta') for finger, table in self.finger_geom_tables.items()}
        self.bc_library_thetas, self.bc_library_feats = self._build_bc_library()


    def _build_q_velocity_maps(self) -> tuple[np.ndarray, np.ndarray]:
        q_to_v = np.full((self.model.nq,), -1, dtype=int)
        v_to_q = np.full((self.model.nv,), -1, dtype=int)
        q_to_v[:3] = np.arange(3, dtype=int)
        v_to_q[:3] = np.arange(3, dtype=int)
        for jid in range(1, self.model.njoints):
            joint = self.model.joints[jid]
            if int(joint.nq) != 1 or int(joint.nv) != 1:
                continue
            q_idx = int(joint.idx_q)
            v_idx = int(joint.idx_v)
            if 0 <= q_idx < q_to_v.size and 0 <= v_idx < v_to_q.size:
                q_to_v[q_idx] = v_idx
                v_to_q[v_idx] = q_idx
        return q_to_v, v_to_q

    def _build_mimic_couplings(self) -> tuple[np.ndarray, list[tuple[int, int, float, float]]]:
        dep_q_indices = []
        couplings: list[tuple[int, int, float, float]] = []
        for joint_name, (src_name, mult, offset) in self.mimic_map.items():
            if joint_name in self.primary_set:
                continue
            if not self.model.existJointName(joint_name) or not self.model.existJointName(src_name):
                continue
            dep_joint = self.model.joints[self.model.getJointId(joint_name)]
            src_joint = self.model.joints[self.model.getJointId(src_name)]
            if int(dep_joint.nq) != 1 or int(src_joint.nq) != 1:
                continue
            src_q = int(src_joint.idx_q)
            dep_q = int(dep_joint.idx_q)
            if src_q < 0 or dep_q < 0:
                continue
            dep_q_indices.append(dep_q)
            couplings.append((src_q, dep_q, float(mult), float(offset)))
        couplings = list(ordered_mimic_couplings(self.model.nq, couplings))
        return np.asarray(sorted(set(dep_q_indices)), dtype=int), couplings

    def _build_exact_mimic_coupling_limit(self) -> JointMimicCouplingLimit | None:
        couplings = []
        for source_q, target_q, multiplier, offset in self.mimic_couplings:
            source_pin_v, target_pin_v = int(self.q_to_v[int(source_q)]), int(self.q_to_v[int(target_q)])
            if source_pin_v < 0 or target_pin_v < 0:
                raise RuntimeError(f"Micro mimic coupling has no tangent coordinate: {(source_q, target_q)}")
            couplings.append((int(self.ik_backend.pin_q_to_mj_q[int(source_q)]), int(self.ik_backend.pin_q_to_mj_q[int(target_q)]), int(self.ik_backend.pin_v_to_mj_v[source_pin_v]), int(self.ik_backend.pin_v_to_mj_v[target_pin_v]), float(multiplier), float(offset)))
        return None if not couplings else JointMimicCouplingLimit(self.ik_backend.model, couplings)

    @staticmethod
    def _huber_scalar(d: float, delta: float) -> float:
        d = float(abs(d))
        delta = float(delta)
        if d <= delta:
            return 0.5 * d * d
        return delta * (d - 0.5 * delta)

    @staticmethod
    def _huber_array(d, delta) -> np.ndarray:
        d_abs = np.abs(np.asarray(d, dtype=float))
        delta_arr = np.asarray(delta, dtype=float)
        return np.where(d_abs <= delta_arr, 0.5 * d_abs * d_abs, delta_arr * (d_abs - 0.5 * delta_arr))

    def _load_mimic_map(self, urdf_path: str, joint_names: set[str]):
        mimic = {}
        for name, src, mult, offset in load_inspire_mimic_rules(urdf_path):
            if name not in joint_names:
                continue
            if src not in joint_names:
                raise ValueError(f"Mimic joint {name!r} references a joint outside its semantic finger chain: {src!r}")
            mimic[name] = (src, mult, offset)
        return mimic

    def _estimate_tip_local_offset(self, frame_name: str) -> np.ndarray:
        """Use an explicit tip frame or the distal mesh surface in the bending plane."""
        if frame_name.endswith(('_tip', '_tip_link')):
            return np.zeros(3, dtype=float)
        if self.urdf_root is None or trimesh is None:
            raise ValueError(f"Fingertip {frame_name!r} requires its URDF and trimesh")
        link = self.urdf_root.find(f"link[@name='{frame_name}']")
        visual = None if link is None else link.find('visual')
        mesh_tag = None if visual is None else visual.find('geometry/mesh')
        origin = None if link is None else link.find('inertial/origin')
        incoming = next((joint for joint in self.urdf_root.findall('joint') if joint.find('child').get('link') == frame_name), None)
        if mesh_tag is None or origin is None or incoming is None or incoming.find('axis') is None:
            raise ValueError(f"Terminal fingertip link {frame_name!r} lacks mesh, inertial origin or joint axis")
        mesh_path = os.path.join(self.urdf_dir, mesh_tag.get('filename'))
        mesh = trimesh.load_mesh(mesh_path, process=True)
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError(f"Fingertip mesh must be a nonempty triangle surface: {mesh_path}")
        scale = np.fromstring(mesh_tag.get('scale', '1 1 1'), sep=' ')
        visual_origin = visual.find('origin')
        xyz = np.fromstring('0 0 0' if visual_origin is None else visual_origin.get('xyz', '0 0 0'), sep=' ')
        rpy = np.fromstring('0 0 0' if visual_origin is None else visual_origin.get('rpy', '0 0 0'), sep=' ')
        mesh.vertices = (np.asarray(mesh.vertices) * scale) @ np.asarray(pin.rpy.rpyToMatrix(*rpy)).T + xyz
        center = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        axis = np.fromstring(incoming.find('axis').get('xyz'), sep=' ')
        axis /= np.linalg.norm(axis)
        direction = center - axis * np.dot(center, axis)
        if not np.all(np.isfinite(direction)) or np.linalg.norm(direction) < 1e-9:
            raise ValueError(f"Cannot determine distal direction for fingertip {frame_name!r}")
        direction /= np.linalg.norm(direction)
        section = mesh.section(plane_origin=center, plane_normal=axis)
        if section is None or not len(section.vertices):
            raise ValueError(f"Fingertip bending plane does not intersect mesh {mesh_path}")
        points = np.asarray(section.vertices, dtype=float)
        return points[np.argmax((points - center) @ direction)].copy()

    def _build_chain_frame_ids(self) -> dict:
        out = {}
        side_key = self.side.lower()
        for finger in ['thumb', 'index', 'middle', 'ring', 'pinky']:
            frames = {}
            j1_name = self.semantics.optional_frame(f'{side_key}_{finger}_j1')
            if j1_name is not None:
                fid = self.model.getFrameId(j1_name)
                frames['j1'] = fid
            j2_name = self.semantics.optional_frame(f'{side_key}_{finger}_j2')
            if j2_name is not None:
                fid = self.model.getFrameId(j2_name)
                frames['j2'] = fid
            if finger == 'thumb':
                j3_name = self.semantics.optional_frame(f'{side_key}_{finger}_j3')
                if j3_name is not None:
                    fid = self.model.getFrameId(j3_name)
                    frames['j3'] = fid
            if finger in self.tip_ids:
                frames['tip'] = self.tip_ids[finger]
            if frames:
                out[finger] = frames
        return out

    def _finger_chain_stats(self, chain: dict, tip_point=None):
        if not chain and tip_point is None:
            return None
        chain_use = {} if chain is None else dict(chain)
        if tip_point is not None and 'tip' not in chain_use:
            chain_use['tip'] = np.asarray(tip_point, dtype=float)
        pts = [np.asarray(chain_use[label], dtype=float) for label in ['j1', 'j2', 'j3', 'tip'] if label in chain_use]
        if len(pts) < 3:
            return None
        segs = []
        dirs = []
        lens = []
        for a, b in zip(pts[:-1], pts[1:]):
            s = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
            n = float(np.linalg.norm(s))
            if n < 1e-9:
                continue
            segs.append(s)
            dirs.append(s / n)
            lens.append(n)
        if len(dirs) < 2:
            return None
        angle_sum = 0.0
        for da, db in zip(dirs[:-1], dirs[1:]):
            c = float(np.clip(np.dot(da, db), -1.0, 1.0))
            angle_sum += float(np.arccos(c))
        chain_len = float(np.sum(lens))
        root_vec = np.asarray(pts[-1], dtype=float) - np.asarray(pts[0], dtype=float)
        root_span = float(np.linalg.norm(root_vec))
        reach_ratio = float(root_span / max(chain_len, 1e-9))
        return {
            'dirs': dirs,
            'angle_sum': angle_sum,
            'chain_len': chain_len,
            'reach_ratio': reach_ratio,
            'root_dir': root_vec / max(root_span, 1e-9),
        }

    def _chain_openness_score(self, chain: dict, tip_point=None) -> float:
        stats = self._finger_chain_stats(chain, tip_point=tip_point)
        if stats is None:
            return 0.0
        return 2.0 * stats['reach_ratio'] - 0.35 * stats['angle_sum']


    @staticmethod
    def _mean_tip_radius(local_tips: dict) -> float:
        vals = []
        for p in local_tips.values():
            if p is None:
                continue
            vals.append(float(np.linalg.norm(np.asarray(p, dtype=float))))
        if not vals:
            return 1.0
        return max(float(np.mean(vals)), 1e-6)

    def _normalized_finger_geometry(self, chain: dict, tip_point=None) -> dict | None:
        chain_use = {} if chain is None else {
            label: np.asarray(p, dtype=float)
            for label, p in chain.items()
        }
        if tip_point is not None and 'tip' not in chain_use:
            chain_use['tip'] = np.asarray(tip_point, dtype=float)
        if 'j1' not in chain_use:
            return None

        stats = self._finger_chain_stats(chain_use, tip_point=None)
        if stats is None:
            return None
        scale = max(float(stats.get('chain_len', 0.0)), 1e-9)
        p_root = np.asarray(chain_use['j1'], dtype=float)
        points = {}
        for label, p in chain_use.items():
            if label not in ['j1', 'j2', 'j3', 'tip']:
                continue
            points[label] = (np.asarray(p, dtype=float) - p_root) / scale
        tip_use = chain_use.get('tip', None)
        tip_norm_ratio = None
        if tip_use is not None:
            tip_norm_ratio = float(np.linalg.norm(np.asarray(tip_use, dtype=float)) / scale)
        return {
            'points': points,
            'scale': scale,
            'tip_norm_ratio': tip_norm_ratio,
        }

    @staticmethod
    def _geometry_match_scale(geom_cur: dict | None, geom_tgt: dict | None, fallback: float = 1.0) -> float:
        scales = []
        if geom_cur is not None:
            scales.append(float(geom_cur.get('scale', 0.0)))
        if geom_tgt is not None:
            scales.append(float(geom_tgt.get('scale', 0.0)))
        if not scales:
            return max(float(fallback), 1e-9)
        return max(float(np.mean(scales)), 1e-9)

    def _scale_aware_point_distance(
        self,
        label: str,
        p_cur,
        p_tgt,
        delta_base: float,
        geom_cur: dict | None,
        geom_tgt: dict | None,
    ) -> tuple[float, float]:
        if (
            geom_cur is not None and geom_tgt is not None and
            label in geom_cur.get('points', {}) and
            label in geom_tgt.get('points', {})
        ):
            d = float(np.linalg.norm(
                np.asarray(geom_cur['points'][label], dtype=float) -
                np.asarray(geom_tgt['points'][label], dtype=float)
            ))
            scale = self._geometry_match_scale(geom_cur, geom_tgt)
            return d, float(delta_base / scale)
        d = float(np.linalg.norm(np.asarray(p_cur, dtype=float) - np.asarray(p_tgt, dtype=float)))
        return d, float(delta_base)

    def _scale_aware_tip_norm_error(
        self,
        tip_cur,
        tip_tgt,
        delta_base: float,
        geom_cur: dict | None,
        geom_tgt: dict | None,
    ) -> tuple[float, float]:
        ratio_cur = None if geom_cur is None else geom_cur.get('tip_norm_ratio', None)
        ratio_tgt = None if geom_tgt is None else geom_tgt.get('tip_norm_ratio', None)
        if ratio_cur is not None and ratio_tgt is not None:
            err = abs(float(ratio_cur) - float(ratio_tgt))
            scale = self._geometry_match_scale(geom_cur, geom_tgt)
            return err, float(delta_base / scale)
        err = abs(float(np.linalg.norm(np.asarray(tip_cur, dtype=float))) - float(np.linalg.norm(np.asarray(tip_tgt, dtype=float))))
        return err, float(delta_base)

    def _build_driver_curl_calibration(self) -> dict:
        calib = {}
        finger_to_theta_idx = {
            'thumb': 1,
            'index': 2,
            'middle': 3,
            'ring': 4,
            'pinky': 5,
        }
        for finger, theta_idx in finger_to_theta_idx.items():
            qidx = self.primary_idx[theta_idx]
            lo = float(self.mimic_feasible_lower[qidx])
            hi = float(self.mimic_feasible_upper[qidx])
            theta_lo = self.theta_neutral.copy()
            theta_hi = self.theta_neutral.copy()
            theta_lo[theta_idx] = lo
            theta_hi[theta_idx] = hi
            score_lo = self._chain_openness_score(self._chain_local_positions_from_theta(theta_lo).get(finger, {}))
            score_hi = self._chain_openness_score(self._chain_local_positions_from_theta(theta_hi).get(finger, {}))
            if score_lo >= score_hi:
                calib[finger] = (lo, hi)
            else:
                calib[finger] = (hi, lo)
        return calib

    def _build_driver_shape_calibration(self) -> dict:
        out = {}
        finger_to_theta_idx = {
            'thumb': 1,
            'index': 2,
            'middle': 3,
            'ring': 4,
            'pinky': 5,
        }
        for finger, theta_idx in finger_to_theta_idx.items():
            if finger not in self.driver_curl_calib:
                continue
            th_open, th_close = self.driver_curl_calib[finger]

            def _sample(theta_val: float) -> dict:
                theta = self.theta_neutral.copy()
                theta[theta_idx] = float(theta_val)
                tip = self._tip_local_positions_from_theta(theta).get(finger, None)
                chain = self._chain_local_positions_from_theta(theta).get(finger, {})
                geom = self._normalized_finger_geometry(chain, tip_point=tip)
                return {
                    'theta': float(theta_val),
                    'tip': None if tip is None else np.asarray(tip, dtype=float),
                    'stats': self._finger_chain_stats(chain, tip_point=tip),
                    'tip_norm_ratio': None if geom is None else geom.get('tip_norm_ratio', None),
                }

            open_sample = _sample(th_open)
            close_sample = _sample(th_close)
            open_tip = None if open_sample['tip'] is None else np.asarray(open_sample['tip'], dtype=float)
            close_tip = None if close_sample['tip'] is None else np.asarray(close_sample['tip'], dtype=float)
            motion_dir = None
            if open_tip is not None and close_tip is not None:
                delta = close_tip - open_tip
                n = float(np.linalg.norm(delta))
                if n > 1e-9:
                    motion_dir = delta / n
            out[finger] = {
                'open': open_sample,
                'close': close_sample,
                'motion_dir': motion_dir,
            }
        return out

    def _finger_curl_fraction_from_geom(self, finger: str, stats: dict | None, tip_point=None) -> float:
        if stats is None or finger not in self.driver_shape_calib:
            return 0.0
        calib = self.driver_shape_calib[finger]
        open_stats = calib['open']['stats']
        close_stats = calib['close']['stats']
        if open_stats is None or close_stats is None:
            return 0.0

        s_angle = np.clip(
            (float(stats['angle_sum']) - float(open_stats['angle_sum'])) /
            max(float(close_stats['angle_sum']) - float(open_stats['angle_sum']), 1e-9),
            0.0,
            1.0,
        )
        s_reach = np.clip(
            (float(open_stats['reach_ratio']) - float(stats['reach_ratio'])) /
            max(float(open_stats['reach_ratio']) - float(close_stats['reach_ratio']), 1e-9),
            0.0,
            1.0,
        )
        tip_norm_ratio = None
        chain_len = float(stats.get('chain_len', 0.0))
        if tip_point is not None and chain_len > 1e-9:
            tip_norm_ratio = float(np.linalg.norm(np.asarray(tip_point, dtype=float)) / chain_len)
        open_tip_ratio = calib['open'].get('tip_norm_ratio', None)
        close_tip_ratio = calib['close'].get('tip_norm_ratio', None)
        if tip_norm_ratio is None or open_tip_ratio is None or close_tip_ratio is None:
            s_tip = 0.5 * (s_angle + s_reach)
        else:
            s_tip = np.clip(
                (float(open_tip_ratio) - float(tip_norm_ratio)) /
                max(float(open_tip_ratio) - float(close_tip_ratio), 1e-9),
                0.0,
                1.0,
            )

        if finger == 'thumb':
            return float(0.45 * s_angle + 0.35 * s_reach + 0.20 * s_tip)
        return float(0.20 * s_angle + 0.55 * s_reach + 0.25 * s_tip)

    def _driver_theta_from_target_geom(self, finger: str, tip_target_local, chain_target_local: dict) -> float | None:
        stats_tgt = self._finger_chain_stats(chain_target_local or {}, tip_point=tip_target_local)
        if stats_tgt is None or finger not in self.driver_curl_calib:
            return None
        s = self._finger_curl_fraction_from_geom(finger, stats_tgt, tip_target_local)
        th_open, th_close = self.driver_curl_calib[finger]
        return float(th_open + np.clip(s, 0.0, 1.0) * (th_close - th_open))

    def _single_non_thumb_shape_cost(self, finger: str, sample: dict, tip_target_local, chain_target_local: dict) -> float:
        tip_tgt = None if tip_target_local is None else np.asarray(tip_target_local, dtype=float)
        chain_tgt = {
            label: np.asarray(p, dtype=float)
            for label, p in (chain_target_local or {}).items()
        }
        stats_tgt = self._finger_chain_stats(chain_tgt, tip_point=tip_tgt)
        stats_cur = sample.get('stats', None)
        tip_cur = sample.get('tip', None)
        geom_tgt = self._normalized_finger_geometry(chain_tgt, tip_point=tip_tgt)
        geom_cur = self._normalized_finger_geometry(sample.get('chain', {}), tip_point=tip_cur)
        if stats_tgt is None or stats_cur is None:
            return 0.0

        if finger in ['middle', 'ring', 'pinky']:
            # Inspire support fingers are strongly coupled. Match the true local
            # chain geometry on the reachable manifold instead of overfitting a
            # single object-locked fingertip point.
            cost = 0.0

            if tip_tgt is not None and tip_cur is not None:
                d_tip, d_tip_delta = self._scale_aware_point_distance(
                    'tip', tip_cur, tip_tgt, 1.35 * self.pose_delta, geom_cur, geom_tgt
                )
                cost += 0.08 * self.w_pose_match * self._huber_scalar(d_tip, d_tip_delta)
                tip_rad_err, tip_rad_delta = self._scale_aware_tip_norm_error(
                    tip_cur, tip_tgt, 0.8 * self.pose_delta, geom_cur, geom_tgt
                )
                cost += 2.0 * self.w_pose_match * self._huber_scalar(tip_rad_err, tip_rad_delta)

            for label, p_tgt in chain_tgt.items():
                if label not in sample.get('chain', {}):
                    continue
                p_cur = np.asarray(sample['chain'][label], dtype=float)
                d, d_delta = self._scale_aware_point_distance(
                    label, p_cur, p_tgt, 0.95 * self.pose_delta, geom_cur, geom_tgt
                )
                label_scale = {'j1': 0.30, 'j2': 0.95, 'j3': 0.42}.get(label, 0.35)
                cost += label_scale * self.w_chain_match * self._huber_scalar(d, d_delta)

            dirs_tgt = stats_tgt.get('dirs', [])
            dirs_cur = stats_cur.get('dirs', [])
            for i, seg_scale in enumerate([0.35, 0.85]):
                if i >= len(dirs_tgt) or i >= len(dirs_cur):
                    break
                seg_align = float(1.0 - np.clip(np.dot(dirs_cur[i], dirs_tgt[i]), -1.0, 1.0))
                cost += seg_scale * self.w_chain_dir * (seg_align ** 2)

            root_align = float(
                1.0 - np.clip(np.dot(stats_cur['root_dir'], stats_tgt['root_dir']), -1.0, 1.0)
            )
            reach_err = float(stats_cur['reach_ratio'] - stats_tgt['reach_ratio'])
            angle_scale = np.deg2rad(22.0)
            angle_err = float((stats_cur['angle_sum'] - stats_tgt['angle_sum']) / max(angle_scale, 1e-9))
            cost += self.w_chain_shape * (
                0.30 * (angle_err ** 2) +
                3.80 * (reach_err ** 2) +
                0.90 * (root_align ** 2)
            )
            return float(cost)

        s_tgt = self._finger_curl_fraction_from_geom(finger, stats_tgt, tip_tgt)
        s_cur = self._finger_curl_fraction_from_geom(finger, stats_cur, tip_cur)
        cost = 2.0 * self.w_chain_shape * float((s_cur - s_tgt) ** 2)

        if tip_tgt is not None and tip_cur is not None:
            err_tip = np.asarray(tip_cur, dtype=float) - tip_tgt
            motion_dir = self.driver_shape_calib.get(finger, {}).get('motion_dir', None)
            if motion_dir is not None:
                scale = self._geometry_match_scale(geom_cur, geom_tgt)
                e_para = float(np.dot(err_tip, np.asarray(motion_dir, dtype=float))) / scale
                e_perp = float(np.linalg.norm(err_tip - float(np.dot(err_tip, np.asarray(motion_dir, dtype=float))) * np.asarray(motion_dir, dtype=float))) / scale
                cost += 0.55 * self.w_pose_match * self._huber_scalar(e_para, self.pose_delta / scale)
                cost += 0.10 * self.w_pose_match * self._huber_scalar(e_perp, 1.2 * self.pose_delta / scale)
            else:
                d_tip, d_tip_delta = self._scale_aware_point_distance(
                    'tip', tip_cur, tip_tgt, self.pose_delta, geom_cur, geom_tgt
                )
                cost += 0.30 * self.w_pose_match * self._huber_scalar(d_tip, d_tip_delta)

        root_align = float(
            1.0 - np.clip(np.dot(stats_cur['root_dir'], stats_tgt['root_dir']), -1.0, 1.0)
        )
        cost += 0.35 * self.w_chain_dir * (root_align ** 2)

        if tip_tgt is not None and tip_cur is not None:
            tip_rad_err, tip_rad_delta = self._scale_aware_tip_norm_error(
                tip_cur, tip_tgt, 0.6 * self.pose_delta, geom_cur, geom_tgt
            )
            cost += 6.0 * self.w_pose_match * self._huber_scalar(tip_rad_err, tip_rad_delta)

        for label, p_tgt in chain_tgt.items():
            if label not in sample.get('chain', {}):
                continue
            p_cur = np.asarray(sample['chain'][label], dtype=float)
            d, d_delta = self._scale_aware_point_distance(
                label, p_cur, p_tgt, 0.8 * self.pose_delta, geom_cur, geom_tgt
            )
            label_scale = {'j1': 0.20, 'j2': 0.45, 'j3': 0.70}.get(label, 0.35)
            cost += label_scale * self.w_chain_match * self._huber_scalar(d, d_delta)

        dirs_tgt = stats_tgt.get('dirs', [])
        dirs_cur = stats_cur.get('dirs', [])
        if len(dirs_tgt) > 0 and len(dirs_cur) > 0:
            last_align = float(1.0 - np.clip(np.dot(dirs_cur[-1], dirs_tgt[-1]), -1.0, 1.0))
            cost += 0.20 * self.w_chain_dir * (last_align ** 2)

        return float(cost)

    def _capture_finger_sample(self, finger: str, theta: np.ndarray) -> dict:
        local_tips = self._tip_local_positions_from_theta(theta)
        local_chain = self._chain_local_positions_from_theta(theta)
        tip = None if finger not in local_tips else np.asarray(local_tips[finger], dtype=float)
        chain = {
            label: np.asarray(p, dtype=float)
            for label, p in local_chain.get(finger, {}).items()
        }
        stats = self._finger_chain_stats(chain, tip_point=tip)
        return {
            'tip': None if tip is None else tip.copy(),
            'chain': {label: p.copy() for label, p in chain.items()},
            'stats': stats,
        }

    def _build_thumb_geom_table(self) -> list:
        yaw_idx = self.primary_idx[0]
        pitch_idx = self.primary_idx[1]
        yaw_vals = np.linspace(
            float(self.mimic_feasible_lower[yaw_idx]),
            float(self.mimic_feasible_upper[yaw_idx]),
            25,
        )
        pitch_vals = np.linspace(
            float(self.mimic_feasible_lower[pitch_idx]),
            float(self.mimic_feasible_upper[pitch_idx]),
            25,
        )
        table = []
        for yaw in yaw_vals:
            for pitch in pitch_vals:
                theta = self.theta_neutral.copy()
                theta[0] = float(yaw)
                theta[1] = float(pitch)
                sample = self._capture_finger_sample('thumb', theta)
                sample['theta2'] = np.asarray([yaw, pitch], dtype=float)
                table.append(sample)
        return table

    def _build_finger_geom_tables(self) -> dict:
        finger_to_theta_idx = {
            'index': 2,
            'middle': 3,
            'ring': 4,
            'pinky': 5,
        }
        out = {}
        for finger, theta_idx in finger_to_theta_idx.items():
            qidx = self.primary_idx[theta_idx]
            vals = np.linspace(
                float(self.mimic_feasible_lower[qidx]),
                float(self.mimic_feasible_upper[qidx]),
                65,
            )
            table = []
            for val in vals:
                theta = self.theta_neutral.copy()
                theta[theta_idx] = float(val)
                sample = self._capture_finger_sample(finger, theta)
                sample['theta'] = float(val)
                table.append(sample)
            out[finger] = table
        return out

    def _pack_geom_table(self, table: list, theta_key: str) -> dict:
        """Pack immutable lookup-table geometry once for vectorized per-frame scoring."""
        n = len(table)
        batch = {
            'theta': np.asarray([sample[theta_key] for sample in table], dtype=float),
            'tip': np.zeros((n, 3), dtype=float),
            'tip_valid': np.zeros(n, dtype=bool),
            'chain_points': np.zeros((n, len(FINGER_CHAIN_LABELS), 3), dtype=float),
            'chain_valid': np.zeros((n, len(FINGER_CHAIN_LABELS)), dtype=bool),
            'geom_points': np.zeros((n, len(FINGER_CHAIN_LABELS), 3), dtype=float),
            'geom_point_valid': np.zeros((n, len(FINGER_CHAIN_LABELS)), dtype=bool),
            'geom_valid': np.zeros(n, dtype=bool),
            'geom_scale': np.ones(n, dtype=float),
            'tip_norm_ratio': np.zeros(n, dtype=float),
            'tip_norm_ratio_valid': np.zeros(n, dtype=bool),
            'stats_valid': np.zeros(n, dtype=bool),
            'dirs': np.zeros((n, 3, 3), dtype=float),
            'dir_valid': np.zeros((n, 3), dtype=bool),
            'last_dir': np.zeros((n, 3), dtype=float),
            'last_dir_valid': np.zeros(n, dtype=bool),
            'angle_sum': np.zeros(n, dtype=float),
            'chain_len': np.zeros(n, dtype=float),
            'reach_ratio': np.zeros(n, dtype=float),
            'root_dir': np.zeros((n, 3), dtype=float),
        }
        for sample_idx, sample in enumerate(table):
            tip = sample.get('tip', None)
            if tip is not None:
                batch['tip'][sample_idx] = np.asarray(tip, dtype=float)
                batch['tip_valid'][sample_idx] = True
            chain = sample.get('chain', {})
            for label_idx, label in enumerate(FINGER_CHAIN_LABELS):
                if label in chain:
                    batch['chain_points'][sample_idx, label_idx] = np.asarray(chain[label], dtype=float)
                    batch['chain_valid'][sample_idx, label_idx] = True
            geom = self._normalized_finger_geometry(chain, tip_point=tip)
            if geom is not None:
                batch['geom_valid'][sample_idx] = True
                batch['geom_scale'][sample_idx] = float(geom['scale'])
                ratio = geom.get('tip_norm_ratio', None)
                if ratio is not None:
                    batch['tip_norm_ratio'][sample_idx] = float(ratio)
                    batch['tip_norm_ratio_valid'][sample_idx] = True
                for label_idx, label in enumerate(FINGER_CHAIN_LABELS):
                    if label in geom.get('points', {}):
                        batch['geom_points'][sample_idx, label_idx] = np.asarray(geom['points'][label], dtype=float)
                        batch['geom_point_valid'][sample_idx, label_idx] = True
            stats = sample.get('stats', None)
            if stats is None:
                continue
            batch['stats_valid'][sample_idx] = True
            batch['angle_sum'][sample_idx] = float(stats['angle_sum'])
            batch['chain_len'][sample_idx] = float(stats['chain_len'])
            batch['reach_ratio'][sample_idx] = float(stats['reach_ratio'])
            batch['root_dir'][sample_idx] = np.asarray(stats['root_dir'], dtype=float)
            dirs = stats.get('dirs', [])
            for dir_idx, direction in enumerate(dirs[:3]):
                batch['dirs'][sample_idx, dir_idx] = np.asarray(direction, dtype=float)
                batch['dir_valid'][sample_idx, dir_idx] = True
            if dirs:
                batch['last_dir'][sample_idx] = np.asarray(dirs[-1], dtype=float)
                batch['last_dir_valid'][sample_idx] = True
        return batch

    def _prepare_geom_target(self, tip_target_local, chain_target_local: dict) -> dict:
        tip = None if tip_target_local is None else np.asarray(tip_target_local, dtype=float)
        chain = {label: np.asarray(p, dtype=float) for label, p in (chain_target_local or {}).items()}
        return {
            'tip': tip,
            'chain': chain,
            'stats': self._finger_chain_stats(chain, tip_point=tip),
            'geom': self._normalized_finger_geometry(chain, tip_point=tip),
        }

    @staticmethod
    def _batch_geometry_match_scale(batch: dict, geom_tgt: dict | None) -> np.ndarray:
        if geom_tgt is None:
            return np.where(batch['geom_valid'], batch['geom_scale'], 1.0)
        target_scale = float(geom_tgt.get('scale', 0.0))
        return np.maximum(np.where(batch['geom_valid'], 0.5 * (batch['geom_scale'] + target_scale), target_scale), 1e-9)

    def _batch_point_distance(self, batch: dict, label: str, points_cur: np.ndarray, points_valid: np.ndarray, point_tgt: np.ndarray, delta_base: float, geom_tgt: dict | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = np.asarray(points_valid, dtype=bool)
        distances = np.linalg.norm(np.asarray(points_cur, dtype=float) - np.asarray(point_tgt, dtype=float).reshape(1, 3), axis=1)
        deltas = np.full(distances.shape, float(delta_base), dtype=float)
        label_idx = FINGER_CHAIN_LABELS.index(label)
        if geom_tgt is not None and label in geom_tgt.get('points', {}):
            normalized = valid & batch['geom_point_valid'][:, label_idx]
            distances[normalized] = np.linalg.norm(batch['geom_points'][normalized, label_idx] - np.asarray(geom_tgt['points'][label], dtype=float).reshape(1, 3), axis=1)
            scales = self._batch_geometry_match_scale(batch, geom_tgt)
            deltas[normalized] = float(delta_base) / scales[normalized]
        return distances, deltas, valid

    def _batch_tip_norm_error(self, batch: dict, tip_tgt: np.ndarray, delta_base: float, geom_tgt: dict | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = batch['tip_valid'].copy()
        errors = np.abs(np.linalg.norm(batch['tip'], axis=1) - float(np.linalg.norm(np.asarray(tip_tgt, dtype=float))))
        deltas = np.full(errors.shape, float(delta_base), dtype=float)
        target_ratio = None if geom_tgt is None else geom_tgt.get('tip_norm_ratio', None)
        if target_ratio is not None:
            normalized = valid & batch['tip_norm_ratio_valid']
            errors[normalized] = np.abs(batch['tip_norm_ratio'][normalized] - float(target_ratio))
            scales = self._batch_geometry_match_scale(batch, geom_tgt)
            deltas[normalized] = float(delta_base) / scales[normalized]
        return errors, deltas, valid

    def _batch_finger_curl_fraction(self, finger: str, batch: dict) -> np.ndarray:
        fractions = np.zeros(batch['stats_valid'].shape, dtype=float)
        if finger not in self.driver_shape_calib:
            return fractions
        calib = self.driver_shape_calib[finger]
        open_stats = calib['open']['stats']
        close_stats = calib['close']['stats']
        if open_stats is None or close_stats is None:
            return fractions
        s_angle = np.clip((batch['angle_sum'] - float(open_stats['angle_sum'])) / max(float(close_stats['angle_sum']) - float(open_stats['angle_sum']), 1e-9), 0.0, 1.0)
        s_reach = np.clip((float(open_stats['reach_ratio']) - batch['reach_ratio']) / max(float(open_stats['reach_ratio']) - float(close_stats['reach_ratio']), 1e-9), 0.0, 1.0)
        open_tip_ratio = calib['open'].get('tip_norm_ratio', None)
        close_tip_ratio = calib['close'].get('tip_norm_ratio', None)
        tip_ratio_valid = batch['tip_valid'] & (batch['chain_len'] > 1e-9)
        if open_tip_ratio is None or close_tip_ratio is None:
            s_tip = 0.5 * (s_angle + s_reach)
        else:
            tip_ratio = np.divide(np.linalg.norm(batch['tip'], axis=1), batch['chain_len'], out=np.zeros_like(batch['chain_len']), where=batch['chain_len'] > 1e-9)
            s_tip_direct = np.clip((float(open_tip_ratio) - tip_ratio) / max(float(open_tip_ratio) - float(close_tip_ratio), 1e-9), 0.0, 1.0)
            s_tip = np.where(tip_ratio_valid, s_tip_direct, 0.5 * (s_angle + s_reach))
        weights = (0.45, 0.35, 0.20) if finger == 'thumb' else (0.20, 0.55, 0.25)
        fractions[batch['stats_valid']] = (weights[0] * s_angle + weights[1] * s_reach + weights[2] * s_tip)[batch['stats_valid']]
        return fractions

    def _single_non_thumb_shape_costs(self, finger: str, batch: dict, target: dict) -> np.ndarray:
        costs = np.zeros(batch['stats_valid'].shape, dtype=float)
        stats_tgt = target['stats']
        if stats_tgt is None:
            return costs
        tip_tgt = target['tip']
        chain_tgt = target['chain']
        geom_tgt = target['geom']
        stats_valid = batch['stats_valid']
        if finger in ['middle', 'ring', 'pinky']:
            if tip_tgt is not None:
                distances, deltas, valid = self._batch_point_distance(batch, 'tip', batch['tip'], batch['tip_valid'], tip_tgt, 1.35 * self.pose_delta, geom_tgt)
                costs += np.where(valid, 0.08 * self.w_pose_match * self._huber_array(distances, deltas), 0.0)
                errors, deltas, valid = self._batch_tip_norm_error(batch, tip_tgt, 0.8 * self.pose_delta, geom_tgt)
                costs += np.where(valid, 2.0 * self.w_pose_match * self._huber_array(errors, deltas), 0.0)
            for label, point_tgt in chain_tgt.items():
                if label not in FINGER_CHAIN_LABELS:
                    continue
                label_idx = FINGER_CHAIN_LABELS.index(label)
                distances, deltas, valid = self._batch_point_distance(batch, label, batch['chain_points'][:, label_idx], batch['chain_valid'][:, label_idx], point_tgt, 0.95 * self.pose_delta, geom_tgt)
                label_scale = {'j1': 0.30, 'j2': 0.95, 'j3': 0.42}.get(label, 0.35)
                costs += np.where(valid, label_scale * self.w_chain_match * self._huber_array(distances, deltas), 0.0)
            for dir_idx, seg_scale in enumerate((0.35, 0.85)):
                if dir_idx >= len(stats_tgt.get('dirs', [])):
                    break
                valid = batch['dir_valid'][:, dir_idx]
                align = 1.0 - np.clip(np.sum(batch['dirs'][:, dir_idx] * np.asarray(stats_tgt['dirs'][dir_idx], dtype=float).reshape(1, 3), axis=1), -1.0, 1.0)
                costs += np.where(valid, seg_scale * self.w_chain_dir * align * align, 0.0)
            root_align = 1.0 - np.clip(np.sum(batch['root_dir'] * np.asarray(stats_tgt['root_dir'], dtype=float).reshape(1, 3), axis=1), -1.0, 1.0)
            reach_err = batch['reach_ratio'] - float(stats_tgt['reach_ratio'])
            angle_err = (batch['angle_sum'] - float(stats_tgt['angle_sum'])) / max(np.deg2rad(22.0), 1e-9)
            costs += self.w_chain_shape * (0.30 * angle_err * angle_err + 3.80 * reach_err * reach_err + 0.90 * root_align * root_align)
            costs[~stats_valid] = 0.0
            return costs
        s_tgt = self._finger_curl_fraction_from_geom(finger, stats_tgt, tip_tgt)
        s_cur = self._batch_finger_curl_fraction(finger, batch)
        costs = 2.0 * self.w_chain_shape * (s_cur - s_tgt) ** 2
        if tip_tgt is not None:
            valid = batch['tip_valid']
            err_tip = batch['tip'] - np.asarray(tip_tgt, dtype=float).reshape(1, 3)
            motion_dir = self.driver_shape_calib.get(finger, {}).get('motion_dir', None)
            if motion_dir is not None:
                motion = np.asarray(motion_dir, dtype=float)
                scales = self._batch_geometry_match_scale(batch, geom_tgt)
                projection = np.sum(err_tip * motion.reshape(1, 3), axis=1)
                e_para = projection / scales
                e_perp = np.linalg.norm(err_tip - projection[:, None] * motion.reshape(1, 3), axis=1) / scales
                costs += np.where(valid, 0.55 * self.w_pose_match * self._huber_array(e_para, self.pose_delta / scales), 0.0)
                costs += np.where(valid, 0.10 * self.w_pose_match * self._huber_array(e_perp, 1.2 * self.pose_delta / scales), 0.0)
            else:
                distances, deltas, valid = self._batch_point_distance(batch, 'tip', batch['tip'], valid, tip_tgt, self.pose_delta, geom_tgt)
                costs += np.where(valid, 0.30 * self.w_pose_match * self._huber_array(distances, deltas), 0.0)
        root_align = 1.0 - np.clip(np.sum(batch['root_dir'] * np.asarray(stats_tgt['root_dir'], dtype=float).reshape(1, 3), axis=1), -1.0, 1.0)
        costs += 0.35 * self.w_chain_dir * root_align * root_align
        if tip_tgt is not None:
            errors, deltas, valid = self._batch_tip_norm_error(batch, tip_tgt, 0.6 * self.pose_delta, geom_tgt)
            costs += np.where(valid, 6.0 * self.w_pose_match * self._huber_array(errors, deltas), 0.0)
        for label, point_tgt in chain_tgt.items():
            if label not in FINGER_CHAIN_LABELS:
                continue
            label_idx = FINGER_CHAIN_LABELS.index(label)
            distances, deltas, valid = self._batch_point_distance(batch, label, batch['chain_points'][:, label_idx], batch['chain_valid'][:, label_idx], point_tgt, 0.8 * self.pose_delta, geom_tgt)
            label_scale = {'j1': 0.20, 'j2': 0.45, 'j3': 0.70}.get(label, 0.35)
            costs += np.where(valid, label_scale * self.w_chain_match * self._huber_array(distances, deltas), 0.0)
        if stats_tgt.get('dirs', []):
            valid = batch['last_dir_valid']
            last_align = 1.0 - np.clip(np.sum(batch['last_dir'] * np.asarray(stats_tgt['dirs'][-1], dtype=float).reshape(1, 3), axis=1), -1.0, 1.0)
            costs += np.where(valid, 0.20 * self.w_chain_dir * last_align * last_align, 0.0)
        costs[~stats_valid] = 0.0
        return costs

    def _single_finger_geom_costs(self, finger: str, batch: dict, target: dict) -> np.ndarray:
        if finger != 'thumb':
            return self._single_non_thumb_shape_costs(finger, batch, target)
        costs = np.zeros(batch['stats_valid'].shape, dtype=float)
        tip_tgt = target['tip']
        chain_tgt = target['chain']
        if tip_tgt is None and not chain_tgt:
            return costs
        geom_tgt = target['geom']
        if tip_tgt is not None:
            distances, deltas, valid = self._batch_point_distance(batch, 'tip', batch['tip'], batch['tip_valid'], tip_tgt, self.pose_delta, geom_tgt)
            costs += np.where(valid, self.w_pose_match * self._huber_array(distances, deltas), 0.0)
        for label, point_tgt in chain_tgt.items():
            if label not in FINGER_CHAIN_LABELS:
                continue
            label_idx = FINGER_CHAIN_LABELS.index(label)
            distances, deltas, valid = self._batch_point_distance(batch, label, batch['chain_points'][:, label_idx], batch['chain_valid'][:, label_idx], point_tgt, self.pose_delta, geom_tgt)
            label_scale = {'j1': 0.45, 'j2': 0.70, 'j3': 0.95}.get(label, 0.60)
            costs += np.where(valid, self.w_chain_match * 1.10 * label_scale * self._huber_array(distances, deltas), 0.0)
        stats_tgt = target['stats']
        if stats_tgt is not None:
            for dir_idx, direction_tgt in enumerate(stats_tgt.get('dirs', [])[:3]):
                valid = batch['dir_valid'][:, dir_idx]
                align = 1.0 - np.sum(batch['dirs'][:, dir_idx] * np.asarray(direction_tgt, dtype=float).reshape(1, 3), axis=1)
                costs += np.where(valid, self.w_chain_dir * 1.20 * (0.45, 0.75, 1.00)[dir_idx] * align * align, 0.0)
            valid = batch['stats_valid']
            angle_err = (batch['angle_sum'] - float(stats_tgt['angle_sum'])) / max(np.deg2rad(28.0), 1e-9)
            reach_err = batch['reach_ratio'] - float(stats_tgt['reach_ratio'])
            root_align = 1.0 - np.clip(np.sum(batch['root_dir'] * np.asarray(stats_tgt['root_dir'], dtype=float).reshape(1, 3), axis=1), -1.0, 1.0)
            shape_cost = self.w_chain_shape * 1.30 * (1.35 * angle_err * angle_err + 2.60 * reach_err * reach_err + 0.55 * root_align * root_align)
            costs += np.where(valid, shape_cost, 0.0)
        return costs


    def _infer_thumb_geom_reference(self, tip_targets_local: dict, chain_targets_local: dict) -> np.ndarray | None:
        tip_tgt = tip_targets_local.get('thumb', None)
        chain_tgt = chain_targets_local.get('thumb', {})
        if tip_tgt is None and not chain_tgt:
            return None
        if not self.thumb_geom_table:
            return None

        target = self._prepare_geom_target(tip_tgt, chain_tgt)
        costs = self._single_finger_geom_costs('thumb', self.thumb_geom_batch, target)
        best_idx = int(np.argmin(costs))
        seed = np.asarray(self.thumb_geom_batch['theta'][best_idx], dtype=float)
        seed = self._thumb_distal_reference(seed, target)
        yaw_idx = self.primary_idx[0]
        pitch_idx = self.primary_idx[1]
        seed[0] = np.clip(seed[0], self.mimic_feasible_lower[yaw_idx], self.mimic_feasible_upper[yaw_idx])
        seed[1] = np.clip(seed[1], self.mimic_feasible_lower[pitch_idx], self.mimic_feasible_upper[pitch_idx])
        return seed

    def _thumb_distal_reference(self, seed: np.ndarray, target: dict) -> np.ndarray:
        tip_tgt = target['tip']
        if tip_tgt is None or not self.thumb_geom_table:
            return np.asarray(seed, dtype=float)
        batch = self.thumb_geom_batch
        chain_tgt = target['chain']
        weighted_distances = np.where(batch['tip_valid'], np.linalg.norm(batch['tip'] - np.asarray(tip_tgt, dtype=float).reshape(1, 3), axis=1), 0.0)
        weight_sums = batch['tip_valid'].astype(float)
        for label, weight in (('j3', 0.65), ('j2', 0.15)):
            if label not in chain_tgt:
                continue
            label_idx = FINGER_CHAIN_LABELS.index(label)
            valid = batch['chain_valid'][:, label_idx]
            weighted_distances += np.where(valid, weight * np.linalg.norm(batch['chain_points'][:, label_idx] - np.asarray(chain_tgt[label], dtype=float).reshape(1, 3), axis=1), 0.0)
            weight_sums += weight * valid.astype(float)
        scores = np.divide(weighted_distances, weight_sums, out=np.full(weighted_distances.shape, np.inf), where=weight_sums > 1e-9)
        seed_arr = np.asarray(seed, dtype=float)
        seed_idx = int(np.argmin(np.linalg.norm(batch['theta'] - seed_arr.reshape(1, 2), axis=1)))
        seed_score = float(scores[seed_idx])
        if scores.size == 0 or not np.any(np.isfinite(scores)):
            return seed_arr
        best_idx = int(np.nanargmin(scores))
        best_score = float(scores[best_idx])
        if not np.isfinite(seed_score) or best_score < seed_score - 0.006:
            return np.asarray(batch['theta'][best_idx], dtype=float)
        return seed_arr

    def _infer_single_finger_driver(self, finger: str, theta_idx: int, tip_targets_local: dict, chain_targets_local: dict) -> float | None:
        tip_tgt = tip_targets_local.get(finger, None)
        chain_tgt = chain_targets_local.get(finger, {})
        if tip_tgt is None and not chain_tgt:
            return None
        table = self.finger_geom_tables.get(finger, [])
        if not table:
            if finger != 'thumb':
                return self._driver_theta_from_target_geom(finger, tip_tgt, chain_tgt)
            return None

        batch = self.finger_geom_batches[finger]
        target = self._prepare_geom_target(tip_tgt, chain_tgt)
        costs = self._single_finger_geom_costs(finger, batch, target)
        best_idx = int(np.argmin(costs))
        seed = float(batch['theta'][best_idx])
        qidx = self.primary_idx[theta_idx]
        theta_out = float(np.clip(seed, self.mimic_feasible_lower[qidx], self.mimic_feasible_upper[qidx]))
        guard = self._support_driver_guard(finger, batch, target, costs)
        if guard is not None:
            theta_out = float((1.0 - guard['relax']) * theta_out + guard['relax'] * guard['preferred_theta'])
        return theta_out

    def _support_driver_guard(self, finger: str, batch: dict, target: dict, total_costs: np.ndarray) -> dict | None:
        """Bias support fingers back toward reachable geometry when the human chain is not 1-DoF compatible."""
        if finger not in ['middle', 'ring', 'pinky']:
            return None
        if target['tip'] is None:
            return None
        table = self.finger_geom_tables.get(finger, [])
        if not table:
            return None
        tip_errs = np.linalg.norm(batch['tip'] - np.asarray(target['tip'], dtype=float).reshape(1, 3), axis=1)
        if total_costs.size == 0 or tip_errs.size == 0:
            return None

        best_total_idx = int(np.argmin(total_costs))
        best_tip_idx = int(np.argmin(tip_errs))
        theta_total = float(batch['theta'][best_total_idx])
        theta_tip = float(batch['theta'][best_tip_idx])
        overclose = max(theta_total - theta_tip, 0.0)
        tip_gap = max(float(tip_errs[best_total_idx] - tip_errs[best_tip_idx]), 0.0)
        tip_err_total = float(tip_errs[best_total_idx])

        overclose_score = np.clip(
            (overclose - np.deg2rad(18.0)) / max(np.deg2rad(30.0), 1e-9),
            0.0,
            1.0,
        )
        tip_gap_score = np.clip((tip_gap - 0.012) / 0.025, 0.0, 1.0)
        abs_err_score = np.clip((tip_err_total - 0.035) / 0.030, 0.0, 1.0)
        relax = float(overclose_score * max(tip_gap_score, abs_err_score))
        if relax <= 1e-6:
            return None

        return {
            'theta_total': theta_total,
            'theta_tip': theta_tip,
            'preferred_theta': float((1.0 - relax) * theta_total + relax * theta_tip),
            'relax': relax,
            'tip_gap': tip_gap,
            'tip_err_total': tip_err_total,
            'tip_err_best': float(tip_errs[best_tip_idx]),
        }

    def _infer_geom_reference(self, tip_targets_local: dict, chain_targets_local: dict) -> np.ndarray | None:
        theta_ref = self.theta_neutral.copy()
        has_any = False

        thumb_ref = self._infer_thumb_geom_reference(tip_targets_local, chain_targets_local)
        if thumb_ref is not None:
            theta_ref[0] = float(thumb_ref[0])
            theta_ref[1] = float(thumb_ref[1])
            has_any = True

        finger_to_theta_idx = {
            'index': 2,
            'middle': 3,
            'ring': 4,
            'pinky': 5,
        }
        for finger, theta_idx in finger_to_theta_idx.items():
            theta_val = self._infer_single_finger_driver(finger, theta_idx, tip_targets_local, chain_targets_local)
            if theta_val is None:
                continue
            theta_ref[theta_idx] = float(theta_val)
            has_any = True

        if not has_any:
            return None
        return theta_ref

    def _apply_theta(self, q: np.ndarray, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float).reshape(-1)
        for idx, val in zip(self.primary_idx, theta):
            q[idx] = val

        for source_q, target_q, multiplier, offset in self.mimic_couplings:
            q[target_q] = q[source_q] * multiplier + offset

    def _build_neutral_prior(self) -> np.ndarray:
        theta = []
        for idx in self.primary_idx:
            lo = float(self.mimic_feasible_lower[idx])
            hi = float(self.mimic_feasible_upper[idx])
            theta.append(0.5 * (lo + hi))
        return np.asarray(theta, dtype=float)

    def _build_hand_rest_prior(self) -> np.ndarray:
        theta = self._build_neutral_prior()
        for finger, theta_idx in [('index', 2), ('middle', 3), ('ring', 4), ('pinky', 5)]:
            if finger in self.driver_curl_calib:
                theta[theta_idx] = float(self.driver_curl_calib[finger][0])
        return np.asarray(theta, dtype=float)

    def reset_temporal_state(self, theta_seed: np.ndarray | None = None):
        theta = self.theta_neutral.copy() if theta_seed is None else np.asarray(theta_seed, dtype=float).reshape(-1)
        if theta.shape[0] != len(self.primary_idx):
            raise ValueError("theta_seed must match number of primary driver joints")
        self.theta_prev = theta.copy()
        self.theta_prev2 = theta.copy()
        self.theta_shape_ref_prev = theta.copy()
        self.num_solves = 0
        self.tip_targets_local_prev = None
        self.chain_targets_local_prev = None

    def extract_theta_from_q(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(-1)
        return np.asarray([q[idx] for idx in self.primary_idx], dtype=float)

    def _advance_temporal_state_from_q(self, q: np.ndarray) -> np.ndarray:
        theta = self.extract_theta_from_q(q)
        if self.num_solves > 0:
            self.theta_prev2 = self.theta_prev.copy()
        else:
            self.theta_prev2 = theta.copy()
        self.theta_prev = theta.copy()
        self.theta_shape_ref_prev = theta.copy()
        self.num_solves = max(int(self.num_solves) + 1, 1)
        return theta

    @staticmethod
    def _copy_local_target_dict(local_targets: dict | None) -> dict | None:
        if local_targets is None:
            return None
        out = {}
        for key, value in local_targets.items():
            if isinstance(value, dict):
                out[key] = {
                    sub_key: np.asarray(sub_val, dtype=float).copy()
                    for sub_key, sub_val in value.items()
                }
            else:
                out[key] = np.asarray(value, dtype=float).copy()
        return out

    def _update_target_local_state(self, tip_targets_local: dict | None, chain_targets_local: dict | None):
        self.tip_targets_local_prev = self._copy_local_target_dict(tip_targets_local)
        self.chain_targets_local_prev = self._copy_local_target_dict(chain_targets_local)

    def _target_hold_alpha(
        self,
        tip_targets_local: dict,
        chain_targets_local: dict,
    ) -> float:
        if self.tip_targets_local_prev is None and self.chain_targets_local_prev is None:
            return 0.0

        deltas = []
        for finger, p_cur in tip_targets_local.items():
            p_prev = (self.tip_targets_local_prev or {}).get(finger, None)
            if p_prev is None:
                continue
            deltas.append(float(np.linalg.norm(np.asarray(p_cur, dtype=float) - np.asarray(p_prev, dtype=float))))
        for finger, chain_cur in chain_targets_local.items():
            chain_prev = (self.chain_targets_local_prev or {}).get(finger, {})
            for label, p_cur in chain_cur.items():
                p_prev = chain_prev.get(label, None)
                if p_prev is None:
                    continue
                deltas.append(float(np.linalg.norm(np.asarray(p_cur, dtype=float) - np.asarray(p_prev, dtype=float))))
        if not deltas:
            return 0.0

        deltas = np.asarray(deltas, dtype=float)
        mean_delta = float(np.mean(deltas))
        max_delta = float(np.max(deltas))
        mean_score = float(np.clip((0.0025 - mean_delta) / 0.0025, 0.0, 1.0))
        max_score = float(np.clip((0.0050 - max_delta) / 0.0050, 0.0, 1.0))
        coverage_score = float(np.clip((float(len(deltas)) - 3.0) / 5.0, 0.0, 1.0))
        return float(coverage_score * min(mean_score, max_score))

    def _select_stage2_target_package(self, targets: dict):
        side_key = self.side.lower()
        return (
            targets.get(
                f"{side_key}_fingers_tips_true",
                None,
            )
            or {},
            targets.get(
                f"{side_key}_fingers_chain_true",
                None,
            )
            or {},
        )

    def _select_stage2_shape_frame(self, targets: dict):
        side_key = self.side.lower()
        return self._first_pose(targets, f"{side_key}_wrist_ref")

    @staticmethod
    def _first_pose(targets: dict, *keys: str):
        for key in keys:
            frame = targets.get(key, None)
            if frame is None:
                continue
            frame = np.asarray(frame, dtype=float)
            if frame.shape == (4, 4) and np.all(np.isfinite(frame)):
                return frame
        return None

    def _thumb_support_depth_context(
        self,
        targets: dict,
        tip_targets_local: dict,
        chain_targets_local: dict,
    ) -> dict | None:
        side_key = self.side.lower()
        palm_local = targets.get(f"{side_key}_palm_proxy_local", None)
        if palm_local is None:
            return None
        palm_local = np.asarray(palm_local, dtype=float).reshape(3)

        support_points = []
        support_weights = []
        for finger, weight in (
            ("index", 1.00),
            ("middle", 0.95),
            ("ring", 0.90),
            ("pinky", 0.80),
        ):
            p = tip_targets_local.get(finger, None)
            if p is None:
                continue
            support_points.append(np.asarray(p, dtype=float))
            support_weights.append(float(weight))
        if len(support_points) < 3:
            return None

        support_weights = np.asarray(support_weights, dtype=float)
        support_pts = np.stack(support_points, axis=0)
        support_centroid = np.sum(support_pts * support_weights[:, None], axis=0) / max(float(np.sum(support_weights)), 1e-9)
        closure_vec = np.asarray(support_centroid, dtype=float) - palm_local
        support_depth = float(np.linalg.norm(closure_vec))
        if support_depth < 0.085:
            return None
        closure_dir = closure_vec / max(support_depth, 1e-9)

        thumb_targets = {}
        thumb_weights = {"thumb": 0.55, "j3": 0.30, "j2": 0.15}
        thumb_tip = tip_targets_local.get("thumb", None)
        if thumb_tip is not None:
            thumb_targets["thumb"] = float(np.dot(np.asarray(thumb_tip, dtype=float) - palm_local, closure_dir))
        thumb_chain = chain_targets_local.get("thumb", {})
        for label in ("j3", "j2"):
            p = thumb_chain.get(label, None)
            if p is None:
                continue
            thumb_targets[label] = float(np.dot(np.asarray(p, dtype=float) - palm_local, closure_dir))
        thumb_targets = {label: depth for label, depth in thumb_targets.items() if depth > 1e-4}
        if not thumb_targets:
            return None

        thumb_tip_depth = float(thumb_targets.get("thumb", max(thumb_targets.values())))
        support_score = float(np.clip((support_depth - 0.085) / 0.055, 0.0, 1.0))
        thumb_score = float(np.clip((thumb_tip_depth - 0.055) / 0.035, 0.0, 1.0))
        alpha = float(support_score * max(thumb_score, 0.45))
        if alpha <= 1e-4:
            return None

        return {
            "alpha": alpha,
            "closure_dir": closure_dir,
            "palm_local": palm_local,
            "support_depth": support_depth,
            "thumb_depth_targets": thumb_targets,
            "thumb_depth_weights": thumb_weights,
        }

    def _thumb_support_pitch_reference(
        self,
        yaw_ref: float,
        pitch_ref: float,
        support_ctx: dict | None,
    ) -> float | None:
        if support_ctx is None:
            return None

        pitch_idx = self.primary_idx[1]
        lo = float(self.mimic_feasible_lower[pitch_idx])
        hi = float(self.mimic_feasible_upper[pitch_idx])
        pitch_seed = float(np.clip(pitch_ref, lo, hi))
        palm_local = np.asarray(support_ctx["palm_local"], dtype=float).reshape(3)
        closure_dir = np.asarray(support_ctx["closure_dir"], dtype=float).reshape(3)
        target_depths = dict(support_ctx["thumb_depth_targets"])
        target_weights = dict(support_ctx["thumb_depth_weights"])
        support_depth = float(support_ctx["support_depth"])

        def _score_pitch_candidate(pitch_val: float) -> float:
            pitch_val = float(pitch_val)
            theta = self.theta_neutral.copy()
            theta[0] = float(yaw_ref)
            theta[1] = pitch_val
            sample = self._capture_finger_sample("thumb", theta)
            cost = 0.0

            for label, depth_tgt in target_depths.items():
                if label == "thumb":
                    p_cur = sample.get("tip", None)
                else:
                    p_cur = sample.get("chain", {}).get(label, None)
                if p_cur is None:
                    continue
                depth_cur = float(np.dot(np.asarray(p_cur, dtype=float) - palm_local, closure_dir))
                cost += float(target_weights.get(label, 0.0)) * ((depth_cur - float(depth_tgt)) ** 2)

            tip_cur = sample.get("tip", None)
            if tip_cur is not None:
                tip_depth = float(np.dot(np.asarray(tip_cur, dtype=float) - palm_local, closure_dir))
                overwrap = max(tip_depth - support_depth, 0.0)
                cost += 0.20 * (overwrap ** 2)

            pitch_span = max(hi - lo, 1e-9)
            cost += 0.002 * (((pitch_val - pitch_seed) / pitch_span) ** 2)
            return float(cost)

        grid = np.linspace(lo, hi, 25, dtype=float)
        grid_costs = np.asarray([_score_pitch_candidate(float(pitch)) for pitch in grid], dtype=float)
        return float(grid[int(np.argmin(grid_costs))])

    def _support_closure_thumb_reference(self, theta_ref: np.ndarray) -> tuple[float | None, float]:
        theta_ref = np.asarray(theta_ref, dtype=float).reshape(-1)
        closure_fracs = []
        for finger, theta_idx in [('index', 2), ('middle', 3), ('ring', 4), ('pinky', 5)]:
            if finger not in self.driver_curl_calib or theta_idx >= theta_ref.shape[0]:
                continue
            th_open, th_close = self.driver_curl_calib[finger]
            denom = float(th_close) - float(th_open)
            if abs(denom) < 1e-9:
                continue
            closure_fracs.append(float(np.clip((float(theta_ref[theta_idx]) - float(th_open)) / denom, 0.0, 1.0)))
        if len(closure_fracs) < 3:
            return None, 0.0

        closure = float(np.mean(closure_fracs))
        alpha = float(np.clip((closure - 0.55) / 0.25, 0.0, 1.0))
        if alpha <= 1e-6:
            return None, 0.0

        pitch_idx = self.primary_idx[1]
        lo = float(self.mimic_feasible_lower[pitch_idx])
        hi = float(self.mimic_feasible_upper[pitch_idx])
        pitch_ref = lo + 0.33 * (hi - lo)
        return float(pitch_ref), alpha

    def _tip_local_positions_from_q(self, q: np.ndarray) -> dict:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        M_palm = self.data.oMf[self.palm_id]
        R_palm = M_palm.rotation
        p_palm = M_palm.translation
        out = {}
        for finger, fid in self.tip_ids.items():
            M_tip = self.data.oMf[fid]
            p_tip = M_tip.translation.copy() + M_tip.rotation @ self.tip_local_offsets.get(finger, np.zeros(3, dtype=float))
            out[finger] = R_palm.T @ (p_tip - p_palm)
        return out

    def _tip_local_positions_from_theta(self, theta: np.ndarray) -> dict:
        q = pin.neutral(self.model)
        self._apply_theta(q, theta)
        return self._tip_local_positions_from_q(q)

    def _chain_world_points_from_current(self) -> dict:
        out = {}
        for finger, frames in self.chain_frame_ids.items():
            pts = {}
            if 'j1' in frames:
                pts['j1'] = self.data.oMf[frames['j1']].translation.copy()
            if 'j2' in frames:
                pts['j2'] = self.data.oMf[frames['j2']].translation.copy()
            tip_world = None
            if finger in self.tip_ids:
                M_tip = self.data.oMf[self.tip_ids[finger]]
                tip_world = M_tip.translation.copy() + M_tip.rotation @ self.tip_local_offsets.get(finger, np.zeros(3, dtype=float))
                pts['tip'] = tip_world
            if finger == 'thumb':
                if 'j3' in frames:
                    pts['j3'] = self.data.oMf[frames['j3']].translation.copy()
            elif 'j2' in pts and tip_world is not None:
                pts['j3'] = pts['j2'] + 0.55 * (tip_world - pts['j2'])
            if pts:
                out[finger] = pts
        return out

    def _chain_local_positions_from_q(self, q: np.ndarray) -> dict:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        M_palm = self.data.oMf[self.palm_id]
        R_palm = M_palm.rotation
        p_palm = M_palm.translation
        world_pts = self._chain_world_points_from_current()
        out = {}
        for finger, chain in world_pts.items():
            chain_local = {}
            for label, p in chain.items():
                chain_local[label] = R_palm.T @ (np.asarray(p, dtype=float) - p_palm)
            out[finger] = chain_local
        return out

    def _chain_local_positions_from_theta(self, theta: np.ndarray) -> dict:
        q = pin.neutral(self.model)
        self._apply_theta(q, theta)
        return self._chain_local_positions_from_q(q)

    def _pack_feature(self, local_tips: dict, local_chain: dict | None = None):
        feat = []
        mask = []
        tip_scale = self._mean_tip_radius(local_tips)
        for finger in self.bc_fingers:
            p = local_tips.get(finger, None)
            if p is None:
                feat.extend([0.0, 0.0, 0.0])
                mask.extend([0.0, 0.0, 0.0])
            else:
                p = np.asarray(p, dtype=float)
                n = float(np.linalg.norm(p))
                feat.extend((p / max(n, 1e-9)).tolist())
                mask.extend([1.0, 1.0, 1.0])
            chain_pts = {} if local_chain is None else local_chain.get(finger, {})
            stats = self._finger_chain_stats(chain_pts, tip_point=p)
            if stats is None:
                feat.extend([0.0, 0.0, 0.0])
                mask.extend([0.0, 0.0, 0.0])
                for _ in range(3):
                    feat.extend([0.0, 0.0, 0.0])
                    mask.extend([0.0, 0.0, 0.0])
                feat.extend([0.0, 0.0])
                mask.extend([0.0, 0.0])
            else:
                feat.extend(np.asarray(stats['root_dir'], dtype=float).tolist())
                mask.extend([1.0, 1.0, 1.0])
                for i in range(3):
                    if i < len(stats['dirs']):
                        feat.extend(np.asarray(stats['dirs'][i], dtype=float).tolist())
                        mask.extend([1.0, 1.0, 1.0])
                    else:
                        feat.extend([0.0, 0.0, 0.0])
                        mask.extend([0.0, 0.0, 0.0])
                feat.extend([float(stats['angle_sum']), float(stats['reach_ratio'])])
                mask.extend([1.0, 1.0])
        for finger_a, finger_b in self.bc_pairs:
            pa = local_tips.get(finger_a, None)
            pb = local_tips.get(finger_b, None)
            if pa is None or pb is None:
                feat.append(0.0)
                mask.append(0.0)
            else:
                feat.append(float(np.linalg.norm(np.asarray(pa) - np.asarray(pb)) / tip_scale))
                mask.append(1.0)
        return np.asarray(feat, dtype=float), np.asarray(mask, dtype=float)

    def _build_bc_library(self):
        levels = [0.15, 0.50, 0.85]
        all_fracs = [levels, levels, levels, levels, levels, levels]
        thetas = []
        feats = []
        for fracs in product(*all_fracs):
            theta = np.zeros(len(self.primary_idx), dtype=float)
            for i, (idx, frac) in enumerate(zip(self.primary_idx, fracs)):
                lo = float(self.mimic_feasible_lower[idx])
                hi = float(self.mimic_feasible_upper[idx])
                theta[i] = lo + float(frac) * (hi - lo)
            local_tips = self._tip_local_positions_from_theta(theta)
            local_chain = self._chain_local_positions_from_theta(theta)
            feat, _ = self._pack_feature(local_tips, local_chain)
            thetas.append(theta)
            feats.append(feat)
        return np.asarray(thetas, dtype=float), np.asarray(feats, dtype=float)

    def _pose_imitation_cost_from_local_tips(
        self,
        pts_local: dict,
        chain_local: dict,
        tip_targets_local: dict,
        chain_targets_local: dict,
        pose_dirs_tgt: dict,
        pose_pairs_tgt,
    ) -> float:
        cost = 0.0
        tip_scale_cur = self._mean_tip_radius(pts_local)
        for finger in self.bc_fingers:
            if finger not in pts_local or finger not in tip_targets_local:
                continue
            if finger != 'thumb':
                continue
            e = np.asarray(pts_local[finger], dtype=float) - np.asarray(tip_targets_local[finger], dtype=float)
            d = float(np.linalg.norm(e))
            finger_scale = 1.0
            cost += self.w_pose_match * finger_scale * self._huber_scalar(d, self.pose_delta)

        for finger, chain_tgt in chain_targets_local.items():
            chain_cur = chain_local.get(finger, {})
            if finger != 'thumb':
                sample = {
                    'tip': None if finger not in pts_local else np.asarray(pts_local[finger], dtype=float),
                    'chain': {
                        label: np.asarray(p, dtype=float)
                        for label, p in chain_cur.items()
                    },
                    'stats': self._finger_chain_stats(chain_cur, tip_point=pts_local.get(finger, None)),
                }
                cost += self._single_non_thumb_shape_cost(
                    finger,
                    sample,
                    tip_targets_local.get(finger, None),
                    chain_tgt,
                )
                continue
            stats_tgt = self._finger_chain_stats(chain_tgt, tip_point=tip_targets_local.get(finger, None))
            for label, p_tgt in chain_tgt.items():
                if label not in chain_cur:
                    continue
                e = np.asarray(chain_cur[label], dtype=float) - np.asarray(p_tgt, dtype=float)
                d = float(np.linalg.norm(e))
                label_scale = {'j1': 0.45, 'j2': 0.70, 'j3': 0.95}.get(label, 0.60)
                if label == 'j3' and 'j3' not in self.chain_frame_ids.get(finger, {}):
                    label_scale *= 0.15
                finger_scale = 1.10
                cost += self.w_chain_match * finger_scale * label_scale * self._huber_scalar(d, self.pose_delta)
            stats_cur = self._finger_chain_stats(chain_cur, tip_point=pts_local.get(finger, None))
            if stats_tgt is not None and stats_cur is not None:
                n_seg = min(len(stats_tgt['dirs']), len(stats_cur['dirs']))
                for i in range(n_seg):
                    seg_scale = [0.45, 0.75, 1.00][min(i, 2)]
                    finger_scale = 1.20
                    cost += self.w_chain_dir * finger_scale * seg_scale * float(
                        (1.0 - np.dot(stats_cur['dirs'][i], stats_tgt['dirs'][i])) ** 2
                    )
                angle_scale = np.deg2rad(28.0)
                angle_err = float((stats_cur['angle_sum'] - stats_tgt['angle_sum']) / max(angle_scale, 1e-9))
                reach_err = float(stats_cur['reach_ratio'] - stats_tgt['reach_ratio'])
                root_align = float(
                    1.0 - np.clip(np.dot(stats_cur['root_dir'], stats_tgt['root_dir']), -1.0, 1.0)
                )
                shape_scale = 1.30
                cost += self.w_chain_shape * shape_scale * (
                    1.35 * (angle_err ** 2) + 2.60 * (reach_err ** 2) + 0.55 * (root_align ** 2)
                )

        for finger in self.bc_fingers:
            if finger not in pts_local or finger not in pose_dirs_tgt:
                continue
            if finger != 'thumb':
                continue
            p_loc = np.asarray(pts_local[finger], dtype=float)
            n_r = float(np.linalg.norm(p_loc))
            if n_r <= 1e-6:
                continue
            dir_scale = 1.00
            d_r = p_loc / n_r
            cost += self.w_pose_dir * dir_scale * float((1.0 - np.dot(d_r, pose_dirs_tgt[finger])) ** 2)

        for finger_a, finger_b, d_tgt in pose_pairs_tgt:
            if 'thumb' not in (finger_a, finger_b):
                continue
            if finger_a not in pts_local or finger_b not in pts_local:
                continue
            d_act = float(
                np.linalg.norm(np.asarray(pts_local[finger_a]) - np.asarray(pts_local[finger_b])) / max(tip_scale_cur, 1e-6)
            )
            cost += self.w_pose_shape * self._huber_scalar(d_act - d_tgt, self.pose_delta)

        return float(cost)


    def _bc_library_seed(self, target_local_tips: dict, target_local_chain: dict) -> np.ndarray:
        if len(target_local_tips) == 0 or len(self.bc_library_thetas) == 0:
            return self.theta_neutral.copy()
        feat_tgt, mask_tgt = self._pack_feature(target_local_tips, target_local_chain)
        w = mask_tgt.reshape(1, -1)
        diff = (self.bc_library_feats - feat_tgt.reshape(1, -1)) * w
        denom = max(float(np.sum(mask_tgt)), 1e-8)
        d2 = np.sum(diff * diff, axis=1) / denom
        k = min(self.bc_blend_k, len(d2))
        topk = np.argpartition(d2, k - 1)[:k]
        d2_top = d2[topk]
        d2_min = float(np.min(d2_top))
        weights = np.exp(-(d2_top - d2_min) / max(self.bc_blend_temp, 1e-8))
        weights = weights / max(float(np.sum(weights)), 1e-8)
        theta_seed = np.sum(self.bc_library_thetas[topk] * weights[:, None], axis=0)
        return np.asarray(theta_seed, dtype=float)

    def _shape_reference_cost(
        self,
        theta: np.ndarray,
        tip_targets_local: dict,
        chain_targets_local: dict,
        pose_dirs_tgt: dict,
        pose_pairs_tgt,
    ) -> float:
        theta = np.asarray(theta, dtype=float)
        cost = self._pose_imitation_cost_from_local_tips(
            self._tip_local_positions_from_theta(theta),
            self._chain_local_positions_from_theta(theta),
            tip_targets_local,
            chain_targets_local,
            pose_dirs_tgt,
            pose_pairs_tgt,
        )
        d_ctr = theta - self.theta_neutral
        cost += 0.08 * self.w_joint_center * float(np.dot(d_ctr, d_ctr))
        return float(cost)

    def _local_tip_errors(self, theta: np.ndarray, tip_targets_local: dict) -> tuple[float, float]:
        tips = self._tip_local_positions_from_theta(theta)
        all_errs = []
        pinch_errs = []
        for finger, p_tgt in tip_targets_local.items():
            if finger not in tips or p_tgt is None:
                continue
            err = float(np.linalg.norm(np.asarray(tips[finger], dtype=float) - np.asarray(p_tgt, dtype=float)))
            all_errs.append(err)
            if finger in ['thumb', 'index']:
                pinch_errs.append(err)
        all_mean = float(np.mean(all_errs)) if all_errs else float('inf')
        pinch_mean = float(np.mean(pinch_errs)) if pinch_errs else float('inf')
        return all_mean, pinch_mean

    def _finger_active_velocity_indices(self) -> np.ndarray:
        q_idx = np.concatenate(
            [
                np.asarray(self.primary_idx, dtype=int),
                np.asarray(self.mimic_q_indices, dtype=int),
            ],
            axis=0,
        )
        v_ids = []
        for q_i in sorted(set(int(v) for v in q_idx.tolist())):
            if 0 <= q_i < self.q_to_v.size and int(self.q_to_v[q_i]) >= 0:
                v_ids.append(int(self.q_to_v[q_i]))
        return np.asarray(sorted(set(v_ids)), dtype=int)

    def _finger_max_step(self, active_v: np.ndarray, *, fine: bool) -> np.ndarray:
        active_v = np.asarray(active_v, dtype=int).reshape(-1)
        out = np.full((active_v.size,), 0.085 if fine else 0.140, dtype=float)
        primary_set = set(int(v) for v in self.primary_idx)
        for local_i, v_idx in enumerate(active_v):
            q_idx = int(self.v_to_q[int(v_idx)]) if int(v_idx) < self.v_to_q.size else -1
            if q_idx in primary_set:
                theta_i = self.primary_idx.index(q_idx)
                out[local_i] = float((0.080 if fine else 0.135) * (1.10 if theta_i <= 2 else 1.0))
        return out

    def _q_bounds_from_theta_bounds(self, theta_bounds: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        q_lower = self.mimic_feasible_lower.copy()
        q_upper = self.mimic_feasible_upper.copy()
        for q_idx, (lo, hi) in zip(self.primary_idx, theta_bounds):
            q_lower[int(q_idx)] = max(float(q_lower[int(q_idx)]), float(lo))
            q_upper[int(q_idx)] = min(float(q_upper[int(q_idx)]), float(hi))
        return q_lower, q_upper

    def _apply_mimic_from_q(self, q_raw: np.ndarray) -> np.ndarray:
        q = np.asarray(q_raw, dtype=float).copy()
        theta = self.extract_theta_from_q(q)
        theta = np.minimum(np.maximum(theta, self.mimic_feasible_lower[self.primary_idx]), self.mimic_feasible_upper[self.primary_idx])
        self._apply_theta(q, theta)
        return q

    def _micro_task_list(
        self,
        q_ref: np.ndarray,
        tip_targets_local: dict,
        chain_targets_local: dict,
        *,
        theta_shape_ref: np.ndarray,
        theta_prev: np.ndarray | None,
        theta_prev2: np.ndarray | None,
        first_solve: bool,
        support_stability: float,
        target_hold_alpha: float,
        support_hold_alpha: float,
        thumb_support_pitch_ref: float | None,
        thumb_support_alpha_eff: float,
        focus: bool,
        fine: bool,
    ) -> list:
        q_ref = self._apply_mimic_from_q(q_ref)
        pin.forwardKinematics(self.model, self.data, q_ref)
        pin.updateFramePlacements(self.model, self.data)
        M_palm = self.data.oMf[self.palm_id]
        p_palm = np.asarray(M_palm.translation, dtype=float)
        R_palm = np.asarray(M_palm.rotation, dtype=float)
        tasks = []

        primary_boost = 1.45 if focus else 1.0
        fine_boost = 1.18 if fine else 0.72

        for finger in ['thumb', 'index', 'middle', 'ring', 'pinky']:
            tip_local = tip_targets_local.get(finger, None)
            if tip_local is not None and finger in self.tip_ids:
                tip_scale = 1.45 if finger == 'thumb' else (1.25 if finger == 'index' else 0.78)
                target_world = p_palm + R_palm @ np.asarray(tip_local, dtype=float)
                tasks.append(
                    FramePointTask(
                        self.tip_ids[finger],
                        self.tip_local_offsets.get(finger, np.zeros(3, dtype=float)),
                        target_world,
                        0.50 * self.w_pose_match * tip_scale * primary_boost * fine_boost,
                    )
                )

            chain_frames = self.chain_frame_ids.get(finger, {})
            for label, target_local in (chain_targets_local.get(finger, {}) or {}).items():
                fid = None
                local_offset = np.zeros(3, dtype=float)
                if label == 'tip' and finger in self.tip_ids:
                    fid = self.tip_ids[finger]
                    local_offset = self.tip_local_offsets.get(finger, np.zeros(3, dtype=float))
                elif label in chain_frames:
                    fid = chain_frames[label]
                if fid is None:
                    continue
                label_scale = {'j1': 0.40, 'j2': 0.72, 'j3': 0.95, 'tip': 0.85}.get(label, 0.55)
                if label == 'j3' and finger != 'thumb':
                    label_scale *= 0.35
                finger_scale = 1.25 if finger == 'thumb' else (1.08 if finger == 'index' else 0.82)
                target_world = p_palm + R_palm @ np.asarray(target_local, dtype=float)
                tasks.append(
                    FramePointTask(
                        int(fid),
                        local_offset,
                        target_world,
                        0.50 * self.w_chain_match * finger_scale * label_scale * fine_boost,
                    )
                )

        primary_idx = np.asarray(self.primary_idx, dtype=int)
        theta_shape_ref = np.asarray(theta_shape_ref, dtype=float)
        bc_joint_scale = 1.0 + 3.0 * support_stability + 6.0 * target_hold_alpha
        tasks.append(JointPostureTask(primary_idx, theta_shape_ref, np.full(len(primary_idx), self.w_bc_joint * bc_joint_scale), self.q_to_v))
        if support_hold_alpha > 1e-6:
            support_anchor_w = np.asarray([2.0, 2.0, 2.6, 2.8, 2.8, 2.8], dtype=float)
            tasks.append(JointPostureTask(primary_idx, theta_shape_ref, 2.2 * self.w_bc_joint * support_hold_alpha * support_anchor_w, self.q_to_v))
        if target_hold_alpha > 1e-6 and theta_prev is not None:
            hold_anchor_w = np.asarray([1.8, 2.1, 2.8, 3.0, 3.0, 3.0], dtype=float)
            tasks.append(JointPostureTask(primary_idx, theta_prev, 3.0 * self.w_bc_joint * target_hold_alpha * hold_anchor_w, self.q_to_v))

        if thumb_support_pitch_ref is not None and thumb_support_alpha_eff > 1e-6:
            thumb_anchor_ref = np.asarray(
                [
                    float(theta_shape_ref[0]),
                    max(float(theta_shape_ref[1]), float(thumb_support_pitch_ref)),
                ],
                dtype=float,
            )
            tasks.append(
                JointPostureTask(
                    np.asarray([self.primary_idx[0], self.primary_idx[1]], dtype=int),
                    thumb_anchor_ref,
                    np.asarray([0.78, 1.35], dtype=float) * self.w_thumb_support * float(thumb_support_alpha_eff),
                    self.q_to_v,
                )
            )

        if not first_solve and theta_prev is not None:
            smooth_scale = 1.0 + 4.0 * support_stability + 10.0 * target_hold_alpha
            tasks.append(JointPostureTask(primary_idx, theta_prev, np.full(len(primary_idx), self.w_smooth * smooth_scale), self.q_to_v))
        if not first_solve and theta_prev is not None and theta_prev2 is not None:
            accel_scale = 1.0 + 3.0 * support_stability + 7.0 * target_hold_alpha
            accel_ref = 2.0 * np.asarray(theta_prev, dtype=float) - np.asarray(theta_prev2, dtype=float)
            tasks.append(JointPostureTask(primary_idx, accel_ref, np.full(len(primary_idx), self.w_accel * accel_scale), self.q_to_v))

        return tasks

    def _solve_micro_task_ik(
        self,
        q_seed: np.ndarray,
        theta_bounds: list[tuple[float, float]],
        tip_targets_local: dict,
        chain_targets_local: dict,
        *,
        theta_shape_ref: np.ndarray,
        first_solve: bool,
        support_stability: float,
        target_hold_alpha: float,
        support_hold_alpha: float,
        thumb_support_pitch_ref: float | None,
        thumb_support_alpha_eff: float,
        focus: bool = False,
    ) -> np.ndarray:
        active_v = self._finger_active_velocity_indices()
        q_lower, q_upper = self._q_bounds_from_theta_bounds(theta_bounds)
        q_seed = np.asarray(q_seed, dtype=float).copy()
        if not np.array_equal(self._apply_mimic_from_q(q_seed), q_seed):
            raise RuntimeError(f"Micro {self.side} seed is outside the exact mimic manifold")
        primary_idx = np.asarray(self.primary_idx, dtype=int)
        q_lower[primary_idx] = np.minimum(q_lower[primary_idx], q_seed[primary_idx])
        q_upper[primary_idx] = np.maximum(q_upper[primary_idx], q_seed[primary_idx])
        solve_limits = () if self.mimic_coupling_limit is None else (self.mimic_coupling_limit,)
        manifolds = () if self.mimic_coupling_limit is None else (self.mimic_coupling_limit,)
        material_task = getattr(self.ik_backend, "humoto_material_soft_task", None)
        material_tasks = () if material_task is None else (material_task,)
        if material_task is not None and not bool(getattr(material_task, "is_accepted_state_material_soft_task", False)):
            raise TypeError("Micro HUMOTO material owner has an invalid task contract")
        coarse = self.ik_backend.solve(
            q_seed,
            tuple(self._micro_task_list(
                q_seed,
                tip_targets_local,
                chain_targets_local,
                theta_shape_ref=theta_shape_ref,
                theta_prev=None if first_solve else self.theta_prev,
                theta_prev2=None if first_solve else self.theta_prev2,
                first_solve=first_solve,
                support_stability=support_stability,
                target_hold_alpha=target_hold_alpha,
                support_hold_alpha=support_hold_alpha,
                thumb_support_pitch_ref=thumb_support_pitch_ref,
                thumb_support_alpha_eff=thumb_support_alpha_eff,
                focus=focus,
                fine=False,
            )) + material_tasks,
            active_v_indices=active_v,
            q_lower=q_lower,
            q_upper=q_upper,
            max_iters=8,
            damping=5e-1,
            max_step=self._finger_max_step(active_v, fine=False),
            ftol=1e-5,
            solver="daqp",
            extra_limits=solve_limits,
            configuration_manifolds=manifolds,
        )
        q_mid = np.asarray(coarse.x, dtype=float)
        fine = self.ik_backend.solve(
            q_mid,
            tuple(self._micro_task_list(
                q_mid,
                tip_targets_local,
                chain_targets_local,
                theta_shape_ref=theta_shape_ref,
                theta_prev=None if first_solve else self.theta_prev,
                theta_prev2=None if first_solve else self.theta_prev2,
                first_solve=first_solve,
                support_stability=support_stability,
                target_hold_alpha=target_hold_alpha,
                support_hold_alpha=support_hold_alpha,
                thumb_support_pitch_ref=thumb_support_pitch_ref,
                thumb_support_alpha_eff=thumb_support_alpha_eff,
                focus=focus,
                fine=True,
            )) + material_tasks,
            active_v_indices=active_v,
            q_lower=q_lower,
            q_upper=q_upper,
            max_iters=8,
            damping=5e-1,
            max_step=self._finger_max_step(active_v, fine=True),
            ftol=1e-6,
            solver="daqp",
            extra_limits=solve_limits,
            configuration_manifolds=manifolds,
        )
        q_result = np.asarray(fine.x, dtype=float)
        if not np.array_equal(self._apply_mimic_from_q(q_result), q_result):
            raise RuntimeError(f"Micro {self.side} solve left the exact mimic manifold")
        return q_result


    def retarget_frame(
        self,
        q_macro: np.ndarray,
        targets: dict,
    ):
        if str(targets.get("source_dataset", "")).strip().upper() == "OMOMO":
            raise ValueError("OMOMO must skip Micro and enter Final from a neutral-hand Macro trajectory")
        q_macro = self._apply_mimic_from_q(q_macro)

        tips_gt, chain_gt = self._select_stage2_target_package(targets)
        if not tips_gt and not chain_gt:
            self._update_target_local_state(None, None)
            self._advance_temporal_state_from_q(q_macro)
            return q_macro

        tip_targets_world = {}
        for k in FINGER_NAMES:
            if k in tips_gt and tips_gt[k] is not None:
                tip_targets_world[k] = np.asarray(tips_gt[k][:3, 3], dtype=float)

        if len(tip_targets_world) == 0 and not chain_gt:
            self._update_target_local_state(None, None)
            self._advance_temporal_state_from_q(q_macro)
            return q_macro

        obj_pose = targets.get("obj_pose", None)
        use_obj = obj_pose is not None
        invR = invt = None
        if use_obj:
            inv = np.linalg.inv(obj_pose)
            invR = inv[:3, :3]
            invt = inv[:3, 3]

        def to_frame(p):
            if not use_obj:
                return p
            return invR @ p + invt

        tip_targets = {k: to_frame(v) for k, v in tip_targets_world.items()}

        shape_frame = self._select_stage2_shape_frame(targets)
        if shape_frame is None:
            self._update_target_local_state(None, None)
            self._advance_temporal_state_from_q(q_macro)
            return q_macro
        p_wr_tgt = to_frame(np.asarray(shape_frame[:3, 3], dtype=float))
        R_wr_tgt = np.asarray(shape_frame[:3, :3], dtype=float)
        if use_obj:
            R_wr_tgt = invR @ R_wr_tgt
        tip_targets_local = {}
        for finger, p_tgt in tip_targets.items():
            tip_targets_local[finger] = R_wr_tgt.T @ (np.asarray(p_tgt, dtype=float) - p_wr_tgt)

        chain_targets_local = {}
        for finger, chain in chain_gt.items():
            chain_local = {}
            for label, mat in chain.items():
                if mat is None:
                    continue
                p_tgt = to_frame(np.asarray(mat[:3, 3], dtype=float))
                chain_local[label] = R_wr_tgt.T @ (np.asarray(p_tgt, dtype=float) - p_wr_tgt)
            if chain_local:
                chain_targets_local[finger] = chain_local
        if len(tip_targets_local) == 0 and len(chain_targets_local) == 0:
            self._update_target_local_state(None, None)
            self._advance_temporal_state_from_q(q_macro)
            return q_macro

        pose_dirs_tgt = {}
        for finger, p_tgt in tip_targets_local.items():
            n_t = float(np.linalg.norm(p_tgt))
            if n_t > 1e-6:
                pose_dirs_tgt[finger] = np.asarray(p_tgt, dtype=float) / n_t
        pose_pairs_tgt = []
        pose_pair_scale_tgt = self._mean_tip_radius(tip_targets_local)
        for finger_a, finger_b in self.bc_pairs:
            if finger_a in tip_targets_local and finger_b in tip_targets_local:
                pose_pairs_tgt.append(
                    (
                        finger_a,
                        finger_b,
                        float(
                            np.linalg.norm(tip_targets_local[finger_a] - tip_targets_local[finger_b]) /
                            max(pose_pair_scale_tgt, 1e-6)
                        ),
                    )
                )

        base_bounds = list(self.primary_bounds)
        theta_geom_ref = self._infer_geom_reference(tip_targets_local, chain_targets_local)
        theta_bc_seed = self._bc_library_seed(
            tip_targets_local,
            chain_targets_local,
        )
        thumb_geom_ref_raw = None if theta_geom_ref is None else np.asarray(theta_geom_ref[:2], dtype=float).copy()
        if theta_geom_ref is None:
            theta_geom_ref = theta_bc_seed.copy()
            for i, (lo, hi) in enumerate(base_bounds):
                theta_geom_ref[i] = np.clip(theta_geom_ref[i], lo, hi)
        else:
            geom_cost = self._shape_reference_cost(
                theta_geom_ref,
                tip_targets_local,
                chain_targets_local,
                pose_dirs_tgt,
                pose_pairs_tgt,
            )
            bc_cost = self._shape_reference_cost(
                theta_bc_seed,
                tip_targets_local,
                chain_targets_local,
                pose_dirs_tgt,
                pose_pairs_tgt,
            )
            scale = max(0.5 * (geom_cost + bc_cost), 1e-6)
            w_geom = np.exp(-geom_cost / scale)
            w_bc = np.exp(-bc_cost / scale)
            wsum = max(float(w_geom + w_bc), 1e-9)
            theta_geom_ref = (float(w_geom) * np.asarray(theta_geom_ref, dtype=float) + float(w_bc) * np.asarray(theta_bc_seed, dtype=float)) / wsum
        thumb_chain_targets = chain_targets_local.get("thumb", {})
        thumb_chain_is_strong = (
            tip_targets_local.get("thumb", None) is not None and
            thumb_chain_targets.get("j2", None) is not None and
            thumb_chain_targets.get("j3", None) is not None
        )
        if thumb_chain_is_strong and thumb_geom_ref_raw is not None:
            theta_geom_ref[0] = float(theta_bc_seed[0])
            theta_geom_ref[1] = float(thumb_geom_ref_raw[1])
        thumb_pitch_consensus = float(theta_geom_ref[1])
        if len(theta_bc_seed) >= 2:
            thumb_pitch_consensus = max(thumb_pitch_consensus, float(theta_bc_seed[1]))
        thumb_support_ctx = self._thumb_support_depth_context(targets, tip_targets_local, chain_targets_local)
        thumb_support_pitch_ref = self._thumb_support_pitch_reference(
            float(theta_geom_ref[0]),
            float(theta_geom_ref[1]),
            thumb_support_ctx,
        )
        thumb_support_alpha_eff = 0.0 if thumb_support_ctx is None else float(np.clip(thumb_support_ctx["alpha"], 0.0, 1.0))
        if thumb_chain_is_strong:
            thumb_support_alpha_eff = 0.0
            thumb_support_pitch_ref = None
        support_closure_thumb_ref, support_closure_thumb_alpha = self._support_closure_thumb_reference(theta_geom_ref)
        if support_closure_thumb_ref is not None and support_closure_thumb_alpha > 1e-6:
            thumb_support_pitch_ref = (
                float(support_closure_thumb_ref)
                if thumb_support_pitch_ref is None else
                max(float(thumb_support_pitch_ref), float(support_closure_thumb_ref))
            )
            thumb_support_alpha_eff = max(float(thumb_support_alpha_eff), float(support_closure_thumb_alpha))
        if thumb_support_pitch_ref is not None and thumb_support_alpha_eff > 1e-6:
            thumb_pitch_consensus = max(thumb_pitch_consensus, float(thumb_support_pitch_ref))
        thumb_pitch_gap = max(thumb_pitch_consensus - float(theta_geom_ref[1]), 0.0)
        thumb_pitch_alpha = float(np.clip((thumb_pitch_gap - 0.015) / 0.045, 0.0, 1.0))
        if thumb_support_alpha_eff > 1e-6:
            thumb_pitch_alpha = max(thumb_pitch_alpha, 0.70 * thumb_support_alpha_eff)
        if thumb_pitch_alpha > 1e-6:
            theta_geom_ref[1] = float(
                (1.0 - thumb_pitch_alpha) * float(theta_geom_ref[1]) +
                thumb_pitch_alpha * thumb_pitch_consensus
            )
        if thumb_support_pitch_ref is not None and thumb_support_alpha_eff > 1e-6:
            thumb_alpha = float(thumb_support_alpha_eff)
            lifted_pitch = max(float(theta_geom_ref[1]), float(thumb_support_pitch_ref))
            theta_geom_ref[1] = float((1.0 - thumb_alpha) * float(theta_geom_ref[1]) + thumb_alpha * lifted_pitch)
        support_stability = float(thumb_support_alpha_eff)
        target_hold_alpha = self._target_hold_alpha(
            tip_targets_local,
            chain_targets_local,
        )
        support_hold_alpha = target_hold_alpha * support_stability
        theta_shape_ref = theta_geom_ref.copy()
        first_solve = self.num_solves == 0
        if not first_solve:
            raw_delta = float(np.linalg.norm(theta_shape_ref - self.theta_shape_ref_prev))
            ref_alpha = float(np.clip(0.10 + 0.80 * raw_delta, 0.10, 0.28))
            theta_shape_ref = (1.0 - ref_alpha) * self.theta_shape_ref_prev + ref_alpha * theta_shape_ref
            theta_shape_ref = self.theta_shape_ref_prev + np.clip(
                theta_shape_ref - self.theta_shape_ref_prev,
                -self.theta_ref_step,
                self.theta_ref_step,
            )
        thumb_support_pitch_floor = None
        if thumb_support_pitch_ref is not None and thumb_support_alpha_eff > 1e-6:
            support_slack = float(np.clip(0.065 - 0.035 * float(thumb_support_alpha_eff), 0.03, 0.065))
            thumb_support_pitch_floor = float(thumb_support_pitch_ref) - support_slack
        if first_solve:
            if support_stability > 1e-6:
                init_slew = self.theta_slew_base * (
                    (1.0 - support_stability) + support_stability * np.asarray([0.60, 0.45, 0.64, 0.70, 0.70, 0.70], dtype=float)
                )
                init_slew = np.maximum(init_slew, 0.40 * self.theta_slew_base)
                bounds = []
                for i, (lo, hi) in enumerate(base_bounds):
                    ctr = float(theta_shape_ref[i])
                    lo = max(lo, ctr - float(init_slew[i]))
                    hi = min(hi, ctr + float(init_slew[i]))
                    bounds.append((lo, hi))
            else:
                bounds = list(base_bounds)
            if thumb_support_pitch_floor is not None:
                lo_pitch, hi_pitch = bounds[1]
                lo_pitch = max(float(lo_pitch), float(thumb_support_pitch_floor))
                if hi_pitch < lo_pitch:
                    hi_pitch = lo_pitch
                bounds[1] = (lo_pitch, hi_pitch)
        else:
            slew = self.theta_slew_base + 0.60 * np.abs(theta_shape_ref - self.theta_prev)
            slew = np.clip(slew, self.theta_slew_base, self.theta_slew_max)
            if support_stability > 1e-6:
                support_slew_scale = np.asarray([0.58, 0.42, 0.62, 0.68, 0.68, 0.68], dtype=float)
                slew = slew * ((1.0 - support_stability) + support_stability * support_slew_scale)
                slew = np.maximum(slew, 0.45 * self.theta_slew_base)
            if target_hold_alpha > 1e-6:
                hold_prev_radius = np.asarray([0.028, 0.020, 0.020, 0.018, 0.018, 0.018], dtype=float)
                hold_ref_radius = np.asarray([0.055, 0.032, 0.040, 0.038, 0.038, 0.038], dtype=float)
            bounds = []
            for i, (lo, hi) in enumerate(base_bounds):
                lo = max(lo, float(self.theta_prev[i] - slew[i]))
                hi = min(hi, float(self.theta_prev[i] + slew[i]))
                if target_hold_alpha > 1e-6:
                    lo = max(lo, float(self.theta_prev[i] - hold_prev_radius[i]))
                    hi = min(hi, float(self.theta_prev[i] + hold_prev_radius[i]))
                    lo = max(lo, float(theta_shape_ref[i] - hold_ref_radius[i]))
                    hi = min(hi, float(theta_shape_ref[i] + hold_ref_radius[i]))
                    if hi < lo:
                        mid = float(0.5 * (self.theta_prev[i] + theta_shape_ref[i]))
                        lo = hi = np.clip(mid, base_bounds[i][0], base_bounds[i][1])
                if i == 1 and thumb_support_pitch_floor is not None:
                    lo = max(lo, float(thumb_support_pitch_floor))
                    if hi < lo:
                        hi = lo
                if hi < lo:
                    mid = float(np.clip(self.theta_prev[i], lo, hi)) if np.isfinite(lo) and np.isfinite(hi) else float(self.theta_prev[i])
                    lo = hi = mid
                bounds.append((lo, hi))

        q_opt = self._solve_micro_task_ik(
            q_macro,
            bounds,
            tip_targets_local,
            chain_targets_local,
            theta_shape_ref=theta_shape_ref,
            first_solve=first_solve,
            support_stability=support_stability,
            target_hold_alpha=target_hold_alpha,
            support_hold_alpha=support_hold_alpha,
            thumb_support_pitch_ref=thumb_support_pitch_ref,
            thumb_support_alpha_eff=thumb_support_alpha_eff,
            focus=False,
        )
        theta_opt = self.extract_theta_from_q(q_opt)
        q_focus = self._solve_micro_task_ik(
            q_opt,
            bounds,
            tip_targets_local,
            chain_targets_local,
            theta_shape_ref=theta_shape_ref,
            first_solve=first_solve,
            support_stability=support_stability,
            target_hold_alpha=target_hold_alpha,
            support_hold_alpha=support_hold_alpha,
            thumb_support_pitch_ref=thumb_support_pitch_ref,
            thumb_support_alpha_eff=thumb_support_alpha_eff,
            focus=True,
        )
        theta_focus = self.extract_theta_from_q(q_focus)
        base_all, base_pinch = self._local_tip_errors(theta_opt, tip_targets_local)
        focus_all, focus_pinch = self._local_tip_errors(theta_focus, tip_targets_local)
        if focus_pinch < base_pinch - 5e-4 and focus_all <= base_all + 1.5e-3:
            theta_opt = theta_focus
            q_opt = q_focus

        self.theta_prev2 = self.theta_prev.copy()
        self.theta_prev = theta_opt.copy()
        self.theta_shape_ref_prev = theta_shape_ref.copy()
        self.num_solves += 1
        self._update_target_local_state(tip_targets_local, chain_targets_local)
        return q_opt
