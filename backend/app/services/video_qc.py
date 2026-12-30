"""Privacy-first kinematic pose keypoint QC & experimental gross-motor milestone checker.

IMPORTANT:
  - Accepts ONLY 2D/3D pose keypoint JSON extracted client-side (zero raw child video stored or uploaded).
  - Always labeled [EXPERIMENTAL — requires CHW confirmation]. Never outputs an autism or CP diagnosis.
"""

from __future__ import annotations

import math

import numpy as np

REQUIRED_LANDMARKS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
OPTIONAL_LOWER = ("left_knee", "right_knee", "left_ankle", "right_ankle")


def evaluate_video_keypoints(task: str, frames: list[dict]) -> dict:
    """Validate keypoint sequence quality and run explainable kinematic milestone rules."""
    task_norm = task.strip().lower()
    if task_norm not in ("independent_sitting", "standing_stability", "independent_walking"):
        return {
            "experimental": True,
            "requires_chw_confirmation": True,
            "task": task_norm,
            "status": "unsupported_task",
            "qc_passed": False,
            "reasons": ["Supported tasks: independent_sitting, standing_stability, independent_walking."],
        }

    if len(frames) < 15:
        return {
            "experimental": True,
            "requires_chw_confirmation": True,
            "task": task_norm,
            "status": "retake",
            "qc_passed": False,
            "frame_count": len(frames),
            "visibility_mean": 0.0,
            "reasons": ["Clip too short (<15 keypoint frames). Please record 10-20 seconds with steady framing."],
        }

    times = []
    vis_scores = []
    trunk_tilts = []
    hip_ys = []
    ankle_xs_l = []
    ankle_xs_r = []

    for fr in frames:
        kp = fr.get("keypoints") or {}
        t = fr.get("t")
        if t is not None:
            times.append(float(t))

        frame_vis = []
        valid_req = True
        for name in REQUIRED_LANDMARKS:
            pt = kp.get(name)
            if not pt or len(pt) < 2:
                valid_req = False
                continue
            v = float(pt[2]) if len(pt) >= 3 else 1.0
            frame_vis.append(v)
        for name in OPTIONAL_LOWER:
            pt = kp.get(name)
            if pt and len(pt) >= 3:
                frame_vis.append(float(pt[2]))
        if frame_vis:
            vis_scores.append(float(np.mean(frame_vis)))
        if not valid_req:
            continue

        sh_mid_x = 0.5 * (float(kp["left_shoulder"][0]) + float(kp["right_shoulder"][0]))
        sh_mid_y = 0.5 * (float(kp["left_shoulder"][1]) + float(kp["right_shoulder"][1]))
        hp_mid_x = 0.5 * (float(kp["left_hip"][0]) + float(kp["right_hip"][0]))
        hp_mid_y = 0.5 * (float(kp["left_hip"][1]) + float(kp["right_hip"][1]))

        dx = sh_mid_x - hp_mid_x
        dy = hp_mid_y - sh_mid_y  # positive when upright in image y-down coords
        tilt_deg = abs(math.degrees(math.atan2(dx, max(dy, 1e-4))))
        trunk_tilts.append(tilt_deg)
        hip_ys.append(hp_mid_y)

        la = kp.get("left_ankle")
        ra = kp.get("right_ankle")
        if la and ra and len(la) >= 2 and len(ra) >= 2:
            ankle_xs_l.append(float(la[0]))
            ankle_xs_r.append(float(ra[0]))

    mean_vis = float(np.mean(vis_scores)) if vis_scores else 0.0
    duration_s = (max(times) - min(times)) if len(times) >= 2 else (len(frames) / 10.0)

    if mean_vis < 0.55 or len(trunk_tilts) < 10:
        return {
            "experimental": True,
            "requires_chw_confirmation": True,
            "task": task_norm,
            "status": "retake",
            "qc_passed": False,
            "frame_count": len(frames),
            "duration_s": round(duration_s, 2),
            "visibility_mean": round(mean_vis, 3),
            "reasons": ["Insufficient landmark visibility (<0.55) or missing torso keypoints. Improve lighting and ensure full body fits in frame."],
        }

    mean_tilt = float(np.mean(trunk_tilts))
    tilt_std = float(np.std(trunk_tilts))
    hip_sway = float(np.std(hip_ys))

    if task_norm == "independent_sitting":
        observed = mean_tilt <= 22.0 and tilt_std <= 12.0 and duration_s >= 2.0
        metric_summary = f"mean trunk tilt {mean_tilt:.1f} deg, sway SD {tilt_std:.1f} deg over {duration_s:.1f}s"
    elif task_norm == "standing_stability":
        observed = mean_tilt <= 18.0 and hip_sway <= 0.06 and duration_s >= 2.0
        metric_summary = f"mean trunk tilt {mean_tilt:.1f} deg, vertical hip SD {hip_sway:.3f} over {duration_s:.1f}s"
    else:  # independent_walking
        step_crossings = 0
        if len(ankle_xs_l) >= 10 and len(ankle_xs_r) >= 10:
            diff_x = np.asarray(ankle_xs_l) - np.asarray(ankle_xs_r)
            step_crossings = int(np.sum(np.diff(np.signbit(diff_x))))
        observed = step_crossings >= 2 and mean_tilt <= 25.0
        metric_summary = f"detected {step_crossings} alternating ankle crossings, mean tilt {mean_tilt:.1f} deg"

    return {
        "experimental": True,
        "requires_chw_confirmation": True,
        "label": "[EXPERIMENTAL — requires CHW confirmation]",
        "task": task_norm,
        "status": "observed" if observed else "not_observed",
        "qc_passed": True,
        "frame_count": len(frames),
        "duration_s": round(duration_s, 2),
        "visibility_mean": round(mean_vis, 3),
        "metrics": {
            "mean_trunk_tilt_deg": round(mean_tilt, 2),
            "trunk_tilt_std_deg": round(tilt_std, 2),
            "hip_vertical_sd": round(hip_sway, 4),
        },
        "explanation": (
            f"Kinematic check ({metric_summary}). Confirm visually before adding to the child's milestone record. "
            "No raw video was uploaded or stored."
        ),
    }
