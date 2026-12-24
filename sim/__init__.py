"""Dual PiPER scenes, 400 Hz physics and 20 Hz control."""

from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
OBJECTS = {
    "jepa": tuple("JEPA"),
    "cube": ("cube", "face"),
    "pen": ("pen", "cup", "red"),
    "airpods": ("ear", "case", "lid"),
}


def load(task):
    if task not in OBJECTS:
        raise ValueError(f"Unknown scene {task}")
    return mj.MjModel.from_xml_path(str(ROOT / f"{task}.xml"))


def reset(model, task, state, objects):
    """Restore a complete MuJoCo state and any fixed object placement."""
    if task in ("pen", "airpods"):
        model.body(OBJECTS[task][1]).pos[:] = objects[1, :3]
    d = mj.MjData(model)
    mj.mj_setState(model, d, state, mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_fwdPosition(model, d)
    return d


def step(m, d, action, task, focus=None, wrenches=None):
    """One 50 ms control interval. Optional test inputs have shape (20,7)."""
    start = d.ctrl.copy()
    target = start + np.clip(
        np.clip(action, *m.actuator_ctrlrange.T) - start, -0.22, 0.22
    )
    delta = (target - start) / 5
    if wrenches is None:
        for i in range(1, 6):
            d.ctrl[:] = start + i * delta
            mj.mj_step(m, d, nstep=4)
    else:
        body = m.body(focus).id
        joint = {"cube": "twist", "airpods": "hinge"}.get(task)
        for i, f in enumerate(wrenches):
            if i % 4 == 0:
                d.ctrl[:] = start + (i // 4 + 1) * delta
            d.xfrc_applied[body] = f[:6]
            if joint:
                d.joint(joint).qfrc_applied[0] = f[6]
            mj.mj_step(m, d)
        d.xfrc_applied[body] = 0
        if joint:
            d.joint(joint).qfrc_applied[0] = 0
    mj.mj_fwdPosition(m, d)


def reached(t, d, goal):
    """Single-frame success. The benchmark requires the final ten frames."""
    if t == "jepa":
        for i, name in enumerate("JEPA"):
            b = d.body(name)
            R = b.xmat.reshape(3, 3)
            if (
                np.linalg.norm(b.xpos - goal[i, :3]) >= 0.020
                or abs(np.arctan2(R[1, 0], R[0, 0])) >= np.pi / 9
            ):
                return False
        return True
    for site in ("L", "R"):
        if any(
            np.linalg.norm(d.site(site).xpos - d.body(o).xpos) <= 0.067
            for o in OBJECTS[t]
        ):
            return False
    if t == "cube":
        b = d.body("cube")
        return (
            abs(d.joint("twist").qpos[0] + np.pi / 2) < 0.11
            and b.xmat[8] > 0.97
            and 0.028 < b.xpos[2] < 0.036
        )
    if t == "airpods":
        b = d.body("ear")
        return (
            np.linalg.norm((b.xpos - goal[0, :3])[:2]) < 0.012
            and 0.022 < b.xpos[2] < 0.038
            and d.joint("hinge").qpos[0] > 1.48
            and b.xmat[6] > 0.85
        )
    for name in ("pen", "red"):
        b = d.body(name)
        axis = b.xmat.reshape(3, 3)[:, 0]
        foot = b.xpos - 0.077 * axis
        if not (
            np.linalg.norm((foot - d.body("cup").xpos)[:2]) < 0.029
            and 0.002 < foot[2] < 0.016
            and axis[2] > 0.91
        ):
            return False
    return True
