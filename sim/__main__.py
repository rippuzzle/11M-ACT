"""View any test scene, or replay positions from one demonstration."""

import argparse
import time

import mujoco as mj
import mujoco.viewer
import numpy as np

from . import OBJECTS, ROOT, load, reset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=OBJECTS)
    p.add_argument("--data", help="Optional task HDF5 file")
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    t = args.task
    m = load(t)
    i = args.index
    if args.data:
        import h5py

        with h5py.File(args.data, "r") as f:
            if f.attrs["task"] != t or not 0 <= i < 800:
                p.error("Check the task and episode index (0 to 799)")
            x = f[f"{i:04}"]
            d = reset(m, t, x["initial_state"][:], x["objects0"][:])
            positions = x["qpos"][:]
    else:
        if not 0 <= i < 80:
            p.error("The test scene index must be in [0,79]")
        with np.load(ROOT.parent / "test/initial.npz") as f:
            d = reset(m, t, f[t + "_initial_state"][i], f[t + "_objects"][i])
        positions = None
    with mj.viewer.launch_passive(m, d) as viewer:
        viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = m.camera("overview").id
        start = time.monotonic()
        while viewer.is_running():
            with viewer.lock():
                if positions is not None:
                    d.qpos[:] = positions[
                        int((time.monotonic() - start) * 20) % len(positions)
                    ]
                mj.mj_forward(m, d)
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
