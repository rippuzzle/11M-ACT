"""Batched CUDA rendering at 320 x 240, area-resized to policy resolution."""

import cupy as cp
import cv2
import mujoco as mj
import numpy as np
import trimesh as tm

from . import ROOT, load


def triangles(m):
    out = []
    for g in range(m.ngeom):
        name = m.geom(g).name
        if (
            m.geom_rgba[g, 3] < 0.1
            or name == "desk"
            or (m.geom_bodyid[g] == 0 and m.geom_size[g, 0] > 1)
        ):
            continue
        typ = m.geom_type[g]
        sz = m.geom_size[g]
        if typ == mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            p = m.mesh_vertadr[k]
            q = m.mesh_faceadr[k]
            a = tm.Trimesh(
                m.mesh_vert[p : p + m.mesh_vertnum[k]],
                m.mesh_face[q : q + m.mesh_facenum[k]],
                process=False,
            )
        elif typ == mj.mjtGeom.mjGEOM_BOX:
            a = tm.creation.box(2 * sz)
        elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
            a = tm.creation.cylinder(sz[0], 2 * sz[1], sections=32)
        elif typ == mj.mjtGeom.mjGEOM_ELLIPSOID:
            a = tm.creation.icosphere(subdivisions=2)
            a.apply_scale(sz)
        else:
            raise NotImplementedError(typ)
        a.apply_transform(tm.transformations.quaternion_matrix(m.geom_quat[g]))
        a.apply_translation(m.geom_pos[g])
        rec = np.empty((len(a.faces), 16), np.float32)
        rec[:, :9] = a.triangles.reshape(-1, 9)
        rec[:, 9:12] = a.face_normals
        rec[:, 12:15] = m.geom_rgba[g, :3] * 255
        rec.view("i4")[:, 15] = m.geom_bodyid[g]
        out.append(rec)
    return cp.asarray(np.concatenate(out))


class RGB:
    def __init__(self, batch=48):
        mod = cp.RawModule(
            code=(ROOT / "raster.cu").read_text(), options=("--use_fast_math",)
        )
        self.tri, self.large, self.finish = (
            mod.get_function(k) for k in ("tri", "largeTri", "finish")
        )
        self.batch = batch
        self.models = {}
        self.cap = 1800 * batch
        self.big = cp.empty((self.cap, 16), cp.float32)
        self.cnt = cp.zeros(1, "i4")
        self.z = cp.empty((batch, 353280), "uint64")
        self.out = cp.empty((batch, 3, 240, 320, 3), "uint8")

    def setup(self, t):
        if t not in self.models:
            m = load(t)
            self.models[t] = m, mj.MjData(m), triangles(m)
        return self.models[t]

    def render(self, t, body, row):
        m, _d, mesh = self.setup(t)
        n = len(body)
        cam = cp.asarray(row)
        self.z[:n].fill(0)
        self.cnt.fill(0)
        self.tri(
            ((len(mesh) + 127) // 128, 4 * n),
            (128,),
            (
                mesh,
                np.int32(len(mesh)),
                cp.asarray(body),
                np.int32(m.nbody),
                cam,
                self.z,
                self.big,
                self.cnt,
                np.int32(self.cap),
            ),
        )
        self.large((self.cap,), (128,), (self.z, self.big, self.cnt))
        self.finish(
            (300, n * 3), (256,), (self.z, cam, self.out, np.int32(t == "airpods"))
        )
        return self.out[:n].get()


def images(render, t, ds):
    m = render.setup(t)[0]
    b = np.stack([np.column_stack([d.xpos, d.xmat]) for d in ds]).astype("f4")
    c = np.empty((len(ds), 3, 13), "f4")
    for j, d in enumerate(ds):
        c[j, :, :3] = d.cam_xpos[[2, 0, 3]]
        c[j, :, 3:12] = (
            d.cam_xmat[[2, 0, 3]].reshape(3, 3, 3).transpose(0, 2, 1).reshape(3, 9)
        )
    c[:, :, 12] = 120 / np.tan(np.radians(m.cam_fovy[[2, 0, 3]]) * 0.5)
    full = render.render(t, b, c)
    rgb = np.empty((len(ds), 3, 120, 160, 3), "u1")
    for j, x in enumerate(full):
        cv2.resize(
            x.reshape(720, 320, 3),
            (160, 360),
            dst=rgb[j].reshape(360, 160, 3),
            interpolation=cv2.INTER_AREA,
        )
    return rgb
