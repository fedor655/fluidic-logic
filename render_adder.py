"""Превью водяного сумматора (Blender Workbench).
  r_whole.png            — целиком, вид спереди-слева
  r_case_00/10/01/11.png — передняя половина башни срезана по плоскости струй (срез — оранжевым),
                           вода — синим: какие входы налиты, куда летят струи и какая цифра на табло
blender -b --factory-startup -P render_adder.py -- <папка с prev_model.npz и prev_water.npz>"""
import math
import os
import sys

import bpy
import numpy as np

here = sys.argv[sys.argv.index("--") + 1]


def scene_setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    w = bpy.data.worlds.new("W")
    w.color = (0.86, 0.87, 0.9)
    sc.world = w
    sc.render.engine = 'BLENDER_WORKBENCH'
    sh = sc.display.shading
    sh.light = 'STUDIO'
    sh.color_type = 'MATERIAL'
    sh.show_cavity = True
    sh.cavity_type = 'BOTH'
    sh.show_object_outline = True
    sh.show_shadows = True
    sh.shadow_intensity = 0.25
    sc.display.light_direction = (0.35, -0.5, 0.8)
    sc.display.render_aa = '16'
    sc.render.resolution_x, sc.render.resolution_y = 860, 1000
    s = 3000
    fm = bpy.data.meshes.new("floor")
    fm.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("floor")
    mat.diffuse_color = (0.93, 0.93, 0.93, 1)
    fm.materials.append(mat)
    sc.collection.objects.link(bpy.data.objects.new("floor", fm))
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    tgt = bpy.data.objects.new("T", None)
    sc.collection.objects.link(tgt)
    tc = cam.constraints.new('TRACK_TO')
    tc.target = tgt
    tc.track_axis = 'TRACK_NEGATIVE_Z'
    tc.up_axis = 'UP_Y'
    sc.camera = cam
    return sc, cam, tgt


def add(V, F, color, cut_mask=None, smooth=True):
    me = bpy.data.meshes.new("m")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    m0 = bpy.data.materials.new("body")
    m0.diffuse_color = color
    me.materials.append(m0)
    if cut_mask is not None:
        m1 = bpy.data.materials.new("cut")
        m1.diffuse_color = (0.93, 0.45, 0.15, 1)
        me.materials.append(m1)
        me.polygons.foreach_set("material_index", cut_mask.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth, dtype=bool))
    me.use_auto_smooth = True
    me.auto_smooth_angle = math.radians(30)
    ob = bpy.data.objects.new("o", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def shoot(cam, tgt, center, view, radius, path, lens=50):
    cam.data.lens = lens
    dist = 1.02 * radius / math.sin(cam.data.angle / 2)
    v = np.array(view, float)
    v /= np.linalg.norm(v)
    tgt.location = tuple(center)
    cam.location = tuple(np.asarray(center) + dist * v)
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("SHOT_OK", os.path.basename(path))


BODY = (0.86, 0.85, 0.81, 1)
WATER = (0.1, 0.42, 0.95, 1)
d = np.load(os.path.join(here, "prev_model.npz"))
wtr = np.load(os.path.join(here, "prev_water.npz"))
z_cut = float(d["z_cut"])

sc, cam, tgt = scene_setup()
add(d["v"], d["f"], BODY)
shoot(cam, tgt, (0, -24, 55), (-0.8, -1.25, 0.7), 90, os.path.join(here, "r_whole.png"))

HV, HF = d["hv"], d["hf"]
tri = HV[HF]
on_y0 = np.all(np.abs(tri[:, :, 1]) < 1e-3, axis=1) & np.all(tri[:, :, 2] > z_cut - 1e-3, axis=1)
on_zc = np.all(np.abs(tri[:, :, 2] - z_cut) < 1e-3, axis=1) & np.all(tri[:, :, 1] < 1e-3, axis=1)
for key in ("00", "10", "01", "11"):
    sc, cam, tgt = scene_setup()
    add(HV, HF, BODY, cut_mask=on_y0 | on_zc)
    add(wtr[f"v{key}"], wtr[f"f{key}"], WATER)
    shoot(cam, tgt, (0, -24, 52), (-0.3, -1.25, 0.8), 88, os.path.join(here, f"r_case_{key}.png"))
