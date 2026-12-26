"""Нарезка water_adder.stl общим инструментом нарезка_orca/slice.py (Ender-3 V3 SE 0.4, стоковые профили):
PETG (стол 90, сопло 250), 0.20 Standard, 4 стенки, 15% заполнения, без поддержек, шов сзади.
Задание добавляется на лету — сам slice.py не меняется. G-code и 3mf кладутся рядом с STL в очередь печати.
python slice_adder.py"""
import importlib.util
import os

import make_water_adder as M

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "нарезка_orca", "slice.py")
spec = importlib.util.spec_from_file_location("orca_slice", TOOL)
orca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orca)

orca.JOBS["water_adder"] = {
    "models": [os.path.join(M.OUT, f"{M.NAME}.stl")],
    "process": "0.20mm Standard @Creality Ender3V3SE 0.4",
    # 4 стенки: каналы сопел, стенки стаканчиков и перегородки табло — сплошным пластиком, без протечек
    "over": {"wall_loops": "4", "sparse_infill_density": "15%", "enable_support": "0",
             "brim_type": "no_brim", "seam_position": "back"},
    "mat": "PETG",
    "out_dir": M.OUT, "name": M.NAME,
}
orca.run("water_adder", orca.index_profiles())
