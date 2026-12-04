"""Regression check for exporting a skinned GLB with fewer than 990 vertices."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from blender_io import BlenderIO
from handler import read_glb
from src.rig_package.info.asset import Asset


def write_fixture(path):
    vertices = (-1, -1, -1, 1, -1, -1, 0, 1, -1, 0, 0, 1)
    indices = (0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3)
    binary = struct.pack("<12f12H", *vertices, *indices)
    document = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [{"name": "Smoke Test Material"}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 48, "target": 34962},
            {"buffer": 0, "byteOffset": 48, "byteLength": 24, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [-1, -1, -1], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"},
        ],
    }
    data = json.dumps(document).encode("ascii")
    data += b" " * (-len(data) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(binary), len(data), b"JSON")
        + data + struct.pack("<I4s", len(binary), b"BIN\x00") + binary
    )


def verify():
    with TemporaryDirectory() as directory:
        source = Path(directory) / "source.glb"
        result = Path(directory) / "rigged.glb"
        write_fixture(source)

        blender = BlenderIO()
        try:
            mesh = blender.request("load", str(source))
            weights = np.full((mesh.N, 2), 0.5, dtype=np.float32)
            rig = Asset.from_data(
                vertices=mesh.vertices,
                faces=mesh.faces,
                joints=np.array([[0, 0, -0.5], [0, 0, 0.5]], dtype=np.float32),
                parents=np.array([-1, 0], dtype=np.int32),
                skin=weights,
            )
            for preserve_materials in (True, False):
                blender.request("export", str(source), str(result), rig, preserve_materials, 42)
                document = read_glb(result)
                assert document["skins"][0]["joints"]
                assert any(
                    "JOINTS_0" in prim["attributes"] and "WEIGHTS_0" in prim["attributes"]
                    for obj in document["meshes"] for prim in obj["primitives"]
                )
                if preserve_materials:
                    assert any(item["name"] == "Smoke Test Material" for item in document["materials"])
        finally:
            blender.close()


if __name__ == "__main__":
    verify()
