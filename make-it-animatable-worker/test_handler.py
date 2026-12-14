"""Offline tests using in-memory private storage and a fake model invocation."""

import base64
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import handler
from run_mia import restore_scene_coordinates


def glb(document, chunks=b""):
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(encoded) + len(chunks), len(encoded), b"JSON") + encoded + chunks


SOURCE = glb({"meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]})
OUTPUT = glb({
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
    "nodes": [{"mesh": 0, "skin": 0}, {"name": "mixamorig:Hips"}],
    "skins": [{"joints": [1], "inverseBindMatrices": 0}],
    "accessors": [{"type": "MAT4", "count": 1}],
})


class RestoreCoordinatesTests(unittest.TestCase):
    def test_scene_transform_preserves_bones_skin_and_binary(self):
        chunks = struct.pack("<I4s4s", 4, b"BIN\0", b"data")
        inverse = [0, 2, 0, 0, -2, 0, 0, 0, 0, 0, 2, 0, 3, 4, 5, 1]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rig.glb"
            path.write_bytes(OUTPUT)
            document = handler.read_glb(path)
            document["scenes"] = [{"nodes": [0, 1]}]
            path.write_bytes(glb(document, chunks))
            restore_scene_coordinates(path, inverse)
            result = handler.read_glb(path)
            self.assertEqual(result["scenes"], [{"nodes": [2]}])
            self.assertEqual(result["nodes"][:-1], document["nodes"])
            self.assertEqual(result["nodes"][-1], {"matrix": inverse, "children": [0, 1]})
            self.assertEqual(result["skins"], document["skins"])
            self.assertTrue(path.read_bytes().endswith(chunks))


class ObjectBody(io.BytesIO):
    def iter_chunks(self, chunk_size):
        while chunk := self.read(chunk_size):
            yield chunk


class Storage:
    def __init__(self):
        self.objects = {}
        self.signings = []

    def generate_presigned_url(self, operation, *, Params, ExpiresIn):
        self.signings.append((operation, Params, ExpiresIn))
        return "https://private.invalid/signed-" + str(len(self.signings))

    def get_object(self, *, Bucket, Key):
        data = self.objects[Key]
        return {"Body": ObjectBody(data), "ContentLength": len(data)}

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        if set(kwargs) != {"ContentType", "ContentDisposition"}:
            raise AssertionError("Output writing must have no lifecycle or access override.")
        self.objects[Key] = Body.read()


class WorkerContract(unittest.TestCase):
    def setUp(self):
        self.storage = Storage()
        self.storage_patch = patch.object(handler, "storage", return_value=(self.storage, "private-bucket"))
        self.storage_patch.start()
        self.addCleanup(self.storage_patch.stop)
        self.model_patch = patch.object(handler, "run_model", side_effect=self.write_output)
        self.model = self.model_patch.start()
        self.addCleanup(self.model_patch.stop)

    def write_output(self, source, result):
        self.assertEqual(source.read_bytes(), SOURCE)
        result.write_bytes(OUTPUT)

    def call(self, **payload):
        return handler.handler({"id": "offline-contract-test", "input": payload})

    def test_private_upload_generation_download_and_resign(self):
        signed = self.call(action="sign_upload")
        self.assertRegex(signed["glb_key"], r"^make-it-animatable/incoming/[a-f0-9]{32}\.glb$")
        self.assertEqual(signed["max_input_bytes"], 64 * 1024**2)
        self.assertEqual(self.storage.signings[0], ("put_object", {
            "Bucket": "private-bucket", "Key": signed["glb_key"], "ContentType": "model/gltf-binary"
        }, 900))
        self.model.assert_not_called()

        self.storage.objects[signed["glb_key"]] = SOURCE
        output = self.call(glb_key=signed["glb_key"])
        self.model.assert_called_once()
        self.assertRegex(output["r2_key"], r"^make-it-animatable/rigged/[a-f0-9]{64}\.glb$")
        self.assertEqual(output["bone_names"], ["mixamorig:Hips"])
        self.assertEqual(output["bone_count"], 1)
        self.assertEqual(self.storage.objects[output["r2_key"]], OUTPUT)

        renewed = self.call(action="sign_download", r2_key=output["r2_key"])
        self.assertEqual(renewed["r2_key"], output["r2_key"])
        self.assertNotEqual(renewed["glb_url"], output["glb_url"])
        self.assertEqual(self.storage.signings[1], self.storage.signings[2])
        self.assertEqual(self.storage.signings[2][2], 3600)
        self.model.assert_called_once()

    def test_inline_and_pixal_keys(self):
        self.assertNotIn("error", self.call(glb_base64=base64.b64encode(SOURCE).decode()))
        key = "pixal3d/" + "a" * 32 + ".glb"
        self.storage.objects[key] = SOURCE
        self.assertNotIn("error", self.call(glb_key=key))
        self.assertEqual(self.model.call_count, 2)

    def test_unsafe_or_unsupported_inputs_never_run_model(self):
        inputs = [
            {},
            {"glb_base64": "%%%%"},
            {"glb_base64": "Zm9v"},
            {"glb_key": "https://other.invalid/model.glb"},
            {"glb_key": "skintokens/incoming/" + "a" * 32 + ".glb"},
            {"glb_key": "pixal3d/" + "a" * 32 + ".glb", "glb_base64": "eA=="},
            {"glb_base64": base64.b64encode(SOURCE).decode(), "num_beams": 3},
            {"glb_base64": base64.b64encode(OUTPUT).decode()},
            {"action": "sign_download", "r2_key": "skintokens/rigged/" + "a" * 64 + ".glb"},
        ]
        for fields in inputs:
            with self.subTest(fields=fields):
                self.assertIn("error", self.call(**fields))
        self.model.assert_not_called()
        self.assertEqual(self.storage.signings, [])

    def test_external_resource_is_rejected(self):
        bad = glb({"meshes": [{}], "buffers": [{"uri": "https://other.invalid/model.bin"}]})
        self.assertIn("error", self.call(glb_base64=base64.b64encode(bad).decode()))
        self.model.assert_not_called()

    def test_unskinned_model_output_is_not_delivered(self):
        self.model.side_effect = lambda source, output: output.write_bytes(SOURCE)
        with self.assertLogs(handler.LOG, level="ERROR"):
            self.assertIn("error", self.call(glb_base64=base64.b64encode(SOURCE).decode()))
        self.assertEqual(self.storage.objects, {})
        self.assertEqual(self.storage.signings, [])

    def test_rejects_skin_for_an_unrelated_mesh(self):
        unbound = glb({
            "meshes": [{"primitives": [{"attributes": {"JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
            "nodes": [{"mesh": 0}, {"name": "mixamorig:Hips"}],
            "skins": [{"joints": [1], "inverseBindMatrices": 0}],
        })
        with TemporaryDirectory() as directory:
            path = Path(directory) / "probe.glb"
            path.write_bytes(unbound)
            with self.assertRaises(RuntimeError):
                handler.inspect_output(path)


if __name__ == "__main__":
    unittest.main()
