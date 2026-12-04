from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from handler import FBX_MAGIC, MAX_FBX_BYTES
from hymotion.pipeline.body_model import WoodenMesh
from hymotion.utils.smplh2woodfbx import SMPLH2WoodFBX
from hymotion.utils.t2m_runtime import FBX_AVAILABLE


def main():
    assert FBX_AVAILABLE
    assert np.load("stats/Mean.npy").shape == (1, 201)
    assert np.load("stats/Std.npy").shape == (1, 201)
    WoodenMesh()

    frame_count = 30
    pose = {
        "poses": np.zeros((frame_count, 156), dtype=np.float32),
        "trans": np.zeros((frame_count, 3), dtype=np.float32),
    }
    with TemporaryDirectory() as directory:
        output = Path(directory) / "check.fbx"
        assert SMPLH2WoodFBX().convert_npz_to_fbx(pose, str(output))
        assert len(FBX_MAGIC) < output.stat().st_size < MAX_FBX_BYTES
        with output.open("rb") as stream:
            assert stream.read(len(FBX_MAGIC)) == FBX_MAGIC
        print(f"Verified binary FBX export ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
