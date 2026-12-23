import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import assets


class Assets(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, RELEASE_TAG="v1.2", GITHUB_SHA="a" * 40,
                         GITHUB_REPOSITORY="example/test", LLAMA_CPP_REF="b" * 40)
        env.start()
        self.addCleanup(env.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dist = root / "out"
        for platform in assets.PLATFORMS:
            stage = root / platform
            stage.mkdir()
            if platform.startswith("win32"):
                for name in ("llama-server.exe", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
                    (stage / name).write_bytes(b"example")
            else:
                server = stage / "llama-server"
                server.write_bytes(b"example")
                server.chmod(0o755)
            assets.pack(platform, stage, Path.cwd(), self.dist)

    def test_complete(self):
        assets.verify(self.dist)
        manifest = json.loads((self.dist / "geotier-manifest.json").read_text())
        self.assertEqual(set(manifest["assets"]), set(assets.PLATFORMS))
        self.assertEqual(manifest["source"], os.environ["GITHUB_SHA"])

    def test_windows_stage_selects_only_required_runtime_libraries(self):
        cuda_bin = self.dist.parent / "win32-x86_64-cuda"
        (cuda_bin / "cublas64_11.dll").write_bytes(b"other toolkit")
        stage = self.dist.parent / "stage"
        assets.stage_windows(cuda_bin, stage)
        self.assertEqual({p.name for p in stage.iterdir()},
                         {"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"})

    def test_missing_cublas_runtime_stops_staging(self):
        cuda_bin = self.dist.parent / "win32-x86_64-cuda"
        (cuda_bin / "cublas64_12.dll").unlink()
        with self.assertRaisesRegex(ValueError, "cublas64_12"):
            assets.stage_windows(cuda_bin, self.dist.parent / "stage")

    def test_incomplete(self):
        next(self.dist.glob("meta-*.json")).unlink()
        with self.assertRaises(ValueError):
            assets.verify(self.dist)

    def test_different_commit(self):
        os.environ["GITHUB_SHA"] = "f" * 40
        with self.assertRaises(ValueError):
            assets.verify(self.dist)

    def test_tampered(self):
        with next(self.dist.glob("*.zip")).open("ab") as fp:
            fp.write(b"changed")
        with self.assertRaises(ValueError):
            assets.verify(self.dist)


if __name__ == "__main__":
    unittest.main()
