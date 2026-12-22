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
