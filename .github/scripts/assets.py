"""Build self-contained assets, then reconcile the exact outputs of one run."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import zipfile

PLATFORMS = ("darwin-arm64-metal", "linux-x86_64-cuda", "win32-x86_64-cuda")
LICENSES = {"LICENSE", "LICENSE-llama.cpp", "THIRD-PARTY-NOTICES.txt"}


def asset_name(platform):
    if platform not in PLATFORMS:
        raise ValueError("Unexpected platform")
    tag = os.environ["RELEASE_TAG"]
    if not re.fullmatch(r"v[0-9]+(?:\.[0-9]+){1,3}|preview", tag):
        raise ValueError("Invalid release tag")
    suffix = "zip" if platform.startswith("win32") else "tar.gz"
    return f"geotier-{tag}-{platform}.{suffix}"


def metadata(archive):
    with archive.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    repo, tag = os.environ["GITHUB_REPOSITORY"], os.environ["RELEASE_TAG"]
    return {"filename": archive.name, "size": archive.stat().st_size,
            "sha256": digest, "source": os.environ["GITHUB_SHA"],
            "llama_cpp": os.environ["LLAMA_CPP_REF"],
            "url": f"https://github.com/{repo}/releases/download/{tag}/{archive.name}"}


def check_files(platform, names):
    windows = platform.startswith("win32")
    required = LICENSES | {"llama-server.exe" if windows else "llama-server"}
    if windows:
        for stem in ("cudart64", "cublas64", "cublasLt64"):
            libs = [name for name in names if re.fullmatch(stem + r"_\d+\.dll", name)]
            if len(libs) != 1:
                raise ValueError(f"Expected one {stem} library")
            required.update(libs)
    if sorted(names) != sorted(required):
        raise ValueError(f"Incomplete or unexpected files for {platform}")


def pack(platform, stage, upstream, dist):
    dist.mkdir(exist_ok=True)
    archive = dist / asset_name(platform)
    shutil.copyfile("LICENSE", stage / "LICENSE")
    shutil.copyfile(upstream / "LICENSE", stage / "LICENSE-llama.cpp")
    shutil.copyfile("THIRD-PARTY-NOTICES.txt", stage / "THIRD-PARTY-NOTICES.txt")
    files = sorted(stage.iterdir())
    check_files(platform, [p.name for p in files])
    if any(p.is_symlink() or not p.is_file() or not p.stat().st_size for p in files):
        raise ValueError("Empty or unsafe build output")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
            for item in files:
                z.write(item, item.name)
    else:
        with tarfile.open(archive, "x:gz") as tar:
            for item in files:
                tar.add(item, item.name)
    (dist / f"meta-{platform}.json").write_text(json.dumps(metadata(archive)), encoding="utf8")


def verify(dist):
    expected = {asset_name(p) for p in PLATFORMS} | {f"meta-{p}.json" for p in PLATFORMS}
    if {p.name for p in dist.iterdir()} != expected:
        raise ValueError("Expected exactly three archives and three metadata files")
    assets = {}
    for platform in PLATFORMS:
        archive = dist / asset_name(platform)
        info = metadata(archive)
        if info != json.loads((dist / f"meta-{platform}.json").read_text(encoding="utf8")):
            raise ValueError(f"Wrong source or digest for {platform}")
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                check_files(platform, z.namelist())
                if z.testzip() or any(not i.file_size for i in z.infolist()):
                    raise ValueError("Damaged Windows archive")
        else:
            with tarfile.open(archive, "r:gz") as tar:
                check_files(platform, tar.getnames())
                if not all(m.isfile() and m.size for m in tar) or not tar.getmember("llama-server").mode & 0o111:
                    raise ValueError("Missing or non-executable binary")
        assets[platform] = info
    manifest = {"version": os.environ["RELEASE_TAG"], "repo": os.environ["GITHUB_REPOSITORY"],
                "source": os.environ["GITHUB_SHA"], "assets": assets}
    (dist / "geotier-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        verify(Path("dist"))
    else:
        _, platform, stage, upstream = sys.argv
        pack(platform, Path(stage), Path(upstream), Path("dist"))
