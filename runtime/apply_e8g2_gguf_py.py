#!/usr/bin/env python3
"""
Idempotently register GGML_TYPE_E8G2 (44), GGML_TYPE_F32_WHT (45), and
LlamaFileType.MOSTLY_E8G2 (43) in llama.cpp's gguf-py package.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def patch_once(path: Path, anchor: str, addition: str, marker: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return False
    if anchor not in text:
        raise RuntimeError(f"Anchor not found in {path}:\n{anchor}")
    path.write_text(text.replace(anchor, anchor + addition, 1), encoding="utf-8")
    return True


def apply(llama_dir: Path) -> None:
    constants_py = llama_dir / "gguf-py" / "gguf" / "constants.py"
    quants_py = llama_dir / "gguf-py" / "gguf" / "quants.py"

    changed = []
    if patch_once(
        constants_py,
        "    F8_E4M3 = 43\n",
        "    E8G2    = 44\n    F32_WHT = 45\n",
        "E8G2    = 44",
    ):
        changed.append("constants.py:GGMLQuantizationType")

    if patch_once(
        constants_py,
        "    MOSTLY_F8_E4M3       = 42  # except 1d tensors\n",
        "    MOSTLY_E8G2          = 43  # except 1d tensors\n",
        "MOSTLY_E8G2          = 43",
    ):
        changed.append("constants.py:LlamaFileType")

    if patch_once(
        constants_py,
        "    GGMLQuantizationType.F8_E4M3: (1, 1),\n",
        "    GGMLQuantizationType.E8G2:    (256, 2 + 64),\n"
        "    GGMLQuantizationType.F32_WHT: (256, 4 + 256),\n",
        "GGMLQuantizationType.E8G2:",
    ):
        changed.append("constants.py:GGML_QUANT_SIZES")

    if patch_once(
        quants_py,
        "    GGMLQuantizationType.F8_E4M3: (),                                                 # noop\n",
        "    GGMLQuantizationType.E8G2:    tuple((2 * i, np.uint16) for i in range(33)),       # d + qs[32]\n"
        "    GGMLQuantizationType.F32_WHT: ((0, np.uint32),),                                  # d\n",
        "GGMLQuantizationType.E8G2:",
    ):
        changed.append("quants.py:BYTESWAP_FIELDS")

    print(f"apply_e8g2_gguf_py: patched {len(changed)} locations: {changed}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llama_dir", type=Path)
    args = ap.parse_args()
    apply(args.llama_dir)


if __name__ == "__main__":
    main()
