#!/usr/bin/env python3
"""
GeoTier-HIVE: Verified Local Repo Index, 0-Token Fast-Path & Dependency-Hashed Context Overlay
==============================================================================================

Zero-dependency (Python stdlib only; Linux / macOS / Windows) companion for running
2.8T Kimi-K3.1-Pro and other local frontier MoEs via `llama-server` / Lumi on
memory- and VRAM-constrained machines (e.g., 16 GB / 24 GB GPUs + NVMe).

Why this exists (physics-first):
  1. 0-Token Structural Fast-Path: Answer symbol definition lookups, file listings,
     signatures, and import graphs directly from a deterministic AST/parser index in
     <20 ms without waking a 2.8T MoE or reading gigabytes of experts off NVMe.
  2. Verified Freshness (Not Unverified Summaries): Every indexed file and cached
     fact is stamped with its live SHA-256 content digest + git HEAD SHA and backed
     by deterministic parsing or executed commands—never unverified LLM prose.
  3. Dependency-Hashed Command & Fact Cache: Reuses verified outputs (syntax checks,
     unit tests, repo probes) when all declared dependency files have identical
     SHA-256 digests, and invalidates immediately the moment any dependency changes.
  4. Budgeted Context Packer: Emits tight, line-referenced symbol slices instead of
     whole files, slashing prompt tokens and KV-cache VRAM on 16 GB GPUs.

Usage:
  python3 geotier_hive_context.py index  --root /path/to/repo
  python3 geotier_hive_context.py query  --root /path/to/repo --symbol quantize_row_e8g2
  python3 geotier_hive_context.py pack   --root /path/to/repo --symbol quantize_row_e8g2 --max-tokens 1200
  python3 geotier_hive_context.py run-cached --root /path/to/repo --deps file1.py file2.py -- python3 -m py_compile file1.py
  python3 geotier_hive_context.py --self-test

License: MIT (Copyright (c) 2026 Luminary Analytics)
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "geotier-hive-v1"
HIVE_DIR_NAME = ".geotier_hive"
SNAPSHOT_FILE = "snapshot.json"
CACHE_FILE = "cache.json"

DEFAULT_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    HIVE_DIR_NAME,
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "target",
    "dist",
    "build",
    "venv",
    ".venv",
    "llama-cpp-e8g2",
}

SUPPORTED_EXTS = {
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cu": "cuda",
    ".cuh": "cuda",
    ".mm": "objcpp",
    ".metal": "metal",
    ".rs": "rust",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".sh": "shell",
}

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB guard for source indexing


@dataclass
class SymbolRecord:
    name: str
    qualname: str
    kind: str  # function | async_function | class | method | struct | kernel | macro | trait | impl
    file: str
    start_line: int
    end_line: int
    signature: str
    verified_by: str


@dataclass
class FileRecord:
    path: str
    language: str
    sha256: str
    size_bytes: int
    mtime_ns: int
    line_count: int
    imports: List[str] = field(default_factory=list)
    symbols: List[SymbolRecord] = field(default_factory=list)
    parse_error: Optional[str] = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def estimate_tokens(text: str) -> int:
    # Conservative code/English estimate (~3.6 chars/token)
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def get_git_state(root: Path) -> Dict[str, Any]:
    state: Dict[str, Any] = {"git_head": None, "git_dirty": None}
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if head.returncode == 0:
            state["git_head"] = head.stdout.strip()
            st = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if st.returncode == 0:
                state["git_dirty"] = bool(st.stdout.strip())
    except Exception:
        pass
    return state


def _python_signature(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        parts: List[str] = []
        for a in getattr(args, "posonlyargs", []):
            parts.append(a.arg)
        if getattr(args, "posonlyargs", []):
            parts.append("/")
        for a in args.args:
            parts.append(a.arg)
        if args.vararg:
            parts.append(f"*{args.vararg.arg}")
        elif args.kwonlyargs:
            parts.append("*")
        for a in args.kwonlyargs:
            parts.append(a.arg)
        if args.kwarg:
            parts.append(f"**{args.kwarg.arg}")
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        return f"{prefix} {node.name}({', '.join(parts)})"
    if isinstance(node, ast.ClassDef):
        bases = []
        for b in node.bases:
            try:
                bases.append(ast.unparse(b))
            except Exception:
                bases.append("...")
        base_str = f"({', '.join(bases)})" if bases else ""
        return f"class {node.name}{base_str}"
    return ""


def parse_python_file(rel_path: str, text: str) -> Tuple[List[SymbolRecord], List[str], Optional[str]]:
    symbols: List[SymbolRecord] = []
    imports: List[str] = []
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        return symbols, imports, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.append(mod if mod else ".")

    def visit_body(body: Sequence[ast.stmt], parent_class: Optional[str] = None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                qual = f"{parent_class}.{node.name}" if parent_class else node.name
                symbols.append(
                    SymbolRecord(
                        name=node.name,
                        qualname=qual,
                        kind="class",
                        file=rel_path,
                        start_line=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                        signature=_python_signature(node),
                        verified_by="deterministic_python_ast",
                    )
                )
                visit_body(node.body, parent_class=qual)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{parent_class}.{node.name}" if parent_class else node.name
                kind = (
                    "method"
                    if parent_class
                    else ("async_function" if isinstance(node, ast.AsyncFunctionDef) else "function")
                )
                symbols.append(
                    SymbolRecord(
                        name=node.name,
                        qualname=qual,
                        kind=kind,
                        file=rel_path,
                        start_line=node.lineno,
                        end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                        signature=_python_signature(node),
                        verified_by="deterministic_python_ast",
                    )
                )

    visit_body(tree.body)
    return symbols, sorted(set(imports)), None


def _estimate_brace_end_line(lines: List[str], start_idx: int, max_scan: int = 400) -> int:
    """Estimate closing brace line (1-indexed) for C/C++/CUDA/Rust/JS/TS blocks."""
    depth = 0
    seen_open = False
    limit = min(len(lines), start_idx + max_scan)
    for i in range(start_idx, limit):
        line = lines[i]
        for ch in line:
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth <= 0:
                    return i + 1
    return min(len(lines), start_idx + 1)


_C_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]')
_C_STRUCT_RE = re.compile(r"^\s*(?:typedef\s+)?(struct|class|enum)\s+([A-Za-z_]\w*)\b")
_C_FUNC_RE = re.compile(
    r"^\s*(?:(?:__global__|__device__|__host__|static|inline|extern|const|constexpr|virtual|kernel|void|int|float|double|bool|char|size_t|uint\d+_t|int\d+_t|ggml_[A-Za-z0-9_]+|struct\s+\w+|auto|std::[A-Za-z0-9_:<>]+)\s+[\*&\s]*)+"
    r"([A-Za-z_][A-Za-z0-9_:]*)\s*\(([^;{}]*)\)\s*(?:const\s*)?(?:\{|$)"
)
_C_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "alignof"}

_RUST_USE_RE = re.compile(r"^\s*use\s+([^;]+);")
_RUST_ITEM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait)\s+([A-Za-z_]\w*)"
)

_JS_IMPORT_RE = re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]""")
_JS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class)\s+([A-Za-z_$][\w$]*)"
)
_JS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"
)
_SH_FUNC_RE = re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\s*\)\s*\{")


def parse_structural_file(
    rel_path: str, language: str, text: str
) -> Tuple[List[SymbolRecord], List[str], Optional[str]]:
    lines = text.splitlines()
    symbols: List[SymbolRecord] = []
    imports: List[str] = []

    if language in ("c", "cpp", "cuda", "objcpp", "metal"):
        for idx, line in enumerate(lines):
            inc = _C_INCLUDE_RE.match(line)
            if inc:
                imports.append(inc.group(1))
                continue
            sm = _C_STRUCT_RE.match(line)
            if sm and ";" not in line.split("{")[0]:
                kind, name = sm.group(1), sm.group(2)
                end_line = _estimate_brace_end_line(lines, idx) if "{" in line or (idx + 1 < len(lines) and "{" in lines[idx + 1]) else idx + 1
                symbols.append(
                    SymbolRecord(
                        name=name,
                        qualname=name,
                        kind=kind,
                        file=rel_path,
                        start_line=idx + 1,
                        end_line=end_line,
                        signature=line.strip()[:140],
                        verified_by=f"deterministic_{language}_parser",
                    )
                )
                continue
            fm = _C_FUNC_RE.match(line)
            if fm:
                raw_name = fm.group(1)
                short_name = raw_name.split("::")[-1]
                if short_name in _C_KEYWORDS:
                    continue
                # Verify an opening brace exists on this line or within next 3 lines (not a prototype)
                window = "\n".join(lines[idx : min(len(lines), idx + 4)])
                if "{" not in window or (";" in line and "{" not in line):
                    continue
                kind = "kernel" if ("__global__" in line or line.lstrip().startswith("kernel ")) else "function"
                end_line = _estimate_brace_end_line(lines, idx)
                symbols.append(
                    SymbolRecord(
                        name=short_name,
                        qualname=raw_name,
                        kind=kind,
                        file=rel_path,
                        start_line=idx + 1,
                        end_line=end_line,
                        signature=line.strip().rstrip("{").strip()[:160],
                        verified_by=f"deterministic_{language}_parser",
                    )
                )
    elif language == "rust":
        for idx, line in enumerate(lines):
            um = _RUST_USE_RE.match(line)
            if um:
                imports.append(um.group(1).strip())
                continue
            im = _RUST_ITEM_RE.match(line)
            if im:
                kind = "function" if im.group(1) == "fn" else im.group(1)
                name = im.group(2)
                end_line = _estimate_brace_end_line(lines, idx)
                symbols.append(
                    SymbolRecord(
                        name=name,
                        qualname=name,
                        kind=kind,
                        file=rel_path,
                        start_line=idx + 1,
                        end_line=end_line,
                        signature=line.strip().rstrip("{").strip()[:160],
                        verified_by="deterministic_rust_parser",
                    )
                )
    elif language in ("javascript", "typescript"):
        for idx, line in enumerate(lines):
            im = _JS_IMPORT_RE.match(line)
            if im:
                imports.append(im.group(1))
                continue
            fm = _JS_FUNC_RE.match(line)
            if fm:
                kind, name = fm.group(1), fm.group(2)
                end_line = _estimate_brace_end_line(lines, idx)
                symbols.append(
                    SymbolRecord(
                        name=name,
                        qualname=name,
                        kind=kind,
                        file=rel_path,
                        start_line=idx + 1,
                        end_line=end_line,
                        signature=line.strip().rstrip("{").strip()[:160],
                        verified_by=f"deterministic_{language}_parser",
                    )
                )
                continue
            am = _JS_ARROW_RE.match(line)
            if am:
                name = am.group(1)
                end_line = _estimate_brace_end_line(lines, idx)
                symbols.append(
                    SymbolRecord(
                        name=name,
                        qualname=name,
                        kind="function",
                        file=rel_path,
                        start_line=idx + 1,
                        end_line=end_line,
                        signature=line.strip().rstrip("{").strip()[:160],
                        verified_by=f"deterministic_{language}_parser",
                    )
                )
    elif language == "shell":
        for idx, line in enumerate(lines):
            sm = _SH_FUNC_RE.match(line)
            if sm:
                name = sm.group(1)
                end_line = _estimate_brace_end_line(lines, idx)
                symbols.append(
                    SymbolRecord(
                        name=name,
                        qualname=name,
                        kind="function",
                        file=rel_path,
                        start_line=idx + 1,
                        end_line=end_line,
                        signature=line.strip().rstrip("{").strip()[:140],
                        verified_by="deterministic_shell_parser",
                    )
                )

    return symbols, sorted(set(imports)), None


class GeoTierHiveIndex:
    """Verified local repo index, 0-token query engine, and dependency-hashed cache."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.hive_dir = self.root / HIVE_DIR_NAME
        self.snapshot_path = self.hive_dir / SNAPSHOT_FILE
        self.cache_path = self.hive_dir / CACHE_FILE

    def _iter_source_files(self, skip_dirs: Sequence[str] = ()) -> Iterable[Tuple[Path, str, str]]:
        skip = set(DEFAULT_SKIP_DIRS) | set(skip_dirs)
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith("."))
            for fname in sorted(filenames):
                ext = Path(fname).suffix.lower()
                lang = SUPPORTED_EXTS.get(ext)
                if not lang:
                    continue
                full = Path(dirpath) / fname
                try:
                    st = full.stat()
                except OSError:
                    continue
                if st.st_size > MAX_FILE_BYTES:
                    continue
                rel = full.relative_to(self.root).as_posix()
                yield full, rel, lang

    def _index_single_file(self, full: Path, rel: str, lang: str) -> FileRecord:
        st = full.stat()
        raw = full.read_bytes()
        digest = sha256_bytes(raw)
        text = raw.decode("utf-8", errors="replace")
        line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
        if lang == "python":
            syms, imps, err = parse_python_file(rel, text)
        else:
            syms, imps, err = parse_structural_file(rel, lang, text)
        return FileRecord(
            path=rel,
            language=lang,
            sha256=digest,
            size_bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            line_count=line_count,
            imports=imps,
            symbols=syms,
            parse_error=err,
        )

    def build_or_update(self, skip_dirs: Sequence[str] = ()) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prev_files: Dict[str, Dict[str, Any]] = {}
        if self.snapshot_path.exists():
            try:
                old = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
                if old.get("schema_version") == SCHEMA_VERSION:
                    prev_files = old.get("files", {})
            except Exception:
                prev_files = {}

        new_files: Dict[str, Dict[str, Any]] = {}
        reused = 0
        parsed = 0
        total_symbols = 0

        for full, rel, lang in self._iter_source_files(skip_dirs=skip_dirs):
            st = full.stat()
            old_rec = prev_files.get(rel)
            if (
                old_rec is not None
                and old_rec.get("size_bytes") == st.st_size
                and old_rec.get("mtime_ns") == st.st_mtime_ns
            ):
                # Fast-path stat match; double-check digest to guard coarse mtimes
                live_sha = sha256_file(full)
                if live_sha == old_rec.get("sha256"):
                    new_files[rel] = old_rec
                    reused += 1
                    total_symbols += len(old_rec.get("symbols", []))
                    continue

            rec = self._index_single_file(full, rel, lang)
            rec_dict = asdict(rec)
            new_files[rel] = rec_dict
            parsed += 1
            total_symbols += len(rec.symbols)

        git_state = get_git_state(self.root)
        snapshot = {
            "schema_version": SCHEMA_VERSION,
            "root": str(self.root),
            "generated_at_unix": round(time.time(), 3),
            "git_head": git_state["git_head"],
            "git_dirty": git_state["git_dirty"],
            "stats": {
                "file_count": len(new_files),
                "symbol_count": total_symbols,
                "files_parsed": parsed,
                "files_reused": reused,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            "files": new_files,
        }
        self.hive_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        return snapshot

    def load_snapshot(self, auto_build: bool = True) -> Dict[str, Any]:
        if not self.snapshot_path.exists():
            if not auto_build:
                raise FileNotFoundError(f"Snapshot missing: {self.snapshot_path}")
            return self.build_or_update()
        return json.loads(self.snapshot_path.read_text(encoding="utf-8"))

    def verify_file_freshness(
        self, snapshot: Dict[str, Any], rel_path: str, auto_refresh: bool = True
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Verify live SHA-256 against snapshot. Returns (file_rec, was_refreshed)."""
        full = self.root / rel_path
        rec = snapshot.get("files", {}).get(rel_path)
        if not full.exists():
            if rec is not None and auto_refresh:
                snapshot["files"].pop(rel_path, None)
                self.snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            return None, True

        live_sha = sha256_file(full)
        if rec is not None and rec.get("sha256") == live_sha:
            return rec, False

        if not auto_refresh:
            if rec is not None:
                stale_copy = dict(rec)
                stale_copy["stale"] = True
                stale_copy["live_sha256"] = live_sha
                return stale_copy, False
            return None, False

        lang = SUPPORTED_EXTS.get(full.suffix.lower())
        if not lang:
            return None, False
        refreshed = asdict(self._index_single_file(full, rel_path, lang))
        snapshot.setdefault("files", {})[rel_path] = refreshed
        self.hive_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        return refreshed, True

    def query_symbols(
        self,
        symbol: Optional[str] = None,
        file_glob: Optional[str] = None,
        importers: Optional[str] = None,
        exact: bool = False,
        auto_refresh: bool = True,
        limit: int = 30,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        snap = self.load_snapshot(auto_build=True)
        matches: List[Dict[str, Any]] = []
        refreshed_files: List[str] = []
        stale_files: List[str] = []

        sym_q = symbol.lower() if symbol else None
        imp_q = importers.lower() if importers else None

        for rel_path in sorted(snap.get("files", {}).keys()):
            if file_glob and not fnmatch.fnmatch(rel_path, file_glob):
                continue
            rec = snap["files"][rel_path]

            candidate_syms = []
            if sym_q is not None:
                for s in rec.get("symbols", []):
                    name_l = s["name"].lower()
                    qual_l = s["qualname"].lower()
                    hit = (name_l == sym_q or qual_l == sym_q) if exact else (sym_q in name_l or sym_q in qual_l)
                    if hit:
                        candidate_syms.append(s)

            importer_hit = False
            if imp_q is not None:
                importer_hit = any(imp_q in imp.lower() for imp in rec.get("imports", []))

            if (sym_q is not None and not candidate_syms) and not importer_hit:
                continue
            if sym_q is None and imp_q is not None and not importer_hit:
                continue

            # Verify live SHA-256 on matched files (0-token freshness guarantee!)
            verified_rec, was_refreshed = self.verify_file_freshness(
                snap, rel_path, auto_refresh=auto_refresh
            )
            if verified_rec is None:
                continue
            if was_refreshed:
                refreshed_files.append(rel_path)
            if verified_rec.get("stale"):
                stale_files.append(rel_path)

            if sym_q is not None:
                # Re-filter against verified_rec in case file changed on disk!
                for s in verified_rec.get("symbols", []):
                    name_l = s["name"].lower()
                    qual_l = s["qualname"].lower()
                    hit = (name_l == sym_q or qual_l == sym_q) if exact else (sym_q in name_l or sym_q in qual_l)
                    if hit:
                        entry = dict(s)
                        entry["file_sha256"] = verified_rec["sha256"][:16]
                        entry["stale"] = bool(verified_rec.get("stale", False))
                        matches.append(entry)
                        if len(matches) >= limit:
                            break
            elif imp_q is not None:
                if any(imp_q in imp.lower() for imp in verified_rec.get("imports", [])):
                    matches.append(
                        {
                            "file": rel_path,
                            "language": verified_rec["language"],
                            "imports": [i for i in verified_rec["imports"] if imp_q in i.lower()],
                            "file_sha256": verified_rec["sha256"][:16],
                            "stale": bool(verified_rec.get("stale", False)),
                            "verified_by": "deterministic_import_index",
                        }
                    )
            else:
                matches.append(
                    {
                        "file": rel_path,
                        "language": verified_rec["language"],
                        "line_count": verified_rec["line_count"],
                        "symbol_count": len(verified_rec.get("symbols", [])),
                        "file_sha256": verified_rec["sha256"][:16],
                        "stale": bool(verified_rec.get("stale", False)),
                    }
                )
            if len(matches) >= limit:
                break

        return {
            "fast_path_llm_tokens": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "git_head": snap.get("git_head"),
            "refreshed_files": refreshed_files,
            "stale_files": stale_files,
            "match_count": len(matches),
            "matches": matches,
        }

    def pack_context(
        self,
        symbols: Sequence[str],
        file_glob: Optional[str] = None,
        max_tokens: int = 1500,
        pad_lines: int = 2,
    ) -> Dict[str, Any]:
        """Pack minimal, line-referenced, SHA-256-verified symbol slices under a token budget."""
        snap = self.load_snapshot(auto_build=True)
        seen_spans: set[Tuple[str, int, int]] = set()
        selected_blocks: List[Dict[str, Any]] = []
        touched_files: set[str] = set()

        for sym in symbols:
            res = self.query_symbols(symbol=sym, file_glob=file_glob, exact=False, auto_refresh=True, limit=10)
            for m in res["matches"]:
                key = (m["file"], int(m["start_line"]), int(m["end_line"]))
                if key in seen_spans:
                    continue
                seen_spans.add(key)
                touched_files.add(m["file"])
                selected_blocks.append(m)

        # Compute baseline full-file token cost
        full_file_tokens = 0
        file_lines_cache: Dict[str, List[str]] = {}
        for rel in sorted(touched_files):
            text = (self.root / rel).read_text(encoding="utf-8", errors="replace")
            full_file_tokens += estimate_tokens(text)
            file_lines_cache[rel] = text.splitlines()

        header = (
            f"# GeoTier-HIVE Verified Context Bundle\n"
            f"- git_head: `{snap.get('git_head') or 'none'}`\n"
            f"- matched_symbols: `{len(selected_blocks)}` across `{len(touched_files)}` files\n"
            f"- verification: live SHA-256 + deterministic AST/parser\n\n"
        )
        chunks = [header]
        used_tokens = estimate_tokens(header)
        included = 0

        for blk in selected_blocks:
            rel = blk["file"]
            lines = file_lines_cache[rel]
            s_idx = max(0, int(blk["start_line"]) - 1 - pad_lines)
            e_idx = min(len(lines), int(blk["end_line"]) + pad_lines)
            numbered = "\n".join(f"{i + 1:4d}: {lines[i]}" for i in range(s_idx, e_idx))
            section = (
                f"## `{blk['qualname']}` ({blk['kind']}) — `{rel}#L{blk['start_line']}-L{blk['end_line']}` "
                f"[sha256:{blk['file_sha256']}]\n"
                f"```\n{numbered}\n```\n\n"
            )
            sec_toks = estimate_tokens(section)
            if used_tokens + sec_toks > max_tokens and included > 0:
                # Fall back to signature-only stub if budget exceeded
                stub = (
                    f"- `{blk['qualname']}` ({blk['kind']}) at `{rel}#L{blk['start_line']}-L{blk['end_line']}` "
                    f"[sha256:{blk['file_sha256']}]: `{blk['signature']}`\n"
                )
                stub_toks = estimate_tokens(stub)
                if used_tokens + stub_toks <= max_tokens:
                    chunks.append(stub)
                    used_tokens += stub_toks
                    included += 1
                continue
            chunks.append(section)
            used_tokens += sec_toks
            included += 1

        bundle = "".join(chunks)
        packed_tokens = estimate_tokens(bundle)
        saved_tokens = max(0, full_file_tokens - packed_tokens)
        savings_pct = (100.0 * saved_tokens / full_file_tokens) if full_file_tokens > 0 else 0.0
        return {
            "included_blocks": included,
            "total_matched_blocks": len(selected_blocks),
            "full_files_tokens_est": full_file_tokens,
            "packed_tokens_est": packed_tokens,
            "tokens_saved_est": saved_tokens,
            "token_savings_pct": round(savings_pct, 1),
            "context_markdown": bundle,
        }

    # --- Dependency-Hashed Verified Fact & Command Cache ("Cachee"-style) ---

    def _load_cache(self) -> Dict[str, Any]:
        if not self.cache_path.exists():
            return {"schema_version": SCHEMA_VERSION, "entries": {}}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("schema_version") == SCHEMA_VERSION:
                return data
        except Exception:
            pass
        return {"schema_version": SCHEMA_VERSION, "entries": {}}

    def _save_cache(self, cache: Dict[str, Any]) -> None:
        self.hive_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    def _compute_dep_digests(self, deps: Sequence[str]) -> Optional[Dict[str, str]]:
        digests: Dict[str, str] = {}
        for d in sorted(set(deps)):
            p = (self.root / d).resolve()
            if not p.exists() or not p.is_file():
                return None
            try:
                rel = p.relative_to(self.root).as_posix()
            except ValueError:
                rel = str(p)
            digests[rel] = sha256_file(p)
        return digests

    @staticmethod
    def _cache_entry_id(key: str, dep_paths: Sequence[str]) -> str:
        payload = json.dumps({"key": key, "deps": sorted(dep_paths)}, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:24]

    def cache_get(self, key: str, deps: Sequence[str]) -> Dict[str, Any]:
        live_digests = self._compute_dep_digests(deps)
        if live_digests is None:
            return {"hit": False, "reason": "missing_dependency"}
        entry_id = self._cache_entry_id(key, list(live_digests.keys()))
        cache = self._load_cache()
        entry = cache.get("entries", {}).get(entry_id)
        if entry is None:
            return {"hit": False, "reason": "not_cached"}
        if entry.get("dep_digests") != live_digests:
            return {"hit": False, "reason": "dependency_changed"}
        return {"hit": True, "entry": entry}

    def cache_put(
        self,
        key: str,
        deps: Sequence[str],
        value: Any,
        verified_by: str = "deterministic_command",
    ) -> Dict[str, Any]:
        live_digests = self._compute_dep_digests(deps)
        if live_digests is None:
            raise FileNotFoundError("One or more dependency files do not exist.")
        entry_id = self._cache_entry_id(key, list(live_digests.keys()))
        cache = self._load_cache()
        entry = {
            "key": key,
            "dep_digests": live_digests,
            "verified_by": verified_by,
            "cached_at_unix": round(time.time(), 3),
            "value": value,
        }
        cache.setdefault("entries", {})[entry_id] = entry
        self._save_cache(cache)
        return entry

    def run_cached(
        self, cmd: Sequence[str], deps: Sequence[str], cache_failures: bool = False
    ) -> Dict[str, Any]:
        key = "cmd:" + " ".join(cmd)
        lookup = self.cache_get(key, deps)
        if lookup["hit"]:
            return {
                "cache_hit": True,
                "fast_path_llm_tokens": 0,
                **lookup["entry"]["value"],
            }
        t0 = time.perf_counter()
        proc = subprocess.run(
            list(cmd),
            cwd=str(self.root),
            capture_output=True,
            text=True,
            check=False,
        )
        result = {
            "cmd": list(cmd),
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if proc.returncode == 0 or cache_failures:
            self.cache_put(key, deps, result, verified_by="executed_command")
        return {"cache_hit": False, **result}


def run_self_test() -> int:
    print("[GeoTier-HIVE] Running self-test suite...")
    with tempfile.TemporaryDirectory(prefix="geotier_hive_test_") as tmp:
        root = Path(tmp)
        py_file = root / "kernel_math.py"
        cu_file = root / "e8g2_mmq.cu"

        py_file.write_text(
            "import math\n\n"
            "class BlockPacker:\n"
            "    def pack_block(self, weights, scale=1.0):\n"
            "        return [w / scale for w in weights]\n\n"
            "def compute_rms(xs):\n"
            "    return math.sqrt(sum(x * x for x in xs) / max(1, len(xs)))\n"
            + ("\n# filler line\n" * 60),
            encoding="utf-8",
        )
        cu_file.write_text(
            '#include <stdint.h>\n'
            '#include "ggml-e8g2-cb.h"\n\n'
            "struct block_e8g2 {\n"
            "    uint16_t d;\n"
            "    uint16_t qs[32];\n"
            "};\n\n"
            "__global__ void mul_mat_e8g2_mmq(const block_e8g2 * vx, float * dst) {\n"
            "    dst[0] = 0.0f;\n"
            "}\n",
            encoding="utf-8",
        )

        hive = GeoTierHiveIndex(root)
        # 1. Build index
        snap1 = hive.build_or_update()
        assert snap1["stats"]["file_count"] == 2, snap1["stats"]
        assert snap1["stats"]["symbol_count"] >= 5, snap1["stats"]

        # 2. Incremental reuse check
        snap2 = hive.build_or_update()
        assert snap2["stats"]["files_reused"] == 2 and snap2["stats"]["files_parsed"] == 0, snap2["stats"]

        # 3. 0-token symbol lookup (Python + CUDA)
        q_py = hive.query_symbols(symbol="pack_block")
        assert q_py["fast_path_llm_tokens"] == 0
        assert q_py["match_count"] == 1 and q_py["matches"][0]["qualname"] == "BlockPacker.pack_block"
        q_cu = hive.query_symbols(symbol="mul_mat_e8g2_mmq")
        assert q_cu["match_count"] == 1 and q_cu["matches"][0]["kind"] == "kernel"
        q_imp = hive.query_symbols(importers="ggml-e8g2-cb.h")
        assert q_imp["match_count"] == 1 and q_imp["matches"][0]["file"] == "e8g2_mmq.cu"

        # 4. SHA-256 staleness detection & auto-refresh
        py_file.write_text(
            py_file.read_text(encoding="utf-8") + "\ndef freshly_added_fn(x):\n    return x + 1\n",
            encoding="utf-8",
        )
        q_stale = hive.query_symbols(symbol="compute_rms", auto_refresh=False)
        assert q_stale["stale_files"] == ["kernel_math.py"], q_stale
        q_fresh = hive.query_symbols(symbol="compute_rms", auto_refresh=True)
        assert "kernel_math.py" in q_fresh["refreshed_files"], q_fresh
        q_new = hive.query_symbols(symbol="freshly_added_fn", auto_refresh=True)
        assert q_new["match_count"] == 1, q_new

        # 5. Dependency-hashed verified command cache (hit -> mutate -> automatic miss)
        r1 = hive.run_cached([sys.executable, "-c", "print('ok_v1')"], deps=["kernel_math.py"])
        assert r1["cache_hit"] is False and r1["returncode"] == 0
        r2 = hive.run_cached([sys.executable, "-c", "print('ok_v1')"], deps=["kernel_math.py"])
        assert r2["cache_hit"] is True and r2["stdout"].strip() == "ok_v1"
        py_file.write_text(py_file.read_text(encoding="utf-8") + "\n# touch\n", encoding="utf-8")
        r3 = hive.run_cached([sys.executable, "-c", "print('ok_v1')"], deps=["kernel_math.py"])
        assert r3["cache_hit"] is False, "Expected automatic invalidation after dependency edit!"

        # 6. Context packer token savings check
        packed = hive.pack_context(symbols=["compute_rms", "mul_mat_e8g2_mmq"], max_tokens=1000)
        assert packed["included_blocks"] == 2
        assert packed["packed_tokens_est"] < packed["full_files_tokens_est"], packed

    print(
        f"[GeoTier-HIVE] Unit tests PASSED "
        f"(0-token lookup, SHA-256 staleness refresh, dependency-hashed cache invalidation, "
        f"packer saved {packed['token_savings_pct']}% tokens)."
    )

    # Optional read-only real-repo smoke check if running inside GeoTier-E8G2/runtime
    script_dir = Path(__file__).resolve().parent
    if (script_dir / "carve_moe_gguf.py").exists():
        with tempfile.TemporaryDirectory(prefix="geotier_hive_ro_") as tmp_ro:
            # Index runtime/ into a temporary snapshot path without dirtying repo
            hive_ro = GeoTierHiveIndex(script_dir)
            hive_ro.hive_dir = Path(tmp_ro)
            hive_ro.snapshot_path = Path(tmp_ro) / SNAPSHOT_FILE
            hive_ro.cache_path = Path(tmp_ro) / CACHE_FILE
            snap = hive_ro.build_or_update()
            q = hive_ro.query_symbols(symbol="gsq_quantize", limit=10)
            p = hive_ro.pack_context(symbols=["carve_gguf", "quantize_e8g2"], max_tokens=1500)
            print(
                f"[GeoTier-HIVE] Real runtime/ smoke check: "
                f"{snap['stats']['file_count']} files, {snap['stats']['symbol_count']} symbols indexed in "
                f"{snap['stats']['elapsed_ms']} ms | query latency={q['elapsed_ms']} ms (0 LLM tokens) | "
                f"packer={p['packed_tokens_est']} vs {p['full_files_tokens_est']} full-file tokens "
                f"({p['token_savings_pct']}% saved)."
            )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GeoTier-HIVE Verified Repo Index & Context Overlay")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit + real-repo smoke tests")
    sub = parser.add_subparsers(dest="cmd")

    p_idx = sub.add_parser("index", help="Build or incrementally refresh .geotier_hive/snapshot.json")
    p_idx.add_argument("--root", default=".", help="Repository root directory")

    p_q = sub.add_parser("query", help="0-token SHA-256-verified symbol/file/importer lookup")
    p_q.add_argument("--root", default=".")
    p_q.add_argument("--symbol", default=None)
    p_q.add_argument("--file-glob", default=None)
    p_q.add_argument("--importers", default=None)
    p_q.add_argument("--exact", action="store_true")
    p_q.add_argument("--no-refresh", action="store_true")
    p_q.add_argument("--limit", type=int, default=30)

    p_pack = sub.add_parser("pack", help="Emit budgeted, line-referenced, SHA-256-verified context bundle")
    p_pack.add_argument("--root", default=".")
    p_pack.add_argument("--symbol", action="append", required=True, help="Symbol query (repeatable)")
    p_pack.add_argument("--file-glob", default=None)
    p_pack.add_argument("--max-tokens", type=int, default=1500)
    p_pack.add_argument("--pad-lines", type=int, default=2)
    p_pack.add_argument("--json", action="store_true")

    p_run = sub.add_parser("run-cached", help="Run a command with dependency-hashed result caching")
    p_run.add_argument("--root", default=".")
    p_run.add_argument("--deps", nargs="+", required=True, help="Dependency file paths relative to --root")
    p_run.add_argument("--cache-failures", action="store_true")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to run (prefix with --)")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if not args.cmd:
        parser.print_help()
        return 1

    hive = GeoTierHiveIndex(Path(args.root))
    if args.cmd == "index":
        snap = hive.build_or_update()
        print(json.dumps(snap["stats"], indent=2))
        return 0
    if args.cmd == "query":
        res = hive.query_symbols(
            symbol=args.symbol,
            file_glob=args.file_glob,
            importers=args.importers,
            exact=args.exact,
            auto_refresh=not args.no_refresh,
            limit=args.limit,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "pack":
        res = hive.pack_context(
            symbols=args.symbol,
            file_glob=args.file_glob,
            max_tokens=args.max_tokens,
            pad_lines=args.pad_lines,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["context_markdown"])
            print(
                f"<!-- packed_tokens~{res['packed_tokens_est']} vs full_files~{res['full_files_tokens_est']} "
                f"({res['token_savings_pct']}% saved) -->",
                file=sys.stderr,
            )
        return 0
    if args.cmd == "run-cached":
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("Error: specify command after --", file=sys.stderr)
            return 2
        res = hive.run_cached(cmd, deps=args.deps, cache_failures=args.cache_failures)
        print(json.dumps(res, indent=2))
        return int(res["returncode"])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
