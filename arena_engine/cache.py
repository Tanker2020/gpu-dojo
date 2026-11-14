"""Export cache for language-neutral arena tests (A1.1).

The generated CUDA export binary writes one directory per test:

    build/arena-cache/<slug>/<key>/manifest.json
    build/arena-cache/<slug>/<key>/tests/000/test.json
    build/arena-cache/<slug>/<key>/tests/000/test.case
    build/arena-cache/<slug>/<key>/tests/000/A.bin
    build/arena-cache/<slug>/<key>/tests/000/C_exp.bin

`manifest.json` is the language-neutral description the Triton driver reads;
`test.json` is one test's data and `test.case` is the whitespace descriptor the
C++ `--check` mode uses to rebuild the same `Case` and run the same
`arena_compare` / `check_<out>` code.

A key is validated before it is reused: schema, key, test names, every header,
`test.case`, and every cached `.bin`'s existence and size.  The actual
`max_bytes` threshold is part of the key and is checked in the manifest.  The
cached `.bin` contents are not hashed on every hit (that would cost a full read
of every cached test), so a same-size corruption of a cached `.bin` is not
detected.  Runtime tests keep their headers and descriptor after their payload
is deleted, so the key still hits and only the large bins are regenerated.  A
cross-process `fcntl` lock serializes export/cleanup for a key, manifests are
written atomically, and prune keeps keys touched in the last 10 minutes.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checker"))
import runner  # noqa: E402

from . import spec  # noqa: E402

EXPORT_FORMAT = "arena-export-2"
EXPORT_MAX_TEST_BYTES = 256 * 1024 * 1024
ARENA_CACHE = runner.BUILD / "arena-cache"
ARENA_TRITON_BUILD = runner.BUILD / "arena-triton"
EXPORT_TIMEOUT = 600
EXPORT_ONE_TIMEOUT = 180

DTYPES = {"float": "float32", "double": "float64", "int": "int32", "unsigned int": "uint32",
          "int8_t": "int8", "uint8_t": "uint8", "int64_t": "int64", "half": "float16"}
TOKENS = {"float": "f32", "double": "f64", "int": "i32", "unsigned int": "u32",
          "int8_t": "i8", "uint8_t": "u8", "int64_t": "i64", "half": "f16"}


class ExportError(RuntimeError):
    pass


def dtype_for(ptype: str) -> str:
    try:
        return DTYPES[ptype]
    except KeyError:
        raise spec.SpecError(f"no dtype mapping for {ptype!r}")


_gpu_name: str | None = None
_nvcc_version: str | None = None


def _gpu() -> str:
    global _gpu_name
    if _gpu_name is None:
        _gpu_name = runner.gpu_info().get("name", "unknown")
    return _gpu_name


def _nvcc() -> str:
    global _nvcc_version
    if _nvcc_version is None:
        try:
            p = subprocess.run([runner.NVCC, "--version"], capture_output=True, text=True, timeout=20)
            _nvcc_version = (p.stdout or p.stderr or "unknown").strip()[-2000:]
        except Exception:
            _nvcc_version = "unknown"
    return _nvcc_version


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def export_key(problem: spec.Problem, tests: list[dict] | None, has_oracle: bool,
               max_bytes: int | None = None) -> str:
    if max_bytes is None:
        max_bytes = EXPORT_MAX_TEST_BYTES
    oracle = (problem.dir / "cuda" / "solution.cu").read_text() if has_oracle else ""
    return runner._hash(
        problem.reference_h(),
        json.dumps(problem.meta, sort_keys=True),
        (ROOT / "arena_engine" / "gen_cuda.py").read_text(),
        (ROOT / "arena_engine" / "spec.py").read_text(),
        (ROOT / "arena_engine" / "cache.py").read_text(),
        (runner.CHECKER / "harness.cuh").read_text(),
        oracle,
        EXPORT_FORMAT,
        str(max_bytes),
        _nvcc(),
        runner.ARCH,
        _gpu(),
        json.dumps(tests or [], sort_keys=True),
    )


def cache_dir(problem: spec.Problem, key: str) -> Path:
    return ARENA_CACHE / problem.slug / key


def lock_path(problem: spec.Problem, key: str) -> Path:
    return ARENA_CACHE / problem.slug / f".{key}.lock"


def lease_path(problem: spec.Problem, key: str) -> Path:
    """Held for the whole duration of a run, so prune never removes a live key."""
    return ARENA_CACHE / problem.slug / f".{key}.lease"


@contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            f.close()


def load_manifest(path_or_dir) -> dict:
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "manifest.json"
    return json.loads(p.read_text())


def _header_path(d: Path, index: int) -> Path:
    return d / "tests" / f"{index:03d}" / "test.json"


def _read_headers(d: Path, requested: list[dict]) -> list[dict]:
    out = []
    for t in requested:
        i = t.get("index", len(out))
        f = _header_path(d, i)
        if not f.exists():
            raise ExportError(f"missing {f.relative_to(d)}")
        out.append(json.loads(f.read_text()))
    return out


def _manifest(problem: spec.Problem, key: str, d: Path, requested: list[dict], headers: list[dict],
              has_oracle: bool, max_bytes: int) -> dict:
    checks = {}
    for p in problem.params:
        if p["role"] in ("out", "inout"):
            chk = dict(spec.check_for(problem, p["name"]))
            if chk.get("mode") == "custom":
                chk["custom"] = f"check_{p['name']}"
            checks[p["name"]] = chk
    params = []
    for p in problem.params:
        params.append({"name": p["name"], "type": p["type"], "role": p["role"],
                       "dtype": dtype_for(p["type"])})
    tests = []
    total = runtime = 0
    for h in headers:
        source = "cache" if h.get("cached") else "runtime"
        nbytes = int(h.get("nbytes", 0))
        if source == "cache":
            total += nbytes
        else:
            runtime += nbytes
        tests.append({"index": h["index"], "name": h["name"], "example": bool(h.get("example")),
                      "heavy": bool(h.get("heavy")), "oracle": h.get("oracle", "cpu"),
                      "bench": h.get("bench"), "source": source,
                      "header": f"tests/{h['index']:03d}/test.json", "nbytes": nbytes})
    oracle_src = (problem.dir / "cuda" / "solution.cu").read_text() if has_oracle else ""
    return {
        "schema": 1,
        "format": EXPORT_FORMAT,
        "problem": {"id": problem.id, "slug": problem.slug, "title": problem.title,
                    "difficulty": problem.difficulty, "kind": problem.kind},
        "key": key,
        "generated": time.time(),
        "generator": "arena_engine.gen_cuda.generate(export=True)",
        "hashes": {
            "reference_h": _sha(problem.reference_h()),
            "meta": _sha(json.dumps(problem.meta, sort_keys=True)),
            "gen_cuda": _sha((ROOT / "arena_engine" / "gen_cuda.py").read_text()),
            "spec": _sha((ROOT / "arena_engine" / "spec.py").read_text()),
            "cache": _sha((ROOT / "arena_engine" / "cache.py").read_text()),
            "harness_cuh": _sha((runner.CHECKER / "harness.cuh").read_text()),
            "oracle_solution": _sha(oracle_src) if oracle_src else None,
        },
        "arch": runner.ARCH,
        "gpu": _gpu(),
        "nvcc": _nvcc(),
        "max_bytes": max_bytes,
        "bench_inout_ok": bool(problem.meta.get("bench_inout_ok")),
        "params": params,
        "checks": checks,
        "tests": tests,
        "total_bytes": total,
        "runtime_bytes": runtime,
    }


def _wanted_names(problem: spec.Problem, tests: list[dict] | None) -> list[str]:
    if tests is None:
        return [t.get("name", f"Test {i + 1}") for i, t in enumerate(problem.tests)]
    return [t["name"] for t in tests]


def _write_manifest(mf: Path, m: dict) -> None:
    tmp = mf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=1))
    os.replace(tmp, mf)


def _valid_case_file(d: Path, h: dict, problem: spec.Problem) -> None:
    td = d / "tests" / f"{int(h['index']):03d}"
    case = td / "test.case"
    if not case.is_file() or case.stat().st_size == 0:
        raise ExportError(f"missing/empty {case}")
    arrays = h.get("arrays") or {}
    scalars = h.get("scalars") or {}
    scalar_types = {p["name"]: p["type"] for p in problem.scalar_params}
    seen_arrays, seen_scalars = set(), set()

    def number(text: str, typ: str):
        if typ in ("float", "double"):
            return float(text)
        return int(text)

    def same_number(got, want, typ: str) -> bool:
        if typ in ("float", "double"):
            g, w = float(got), float(want)
            return (math.isnan(g) and math.isnan(w)) or g == w
        return int(got) == int(want)

    for line in case.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "scalar":
            if len(parts) != 4:
                raise ExportError(f"bad scalar line: {line!r}")
            name, token, value = parts[1], parts[2], parts[3]
            if name in seen_scalars:
                raise ExportError(f"duplicate scalar {name!r} in test.case")
            if name not in scalars or name not in scalar_types:
                raise ExportError(f"test.case references unknown scalar {name!r}")
            typ = scalar_types[name]
            if token != TOKENS.get(typ):
                raise ExportError(f"test.case dtype mismatch for scalar {name!r}")
            try:
                parsed = number(value, typ)
            except ValueError:
                raise ExportError(f"test.case has a bad value for scalar {name!r}")
            if not same_number(parsed, scalars[name], typ):
                raise ExportError(f"test.case value mismatch for scalar {name!r}")
            seen_scalars.add(name)
        elif parts[0] == "array":
            if len(parts) != 8:
                raise ExportError(f"bad array line: {line!r}")
            name, role, token, count, inp, exp, got = parts[1], parts[2], parts[3], parts[4], parts[5], parts[6], parts[7]
            if name in seen_arrays:
                raise ExportError(f"duplicate array {name!r} in test.case")
            a = arrays.get(name)
            if a is None:
                raise ExportError(f"test.case references unknown array {name!r}")
            if role != a.get("role") or token != TOKENS.get(_type_for_dtype(a.get("dtype"))):
                raise ExportError(f"test.case role/dtype mismatch for {name!r}")
            try:
                n = int(a.get("nbytes", 0)) // _itemsize(a.get("dtype"))
            except (TypeError, ZeroDivisionError):
                raise ExportError(f"bad array nbytes for {name!r}")
            if int(count) != n:
                raise ExportError(f"test.case count mismatch for {name!r}")
            if role == "in":
                if inp != a.get("input") or inp != f"{name}.bin" or exp != "-" or got != "-":
                    raise ExportError(f"test.case input/output files mismatch for {name!r}")
            elif role == "out":
                if inp != "-" or exp != a.get("expected") or exp != f"{name}_exp.bin" or got != f"{name}_got.bin":
                    raise ExportError(f"test.case expected/got files mismatch for {name!r}")
            elif role == "inout":
                if (inp != a.get("input") or inp != f"{name}_in.bin" or exp != a.get("expected")
                        or exp != f"{name}_exp.bin" or got != f"{name}_got.bin"):
                    raise ExportError(f"test.case input/expected/got files mismatch for {name!r}")
            else:
                raise ExportError(f"test.case has unknown role {role!r}")
            seen_arrays.add(name)
        else:
            raise ExportError(f"bad test.case line: {line!r}")
    if seen_arrays != set(arrays) or seen_scalars != set(scalars):
        raise ExportError("test.case does not name exactly the test's arrays/scalars")


def _type_for_dtype(dtype: str) -> str:
    for k, v in DTYPES.items():
        if v == dtype:
            return k
    return ""


def _itemsize(dtype: str) -> int:
    return {"float64": 8, "int64": 8, "float32": 4, "int32": 4, "uint32": 4,
            "int8": 1, "uint8": 1, "float16": 2}.get(dtype, 0)


def _validate_manifest(m: dict, d: Path, problem: spec.Problem, key: str,
                       tests: list[dict] | None, has_oracle: bool, max_bytes: int) -> dict:
    if not isinstance(m, dict) or m.get("schema") != 1 or m.get("format") != EXPORT_FORMAT:
        raise ExportError("bad manifest schema/format")
    if m.get("key") != key:
        raise ExportError("manifest key mismatch")
    if int(m.get("max_bytes", -1)) != int(max_bytes):
        raise ExportError("manifest max-bytes mismatch")
    oracle_src = (problem.dir / "cuda" / "solution.cu").read_text() if has_oracle else ""
    expected_hashes = {
        "reference_h": _sha(problem.reference_h()),
        "meta": _sha(json.dumps(problem.meta, sort_keys=True)),
        "gen_cuda": _sha((ROOT / "arena_engine" / "gen_cuda.py").read_text()),
        "spec": _sha((ROOT / "arena_engine" / "spec.py").read_text()),
        "cache": _sha((ROOT / "arena_engine" / "cache.py").read_text()),
        "harness_cuh": _sha((runner.CHECKER / "harness.cuh").read_text()),
        "oracle_solution": _sha(oracle_src) if oracle_src else None,
    }
    if m.get("hashes") != expected_hashes:
        raise ExportError("manifest source hashes mismatch")
    if [t.get("name") for t in m.get("tests", [])] != _wanted_names(problem, tests):
        raise ExportError("manifest test names mismatch")
    if not isinstance(m.get("params"), list) or not isinstance(m.get("checks"), dict):
        raise ExportError("bad manifest params/checks")
    total = runtime = 0
    for t in m["tests"]:
        if not isinstance(t, dict) or not isinstance(t.get("index"), int):
            raise ExportError("bad manifest test entry")
        td = d / "tests" / f"{t['index']:03d}"
        hf = td / "test.json"
        if not hf.is_file():
            raise ExportError(f"missing {hf}")
        h = json.loads(hf.read_text())
        if not isinstance(h, dict) or h.get("schema") != 1 or h.get("index") != t["index"]:
            raise ExportError(f"bad header {hf}")
        if h.get("name") != t["name"] or int(h.get("nbytes", -1)) != int(t.get("nbytes", -2)):
            raise ExportError(f"header mismatch {hf}")
        arrays = h.get("arrays")
        if not isinstance(arrays, dict) or not isinstance(h.get("scalars"), dict):
            raise ExportError(f"bad header arrays/scalars {hf}")
        _valid_case_file(d, h, problem)
        n = int(h["nbytes"])
        if t.get("source") == "cache":
            total += n
            for name, a in arrays.items():
                for field in ("input", "expected"):
                    fn = a.get(field)
                    if not fn:
                        continue
                    f = td / fn
                    if not f.is_file() or f.stat().st_size != int(a.get("nbytes", -1)):
                        raise ExportError(f"missing/wrong-size {f}")
        else:
            runtime += n
    if int(m.get("total_bytes", -1)) != total or int(m.get("runtime_bytes", -1)) != runtime:
        raise ExportError("manifest byte totals mismatch")
    return m


def ensure_manifest(problem: spec.Problem, export_bin: Path, key: str, tests: list[dict] | None,
                    has_oracle: bool, max_bytes: int = EXPORT_MAX_TEST_BYTES) -> tuple[dict, bool]:
    """Return (manifest, was_cached).  Atomic, cross-process safe."""
    d = cache_dir(problem, key)
    mf = d / "manifest.json"
    with file_lock(lock_path(problem, key)):
        if mf.exists():
            try:
                m = _validate_manifest(load_manifest(mf), d, problem, key, tests, has_oracle, max_bytes)
                return m, True
            except Exception:
                pass
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        cmd = [str(export_bin), "--out", str(d), "--max-bytes", str(max_bytes)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=EXPORT_TIMEOUT)
        except subprocess.TimeoutExpired:
            shutil.rmtree(d, ignore_errors=True)
            raise ExportError(f"test-data export timed out after {EXPORT_TIMEOUT}s")
        if p.returncode != 0:
            log = (p.stdout or "") + (p.stderr or "")
            shutil.rmtree(d, ignore_errors=True)
            raise ExportError("test-data export failed:\n" + log[-4000:])
        requested = tests if tests is not None else problem.tests
        headers = _read_headers(d, requested)
        m = _manifest(problem, key, d, requested, headers, has_oracle, max_bytes)
        _write_manifest(mf, m)
        _prune(problem.slug, keep=2, current=key)
        return m, False


def export_one(export_bin: Path, d: Path, name: str, lock: Path | None = None) -> dict:
    """Generate one runtime test (or regenerate a test) into an existing key dir."""
    cmd = [str(export_bin), "--out", str(d), "--only", name, "--force"]
    cm = file_lock(lock) if lock is not None else _null_lock()
    with cm:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=EXPORT_ONE_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise ExportError(f"generating test {name!r} timed out after {EXPORT_ONE_TIMEOUT}s")
        if p.returncode != 0:
            raise ExportError(f"generating test {name!r} failed:\n" + ((p.stdout or "") + (p.stderr or ""))[-2000:])
        return json.loads((d / "tests" / f"{_index_of(d, name):03d}" / "test.json").read_text())


@contextmanager
def _null_lock():
    yield


def _index_of(d: Path, name: str) -> int:
    m = load_manifest(d)
    for t in m["tests"]:
        if t["name"] == name:
            return int(t["index"])
    raise ExportError(f"unknown test {name!r}")


def cleanup_runtime(d: Path, manifest: dict, lock: Path | None = None) -> list[str]:
    """Delete runtime payload .bin files but keep test.json/test.case.

    Keeping the trusted header and descriptor means the next run's
    ensure_manifest is a cache hit; only the large bins are regenerated.
    """
    removed = []
    cm = file_lock(lock) if lock is not None else _null_lock()
    with cm:
        for t in manifest.get("tests", []):
            if t.get("source") != "runtime":
                continue
            td = d / "tests" / f"{int(t['index']):03d}"
            if not td.is_dir():
                continue
            for f in td.glob("*.bin"):
                f.unlink(missing_ok=True)
            removed.append(td.name)
        for td in (d / "tests").glob("*.tmp") if (d / "tests").is_dir() else []:
            shutil.rmtree(td, ignore_errors=True)
    return removed


def cleanup_got(d: Path, index: int) -> None:
    td = d / "tests" / f"{int(index):03d}"
    if td.is_dir():
        for f in td.glob("*_got.bin"):
            f.unlink(missing_ok=True)


def _try_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def _safe_mtime(p: Path) -> float:
    try:
        mf = p / "manifest.json"
        if mf.is_file():
            return mf.stat().st_mtime
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _prune(slug: str, keep: int = 2, current: str | None = None) -> None:
    parent = ARENA_CACHE / slug
    try:
        if not parent.is_dir():
            return
        dirs = []
        for x in parent.iterdir():
            try:
                if x.is_dir():
                    dirs.append(x)
            except OSError:
                continue
        dirs.sort(key=_safe_mtime, reverse=True)
    except OSError:
        return
    now = time.time()
    for x in dirs[keep:]:
        if current and x.name == current:
            continue
        if now - _safe_mtime(x) < 600:
            continue          # touched recently: a build→run gap may still need it
        try:
            lock = _try_lock(parent / f".{x.name}.lock")
        except OSError:
            continue
        if lock is None:
            continue          # another process is using this key
        try:
            lease = _try_lock(parent / f".{x.name}.lease")
        except OSError:
            lease = None
        if lease is None:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            finally:
                lock.close()
            continue          # a live run holds the lease
        try:
            shutil.rmtree(x, ignore_errors=True)
        finally:
            for f in (lease, lock):
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                finally:
                    f.close()
