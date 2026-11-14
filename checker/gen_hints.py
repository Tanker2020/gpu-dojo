#!/usr/bin/env python3
"""Generate web/hints_data.js (static autocomplete data).

Run with the Triton venv's Python, which has triton 3.9.0 and torch:

    /root/Cuda_Code/toolchains/triton-venv/bin/python checker/gen_hints.py

The output is deliberately a checked-in static file; the browser never imports
Python.  Regenerate it only when the Triton version or the curated CUDA list
changes.  `triton.language` names, signatures and first docstring lines are read
from the installed package; the CUDA API list is curated here.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import json
import keyword
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "hints_data.js"

# C++ keywords and common types.
CPP = """
alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t
class compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield
decltype default delete do double dynamic_cast else enum explicit export extern false float for friend
goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private
protected public register reinterpret_cast requires return short signed sizeof static static_assert
static_cast struct switch template this thread_local throw true try typedef typeid typename union
unsigned using virtual void volatile wchar_t while xor xor_eq size_t ptrdiff_t int8_t uint8_t int16_t
uint16_t int32_t uint32_t int64_t uint64_t half __half __half2 float2 float3 float4 int2 int3 int4
uint2 uint4 double2 dim3 bool3 uchar3 short2
""".split()

CUDA_EXTRA = [
    # qualifiers / built-ins
    ("__global__", "void __global__ kernel(args...)", "Kernel entry point, called from the host with <<<grid, block>>>."),
    ("__device__", "__device__ T f(args...)", "Function runs on the GPU; callable from kernels and device code."),
    ("__host__", "__host__ T f(args...)", "Function runs on the host (the default)."),
    ("__shared__", "__shared__ T tile[N];", "Block-local memory shared by every thread in the block."),
    ("__constant__", "__constant__ T table[N];", "Read-only device memory, cached, written by the host."),
    ("__restrict__", "T* __restrict__ p", "Promise that this pointer does not alias another pointer."),
    ("__launch_bounds__", "__launch_bounds__(maxThreads, minBlocks)", "Tell the compiler the launch bounds of a kernel."),
    ("__align__", "__align__(n) T x", "Request n-byte alignment."),
    ("__forceinline__", "__forceinline__ T f(args...)", "Ask the compiler to inline this function."),
    ("__noinline__", "__noinline__ T f(args...)", "Ask the compiler not to inline this function."),
    ("threadIdx", "dim3 threadIdx", "Thread index inside its block (x, y, z)."),
    ("blockIdx", "dim3 blockIdx", "Block index inside the grid (x, y, z)."),
    ("blockDim", "dim3 blockDim", "Number of threads in one block (x, y, z)."),
    ("gridDim", "dim3 gridDim", "Number of blocks in the grid (x, y, z)."),
    ("warpSize", "int warpSize", "Threads per warp (32 on every current NVIDIA GPU)."),
    # synchronisation / warp intrinsics
    ("__syncthreads", "void __syncthreads()", "Barrier: every thread in the block must reach it."),
    ("__syncwarp", "void __syncwarp(unsigned mask = 0xffffffff)", "Barrier for the threads named in mask."),
    ("__shfl_sync", "T __shfl_sync(unsigned mask, T var, int srcLane, int width = warpSize)", "Broadcast var from srcLane to the other lanes."),
    ("__shfl_up_sync", "T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width = warpSize)", "Read var from lane - delta."),
    ("__shfl_down_sync", "T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = warpSize)", "Read var from lane + delta."),
    ("__shfl_xor_sync", "T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width = warpSize)", "Read var from lane xor laneMask (butterfly)."),
    ("__ballot_sync", "unsigned __ballot_sync(unsigned mask, int predicate)", "One bit per lane: the predicate for every active lane."),
    ("__any_sync", "int __any_sync(unsigned mask, int predicate)", "True when any lane in mask has a true predicate."),
    ("__all_sync", "int __all_sync(unsigned mask, int predicate)", "True when every lane in mask has a true predicate."),
    ("__activemask", "unsigned __activemask()", "The lanes that are currently active."),
    ("__popc", "int __popc(unsigned x)", "Population count of a 32-bit value."),
    ("__popcll", "int __popcll(unsigned long long x)", "Population count of a 64-bit value."),
    ("__clz", "int __clz(unsigned x)", "Count leading zeros."),
    ("__ffs", "int __ffs(unsigned x)", "Index of the least-significant set bit (1-based)."),
    ("__ldg", "T __ldg(const T* ptr)", "Load through the read-only data cache."),
    ("__ldca", "T __ldca(const T* ptr)", "Load with cache-at-all-levels policy."),
    ("__ldcg", "T __ldcg(const T* ptr)", "Load with cache-global policy."),
    ("__ldcs", "T __ldcs(const T* ptr)", "Load with streaming policy."),
    ("__ldlu", "T __ldlu(const T* ptr)", "Load with last-use policy."),
    ("__stcg", "void __stcg(T* ptr, T value)", "Store with cache-global policy."),
    ("__stcs", "void __stcs(T* ptr, T value)", "Store with streaming policy."),
    ("__stwt", "void __stwt(T* ptr, T value)", "Store with write-through policy."),
    # atomics
    ("atomicAdd", "T atomicAdd(T* address, T val)", "Atomically add val to *address and return the old value."),
    ("atomicSub", "T atomicSub(T* address, T val)", "Atomically subtract val from *address."),
    ("atomicMin", "T atomicMin(T* address, T val)", "Atomically keep the smaller value."),
    ("atomicMax", "T atomicMax(T* address, T val)", "Atomically keep the larger value."),
    ("atomicExch", "T atomicExch(T* address, T val)", "Atomically replace *address with val."),
    ("atomicCAS", "T atomicCAS(T* address, T compare, T val)", "Compare-and-swap: store val when *address == compare."),
    ("atomicInc", "unsigned atomicInc(unsigned* address, unsigned val)", "Atomically increment modulo val + 1."),
    ("atomicDec", "unsigned atomicDec(unsigned* address, unsigned val)", "Atomically decrement modulo val + 1."),
    ("atomicAnd", "T atomicAnd(T* address, T val)", "Atomically AND val into *address."),
    ("atomicOr", "T atomicOr(T* address, T val)", "Atomically OR val into *address."),
    ("atomicXor", "T atomicXor(T* address, T val)", "Atomically XOR val into *address."),
    # math intrinsics
    ("fmaf", "float fmaf(float a, float b, float c)", "Fused multiply-add a * b + c with one rounding step."),
    ("fma", "double fma(double a, double b, double c)", "Double-precision fused multiply-add."),
    ("__expf", "float __expf(float x)", "Fast approximate e**x."),
    ("__logf", "float __logf(float x)", "Fast approximate natural logarithm."),
    ("__powf", "float __powf(float base, float exponent)", "Fast approximate power."),
    ("__sinf", "float __sinf(float x)", "Fast approximate sine."),
    ("__cosf", "float __cosf(float x)", "Fast approximate cosine."),
    ("rsqrtf", "float rsqrtf(float x)", "Reciprocal square root, 1/sqrt(x)."),
    ("sqrtf", "float sqrtf(float x)", "Square root."),
    ("fabsf", "float fabsf(float x)", "Absolute value."),
    ("min", "T min(T a, T b)", "Smaller of two values (also float2/float3 overloads)."),
    ("max", "T max(T a, T b)", "Larger of two values (also float2/float3 overloads)."),
    ("abs", "T abs(T x)", "Absolute value for integer types."),
    # runtime API
    ("cudaMalloc", "cudaError_t cudaMalloc(void** devPtr, size_t size)", "Allocate device memory."),
    ("cudaFree", "cudaError_t cudaFree(void* devPtr)", "Free device memory."),
    ("cudaMemcpy", "cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)", "Synchronous copy between host and device."),
    ("cudaMemcpyAsync", "cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = 0)", "Asynchronous copy on a stream."),
    ("cudaMemset", "cudaError_t cudaMemset(void* devPtr, int value, size_t count)", "Fill device memory with a byte value."),
    ("cudaMemsetAsync", "cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = 0)", "Asynchronous memset on a stream."),
    ("cudaDeviceSynchronize", "cudaError_t cudaDeviceSynchronize()", "Wait for all preceding work on the device."),
    ("cudaGetLastError", "cudaError_t cudaGetLastError()", "Return and clear the last CUDA error."),
    ("cudaGetErrorString", "const char* cudaGetErrorString(cudaError_t error)", "Human-readable text for a CUDA error."),
    ("cudaStreamCreate", "cudaError_t cudaStreamCreate(cudaStream_t* pStream)", "Create a stream."),
    ("cudaStreamDestroy", "cudaError_t cudaStreamDestroy(cudaStream_t stream)", "Destroy a stream."),
    ("cudaStreamSynchronize", "cudaError_t cudaStreamSynchronize(cudaStream_t stream)", "Wait for all work on one stream."),
    ("cudaEventCreate", "cudaError_t cudaEventCreate(cudaEvent_t* event)", "Create an event."),
    ("cudaEventRecord", "cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0)", "Record an event on a stream."),
    ("cudaEventSynchronize", "cudaError_t cudaEventSynchronize(cudaEvent_t event)", "Wait until an event has been recorded."),
    ("cudaEventElapsedTime", "cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end)", "Elapsed milliseconds between two events."),
    ("cudaEventDestroy", "cudaError_t cudaEventDestroy(cudaEvent_t event)", "Destroy an event."),
    ("cudaMemcpyHostToDevice", "cudaMemcpyKind cudaMemcpyHostToDevice", "Copy direction: host -> device."),
    ("cudaMemcpyDeviceToHost", "cudaMemcpyKind cudaMemcpyDeviceToHost", "Copy direction: device -> host."),
    ("cudaMemcpyDeviceToDevice", "cudaMemcpyKind cudaMemcpyDeviceToDevice", "Copy direction: device -> device."),
    ("cudaSuccess", "cudaError_t cudaSuccess", "The no-error result."),
    # vector types / constructors
    ("make_float2", "float2 make_float2(float x, float y)", "Build a float2."),
    ("make_float3", "float3 make_float3(float x, float y, float z)", "Build a float3."),
    ("make_float4", "float4 make_float4(float x, float y, float z, float w)", "Build a float4."),
    ("make_int2", "int2 make_int2(int x, int y)", "Build an int2."),
    ("make_int4", "int4 make_int4(int x, int y, int z, int w)", "Build an int4."),
    # WMMA
    ("nvcuda::wmma::fragment", "nvcuda::wmma::fragment<Use, M, N, K, T, Layout> frag;", "A WMMA matrix fragment."),
    ("nvcuda::wmma::load_matrix_sync", "void nvcuda::wmma::load_matrix_sync(Fragment& frag, const T* ptr, size_t ldm)", "Load one matrix fragment from memory."),
    ("nvcuda::wmma::mma_sync", "void nvcuda::wmma::mma_sync(Fragment& d, const Fragment& a, const Fragment& b, const Fragment& c)", "D = A * B + C on the tensor cores."),
    ("nvcuda::wmma::store_matrix_sync", "void nvcuda::wmma::store_matrix_sync(T* ptr, const Fragment& frag, size_t ldm, Layout layout)", "Store a fragment back to memory."),
    ("nvcuda::wmma::fill_fragment", "void nvcuda::wmma::fill_fragment(Fragment& frag, T value)", "Set every fragment element to value."),
    ("nvcuda::wmma::matrix_a", "nvcuda::wmma::matrix_a", "Layout tag: the fragment is the A matrix."),
    ("nvcuda::wmma::matrix_b", "nvcuda::wmma::matrix_b", "Layout tag: the fragment is the B matrix."),
    ("nvcuda::wmma::accumulator", "nvcuda::wmma::accumulator", "Layout tag: the fragment is the accumulator."),
    ("nvcuda::wmma::row_major", "nvcuda::wmma::row_major", "Row-major matrix layout."),
    ("nvcuda::wmma::col_major", "nvcuda::wmma::col_major", "Column-major matrix layout."),
]

# Torch constructors/queries the arena allowlist permits.
TORCH_ALLOW = [
    "empty", "zeros", "ones", "full", "empty_like", "zeros_like", "ones_like", "full_like",
    "arange", "tensor", "device", "finfo", "iinfo", "numel", "float16", "float32", "float64",
    "int8", "uint8", "int32", "int64",
]
TORCH_DOC = {
    "empty": "Allocate an uninitialized tensor.",
    "zeros": "Allocate a tensor filled with zeros.",
    "ones": "Allocate a tensor filled with ones.",
    "full": "Allocate a tensor filled with a scalar.",
    "empty_like": "Allocate an uninitialized tensor with the shape/dtype of another.",
    "zeros_like": "Allocate a zero tensor with the shape/dtype of another.",
    "ones_like": "Allocate a tensor of ones like another.",
    "full_like": "Allocate a filled tensor like another.",
    "arange": "Contiguous integer/float values in [start, end).",
    "tensor": "Build a tensor from data.",
    "device": "A torch device (type and optional index).",
    "finfo": "Floating-point type information.",
    "iinfo": "Integer type information.",
    "numel": "Number of elements in a tensor.",
}


def _first_doc(obj) -> str:
    doc = inspect.getdoc(obj) or ""
    line = doc.splitlines()[0].strip() if doc else ""
    line = re.sub(r":(?:code|math|class|func|meth|attr):`([^`]*)`", r"\1", line)
    return line.strip()


def _sig(obj) -> str:
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""
    sig = re.sub(r",?\s*_semantic=None", "", sig)
    sig = re.sub(r",?\s*_generator=[^,)]*", "", sig)
    return sig.strip()


def triton_entries() -> list[dict]:
    import torch
    import triton
    import triton.language as tl

    out: dict[str, dict] = {}
    for name in sorted(dir(tl)):
        if name.startswith("_"):
            continue
        obj = getattr(tl, name)
        out["tl." + name] = {"name": "tl." + name, "sig": _sig(obj), "doc": _first_doc(obj)}
    for name, sig, doc in [
        ("triton.jit", "(fn)", "Mark a Python function as a Triton kernel."),
        ("triton.cdiv", "(a, b)", "Ceiling division: (a + b - 1) // b."),
        ("triton.next_power_of_2", "(n)", "Smallest power of two >= n."),
        ("triton.Config", "(kwargs, num_warps=4, num_stages=3, ...)", "One autotune configuration."),
        ("triton.autotune", "(configs, key, ...)", "Try several Configs and keep the fastest."),
    ]:
        out[name] = {"name": name, "sig": sig, "doc": doc}
    for name in TORCH_ALLOW:
        obj = getattr(torch, name, None)
        if obj is None:
            continue
        full = "torch." + name
        sig = _sig(obj)
        if name == "device":
            sig = "(type, index=None)"
        elif name in ("finfo", "iinfo"):
            sig = "(dtype)"
        out[full] = {"name": full, "sig": sig, "doc": TORCH_DOC.get(name, _first_doc(obj))}
    for name, sig, doc in [
        ("torch.cuda.synchronize", "(device=None)", "Wait for all work on the current device."),
        ("torch.cuda.current_device", "()", "Index of the current CUDA device."),
        ("torch.cuda.device_count", "()", "Number of visible CUDA devices."),
        ("torch.cuda.is_available", "()", "Whether torch can see a CUDA device."),
        ("torch.cuda.get_device_properties", "(device=None)", "Properties of one CUDA device."),
        ("torch.cuda.current_stream", "(device=None)", "The current CUDA stream."),
        ("Tensor.new_empty", "(size, dtype=None, device=None)", "New uninitialized tensor with this dtype/device."),
        ("Tensor.new_zeros", "(size, dtype=None, device=None)", "New zero tensor with this dtype/device."),
    ]:
        out[name] = {"name": name, "sig": sig, "doc": doc}
    for name in keyword.kwlist:
        out[name] = {"name": name, "sig": "keyword", "doc": ""}
    for name in dir(builtins):
        if name.startswith("_") or name in out or name in ("copyright", "credits", "license", "help", "exit", "quit"):
            continue
        obj = getattr(builtins, name)
        out[name] = {"name": name, "sig": _sig(obj), "doc": _first_doc(obj)}
    return [out[k] for k in sorted(out)]


def cuda_entries() -> list[dict]:
    out: dict[str, dict] = {}
    docs = {
        "auto": "Deduce the type from the initializer.",
        "const": "The value cannot be changed after initialization.",
        "static": "Storage shared by every call in this translation unit.",
        "float": "32-bit IEEE floating point.",
        "double": "64-bit IEEE floating point.",
        "int": "Signed 32-bit integer.",
        "unsigned": "Unsigned integer.",
        "bool": "true or false.",
        "void": "No value / untyped pointer.",
        "size_t": "Unsigned type for sizes and offsets.",
    }
    for name in CPP:
        out[name] = {"name": name, "sig": "", "doc": docs.get(name, "")}
    for name, sig, doc in CUDA_EXTRA:
        out[name] = {"name": name, "sig": sig, "doc": doc}
    return [out[k] for k in sorted(out)]


def puzzle_context() -> dict:
    """Upper-case constants the harness defines for a puzzle/lesson."""
    out = {"cuda": {}, "triton": {}}
    cuda_dir = ROOT / "puzzles"
    if cuda_dir.is_dir():
        for d in sorted(cuda_dir.iterdir()):
            test = d / "test.cu"
            if not (d / "meta.json").is_file() or not test.is_file():
                continue
            entries = []
            for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+([^\n/]*)", test.read_text(errors="ignore"), re.M):
                name, value = m.group(1), m.group(2).strip()
                entries.append({"name": name, "sig": ("#define %s %s" % (name, value))[:90], "doc": "defined by the puzzle harness"})
            if entries:
                out["cuda"][d.name] = entries
    tri_dir = ROOT / "puzzles_triton"
    if tri_dir.is_dir():
        for d in sorted(tri_dir.iterdir()):
            test = d / "test.py"
            if not (d / "meta.json").is_file() or not test.is_file():
                continue
            try:
                tree = ast.parse(test.read_text())
            except SyntaxError:
                continue
            entries = []
            for st in tree.body:
                if isinstance(st, ast.Assign):
                    targets = [t.id for t in st.targets if isinstance(t, ast.Name)]
                    for name in targets:
                        if name.isupper() and len(name) > 1:
                            src = ast.get_source_segment(test.read_text(), st.value) or ""
                            entries.append({"name": name, "sig": (name + " = " + src)[:90], "doc": "defined in the puzzle tests"})
            if entries:
                out["triton"][d.name] = entries
    return out


def main() -> int:
    data = {"triton": triton_entries(), "cuda": cuda_entries(), "context": puzzle_context()}
    text = ("// Generated by checker/gen_hints.py -- do not edit by hand.\n"
            "// Triton entries come from the installed triton 3.9.0; CUDA entries are curated.\n"
            "window.EDITOR_HINTS = " + json.dumps(data, indent=1, ensure_ascii=False) + ";\n")
    tmp = OUT.with_suffix(".js.tmp")
    tmp.write_text(text)
    tmp.replace(OUT)
    print("wrote", OUT, "triton", len(data["triton"]), "cuda", len(data["cuda"]),
          "context cuda", sum(len(v) for v in data["context"]["cuda"].values()),
          "context triton", sum(len(v) for v in data["context"]["triton"].values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
