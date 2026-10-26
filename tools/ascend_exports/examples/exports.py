import triton
import triton.language as tl

from triton_dist.tools.ascend_exports import ExportSpec

# TA infers each op's core type during export and records it in index.json.

@triton.jit
def vector_add(X, Y, Z, N, tile_id, BLOCK: tl.constexpr):
    offsets = tile_id * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X.to(tl.pointer_type(tl.float32)) + offsets, offsets < N, 0)
    y = tl.load(Y.to(tl.pointer_type(tl.float32)) + offsets, offsets < N, 0)
    tl.store(Z.to(tl.pointer_type(tl.float32)) + offsets, x + y, offsets < N)


@triton.jit
def mixed_exp(A, B, C, tile_id, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    a = A.to(tl.pointer_type(tl.float16)) + tile_id * BLOCK * BLOCK
    b = B.to(tl.pointer_type(tl.float16)) + tile_id * BLOCK * BLOCK
    c = C.to(tl.pointer_type(tl.float32)) + tile_id * BLOCK * BLOCK
    left = tl.load(a + offsets[:, None] * BLOCK + offsets[None, :])
    right = tl.load(b + offsets[:, None] * BLOCK + offsets[None, :])
    value = tl.exp(tl.dot(left, right))
    tl.store(c + offsets[:, None] * BLOCK + offsets[None, :], value)


EXPORTS = {
    "vector_add": ExportSpec(
        vector_add, {"X": "u64", "Y": "u64", "Z": "u64", "N": "i32", "tile_id": "i32"},
        {"BLOCK": 256}, options={"num_stages": 1}),
    "mixed_exp": ExportSpec(
        mixed_exp, {"A": "u64", "B": "u64", "C": "u64", "tile_id": "i32"}, {"BLOCK": 16}),
}
