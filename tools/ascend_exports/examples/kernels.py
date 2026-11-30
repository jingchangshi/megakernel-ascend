import triton
import triton.language as tl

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
