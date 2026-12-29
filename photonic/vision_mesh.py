"""Tiling of the circular vision model's weights into square beam-splitter-mesh blocks.

Meshed tensors (MESHED): the convolution kernels (HWIO: stem[i]["w"], conv1, conv2) and
the dense readout matrix psi["V"] (C x n_classes). Biases and GroupNorm parameters stay
digital. A kernel w (kh, kw, I, O) is kh*kw matrices of shape O x I, one per tap (y = W
x for an input pixel); each is zero padded to multiples of N and cut into N x N blocks.
psi["V"] (I x O) is one tap. Block layout: (taps, nO, nI, N, N), block [t, a, b] maps
input channels b*N..(b+1)*N-1 to output channels a*N..(a+1)*N-1 of tap t.

Each block is programmed as W = g * U diag(sigma) V^T with U, V orthogonal (two meshes)
and sigma in [0, 1] on the modulators; g is one digital gain per tensor, the largest
singular value of its blocks (passive modulators cannot amplify).
"""
import jax.numpy as jnp
import numpy as np


def _ceil(n, N):
    return -(-n // N) * N


def to_blocks(w, N):
    """(kh, kw, I, O) kernel or (I, O) matrix -> (taps, nO, nI, N, N) output x input
    blocks, zero padded."""
    if w.ndim == 2:
        w = w[None, None]
    kh, kw, I, O = w.shape
    Ip, Op = _ceil(I, N), _ceil(O, N)
    m = jnp.swapaxes(w.reshape(kh * kw, I, O), 1, 2)          # (taps, O, I)
    m = jnp.pad(m, ((0, 0), (0, Op - O), (0, Ip - I)))
    m = m.reshape(kh * kw, Op // N, N, Ip // N, N)
    return jnp.transpose(m, (0, 1, 3, 2, 4))


def from_blocks(B, shape):
    """Inverse of to_blocks: blocks -> tensor of `shape` (padding cropped)."""
    T, nO, nI, N, _ = B.shape
    m = jnp.transpose(B, (0, 1, 3, 2, 4)).reshape(T, nO * N, nI * N)
    if len(shape) == 2:
        I, O = shape
        return jnp.swapaxes(m[0, :O, :I], 0, 1)
    kh, kw, I, O = shape
    return jnp.swapaxes(m[:, :O, :I], 1, 2).reshape(kh, kw, I, O)


def svd_blocks(B):
    """B = g U diag(sig) V^T per block: (U, sig, V, g) with sig in [0, 1], g the
    largest singular value over all blocks (a scalar)."""
    U, s, Vt = jnp.linalg.svd(B)
    g = jnp.max(s) + 1e-30
    return U, s / g, jnp.swapaxes(Vt, -1, -2), g


def compose(U, sig, V, g):
    """g U diag(sig) V^T per block."""
    return g * jnp.einsum("...ik,...k,...jk->...ij", U, sig, V)


def mesh_cost(shape, N):
    """Hardware count of one tensor tiled at block size N: blocks, MZIs (2 meshes of
    N(N-1)/2 each per block), modulators, optical depth (N columns per mesh, so 2N + 1
    per block) and the fraction of MZIs spent on zero padding."""
    if len(shape) == 2:
        shape = (1, 1) + tuple(shape)
    kh, kw, I, O = shape
    nb = kh * kw * (_ceil(I, N) // N) * (_ceil(O, N) // N)
    return dict(blocks=nb, mzis=nb * N * (N - 1), modulators=nb * N, depth=2 * N + 1,
                pad_frac=float(1 - I * O / (_ceil(I, N) * _ceil(O, N))))


def tensors(params):
    """name -> array of the meshed tensors of params (MESHED order)."""
    th, ps = params["theta"], params["psi"]
    out = {f"stem{i}": l["w"] for i, l in enumerate(th["stem"])}
    out.update(conv1=th["conv1"], conv2=th["conv2"], V=ps["V"])
    return out


def with_tensors(params, W):
    """params with the meshed tensors replaced by W (name -> array, any subset)."""
    th, ps = dict(params["theta"]), dict(params["psi"])
    th["stem"] = [{**l, "w": W.get(f"stem{i}", l["w"])} for i, l in enumerate(th["stem"])]
    for k in ("conv1", "conv2"):
        th[k] = W.get(k, th[k])
    ps["V"] = W.get("V", ps["V"])
    return {**params, "theta": th, "psi": ps}


def max_abs_err(params, N):
    """Round-trip check of the tiling: max |tensor - compose(svd(to_blocks))| per
    tensor."""
    out = {}
    for k, w in tensors(params).items():
        B = to_blocks(w, N)
        back = from_blocks(compose(*svd_blocks(B)), w.shape)
        out[k] = float(np.max(np.abs(np.asarray(back - w))))
    return out
