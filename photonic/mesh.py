"""Real beam-splitter meshes (Clements / Givens) and the faults that act on them.

A weight matrix W (m_out x n_in) is programmed on chip as

    W = U(theta_U)[:, :k] . diag(s) . V(theta_V)[:, :k]^T,      k = min(m_out, n_in)

U and V are real orthogonal matrices, each built by a rectangular Clements mesh of n
columns ("layers") of parallel 2x2 beam splitters. A beam splitter with phase theta on
rails (a, b) is the Givens rotation

    [a']   [cos theta  -sin theta] [a]
    [b'] = [sin theta   cos theta] [b]

Even layers couple rails (0,1), (2,3), ...; odd layers couple (1,2), (3,4), ... . An n-rail
mesh has n layers and n(n-1)/2 beam splitters, enough to reach any rotation; the signed
diagonal s (the amplitude modulators) supplies the singular values and any reflection.
Rectangular W keeps the first k columns of U and V (truncation).

Storage: theta of an n-rail mesh is an (L, n_pad // 2) array (n_pad = n rounded up to
even, L = n rounded up to even). Slot (l, j) of an even layer couples rails (2j, 2j+1);
of an odd layer (2j+1, 2j+2). Slots that would touch the padding rail or wrap around are
inactive (`layout`'s mask), so their value never matters.

Faults never touch the commanded parameters. `effective(params, fault)` maps commanded
phases and modulator settings to the ones the hardware realises, and `build` turns
those into W. Faults (all optional, see `make_fault`):

    fab        hidden fabrication error: a fixed phase offset N(0, sigma^2) on every beam
               splitter and a relative gain error N(0, sigma^2) on every modulator
    drift      a phase offset that grows as a random walk during the recovery window
               (`drift_step`)
    xtalk      thermal crosstalk: each heater adds kappa times the commanded phase of its
               two neighbours in the same layer
    dead       dead heaters: the commanded phase is ignored (the realised phase is only
               the fabrication / drift offset); `focal_dead_mask` picks a contiguous region

Detection noise acts on mesh outputs, not on phases: `detect` applies the compressed
tanh of a saturating detector and optical shot noise to y = W x.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np


# ------------------------------- layout -------------------------------
def layout(n):
    """(n_pad, L, mask) for an n-rail mesh: n_pad = n rounded up to even, L = n rounded up
    to even, mask (L, n_pad // 2) float32 numpy, 1 on the n(n-1)/2 active beam splitters."""
    n_pad = n + (n % 2)
    L = n + (n % 2)
    h = n_pad // 2
    mask = np.zeros((L, h), np.float32)
    for l in range(n):                       # a padding layer (l = n) stays inactive
        for j in range(h):
            b = 2 * j + (l % 2) + 1
            mask[l, j] = 1.0 if b < n else 0.0
    return n_pad, L, mask


def n_phases(n):
    """Number of active beam splitters of an n-rail mesh: n(n-1)/2."""
    return n * (n - 1) // 2


def _layer(X, c, s, odd):
    """Apply one layer of rotations to the rows of X (R, n_pad). c, s: (n_pad // 2,)."""
    if odd:
        X = jnp.roll(X, -1, axis=-1)
    R, n_pad = X.shape
    P = X.reshape(R, n_pad // 2, 2)
    a, b = P[..., 0], P[..., 1]
    X = jnp.stack([c * a - s * b, s * a + c * b], axis=-1).reshape(R, n_pad)
    if odd:
        X = jnp.roll(X, 1, axis=-1)
    return X


def orthogonal(theta, n):
    """The n x n orthogonal matrix of a mesh with phases theta (L, n_pad // 2): layer 0
    acts first, U = M_{L-1} ... M_1 M_0. Inactive slots are the identity."""
    n_pad, L, mask = layout(n)
    m = jnp.asarray(mask)
    th = theta * m
    c = jnp.where(m > 0, jnp.cos(th), 1.0)
    s = jnp.sin(th) * m
    X0 = jnp.eye(n_pad, dtype=theta.dtype)       # row i = e_i; the rows end up as U^T

    def body(X, cs):
        ce, se, co, so = cs
        X = _layer(X, ce, se, False)
        return _layer(X, co, so, True), None

    X, _ = jax.lax.scan(body, X0, (c[0::2], s[0::2], c[1::2], s[1::2]))
    return X[:n, :n].T


# ------------------------------- params -------------------------------
def init_mesh(key, m_out, n_in, gain=1.0):
    """Commanded parameters of an (m_out x n_in) mesh: theta_U, theta_V uniform in
    [-pi, pi) on the active slots and the signed modulator diagonal s set to the singular
    values of a dense N(0, gain^2 / m_out) matrix, with random signs. Returns
    {"tu": (Lu, hu), "tv": (Lv, hv), "s": (k,)}."""
    ku, kv, kw, ks = jax.random.split(key, 4)
    mu, mv = layout(m_out)[2], layout(n_in)[2]
    tu = jax.random.uniform(ku, mu.shape, minval=-math.pi, maxval=math.pi) * mu
    tv = jax.random.uniform(kv, mv.shape, minval=-math.pi, maxval=math.pi) * mv
    Wd = jax.random.normal(kw, (m_out, n_in)) * (gain / math.sqrt(m_out))
    sv = jnp.linalg.svd(Wd, compute_uv=False)
    sign = jnp.where(jax.random.bernoulli(ks, 0.5, sv.shape), 1.0, -1.0)
    return {"tu": tu, "tv": tv, "s": sv * sign}


def decompose(Q):
    """Exact phases of a rotation: theta with orthogonal(theta, n) == Q, for Q (n, n)
    or a stack (B, n, n) in SO(n) (det +1; ValueError otherwise). NumPy, float64,
    vectorised over the stack (the nulling order is the same for every block).

    Real Clements: alternately null the anti-diagonals of Q from the right (mixing
    columns c, c+1) and from the left (mixing rows r-1, r), choosing each rotation so
    the element that receives the norm is positive. For det +1 this leaves exactly
    the identity, so Q = G_1^T .. G_k^T R_m^T .. R_1^T, and each rotation is placed
    in the earliest brick-layer slot its two rails allow."""
    U = np.array(Q, dtype=np.float64)
    single = U.ndim == 2
    if single:
        U = U[None]
    B, n, _ = U.shape
    if np.any(np.linalg.det(U) < 0):
        raise ValueError("decompose needs det(Q) = +1: flip one column (and the "
                         "matching modulator sign) first")
    right, left = [], []

    def colop(r, c):                 # null U[r, c] with columns c, c+1
        phi = np.arctan2(-U[:, r, c], U[:, r, c + 1])
        co, si = np.cos(phi)[:, None], np.sin(phi)[:, None]
        a, b = U[:, :, c].copy(), U[:, :, c + 1].copy()
        U[:, :, c], U[:, :, c + 1] = co * a + si * b, -si * a + co * b
        right.append((c, phi))

    def rowop(r, c):                 # null U[r, c] with rows r-1, r
        psi = np.arctan2(-U[:, r, c], U[:, r - 1, c])
        co, si = np.cos(psi)[:, None], np.sin(psi)[:, None]
        a, b = U[:, r - 1, :].copy(), U[:, r, :].copy()
        U[:, r - 1, :], U[:, r, :] = co * a - si * b, si * a + co * b
        left.append((r - 1, psi))

    for i in range(1, n):
        if i % 2 == 1:
            for j in range(i):
                colop(n - 1 - j, i - 1 - j)
        else:
            for j in range(1, i + 1):
                rowop(n + j - 1 - i, j - 1)
    assert np.allclose(np.einsum("bii->bi", U), 1.0, atol=1e-6), "residual is not I"

    # circuit order, first-acting first: R_1^T .. R_m^T, then G_k^T .. G_1^T
    circuit = [(c, -phi) for c, phi in right] + [(a, -psi) for a, psi in reversed(left)]
    n_pad, L, mask = layout(n)
    theta = np.zeros((B, L, n_pad // 2))
    nxt = np.zeros(n + 1, int)
    for a, ang in circuit:
        l = max(nxt[a], nxt[a + 1])
        l += (l % 2) != (a % 2)
        j = (a - l % 2) // 2
        assert l < L and mask[l, j] and not np.any(theta[:, l, j]), (n, a, l)
        theta[:, l, j] = ang
        nxt[a] = nxt[a + 1] = l + 1
    return theta[0] if single else theta


def from_dense(W):
    """Commanded mesh parameters that realise the dense matrix W (m_out, n_in) exactly:
    SVD W = U diag(s) V^T, then a column of U (and of V) is flipped if its determinant
    is -1 (a column beyond k when there is one, else column 0 with s[0] negated), and
    decompose() gives the phases."""
    W = np.asarray(W, np.float64)
    m, n = W.shape
    k = min(m, n)
    U, s, Vt = np.linalg.svd(W)
    V = Vt.T
    s = s.copy()
    for Q, size in ((U, m), (V, n)):
        if np.linalg.det(Q) < 0:
            if size > k:
                Q[:, -1] *= -1
            else:
                Q[:, 0] *= -1
                s[0] *= -1
    return {"tu": jnp.asarray(decompose(U), jnp.float32),
            "tv": jnp.asarray(decompose(V), jnp.float32),
            "s": jnp.asarray(s, jnp.float32)}


def build(params, shape):
    """W (m_out, n_in) from (realised) mesh parameters: U[:, :k] diag(s) V[:, :k]^T."""
    m, n = shape
    k = min(m, n)
    U = orthogonal(params["tu"], m)[:, :k]
    V = orthogonal(params["tv"], n)[:, :k]
    return (U * params["s"][None, :]) @ V.T


def count_params(shape):
    """Active scalars of an (m_out x n_in) mesh: m(m-1)/2 + n(n-1)/2 + min(m, n)."""
    m, n = shape
    return n_phases(m) + n_phases(n) + min(m, n)


def spectral_clip(params, cap):
    """Clip the modulators to |s| <= cap: the spectral norm of a mesh is max |s|."""
    return {**params, "s": jnp.clip(params["s"], -cap, cap)}


# ------------------------------- faults -------------------------------
def make_fault(key, params, shape, *, fab=0.0, xtalk=0.0, dead_frac=0.0):
    """Fixed fault state of one (m_out x n_in) = `shape` mesh with commanded `params`
    (only their shapes are read).
    fab: std of the hidden fabrication error (phase offset in rad; relative modulator
    gain). xtalk: crosstalk kappa. dead_frac > 0: a focal region of that fraction of the
    active heaters of U and of V is dead (`focal_dead_mask`). Drift offsets start at
    zero (`drift_step` moves them)."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    tu, tv, s = params["tu"], params["tv"], params["s"]
    f = {
        "fab_u": fab * jax.random.normal(k1, tu.shape),
        "fab_v": fab * jax.random.normal(k2, tv.shape),
        "fab_s": fab * jax.random.normal(k3, s.shape),
        "drift_u": jnp.zeros(tu.shape), "drift_v": jnp.zeros(tv.shape),
        "xtalk": jnp.asarray(float(xtalk)),
        "dead_u": jnp.zeros(tu.shape), "dead_v": jnp.zeros(tv.shape),
    }
    if dead_frac > 0:
        f["dead_u"] = focal_dead_mask(k4, shape[0], dead_frac)
        f["dead_v"] = focal_dead_mask(k5, shape[1], dead_frac)
    return f


def no_fault(params, shape):
    """The fault state of a healthy mesh (every offset zero)."""
    return make_fault(jax.random.PRNGKey(0), params, shape)


def focal_dead_mask(key, n, frac):
    """(L, n_pad // 2) mask of an n-rail mesh, 1 on a focal region of round(frac *
    active) active heaters: the active slots nearest (Euclidean in (layer, slot) grid
    units, layer distance halved because consecutive layers interleave) to a random
    active centre; 0 elsewhere."""
    mask = layout(n)[2]
    act = np.argwhere(mask > 0)
    n_dead = int(round(frac * len(act)))
    c = act[int(jax.random.randint(key, (), 0, len(act)))]
    d = ((act[:, 0] - c[0]) * 0.5) ** 2 + (act[:, 1] - c[1]) ** 2
    order = np.argsort(d, kind="stable")[:n_dead]
    out = np.zeros(mask.shape, np.float32)
    out[act[order, 0], act[order, 1]] = 1.0
    return jnp.asarray(out)


def _xtalk(theta, kappa):
    """theta + kappa * (left + right neighbour in the same layer)."""
    left = jnp.pad(theta[:, :-1], ((0, 0), (1, 0)))
    right = jnp.pad(theta[:, 1:], ((0, 0), (0, 1)))
    return theta + kappa * (left + right)


def effective(params, fault):
    """Realised parameters: crosstalk mixes the commanded heater phases, dead heaters
    contribute nothing, then the fabrication and drift offsets are added; the modulators
    get the relative gain error."""
    def phase(th, fab, drift, dead):
        heat = jnp.where(dead > 0, 0.0, _xtalk(th, fault["xtalk"]))
        return heat + fab + drift
    return {"tu": phase(params["tu"], fault["fab_u"], fault["drift_u"], fault["dead_u"]),
            "tv": phase(params["tv"], fault["fab_v"], fault["drift_v"], fault["dead_v"]),
            "s": params["s"] * (1.0 + fault["fab_s"])}


def build_faulty(params, fault, shape):
    """W realised by the hardware: build(effective(params, fault), shape)."""
    return build(effective(params, fault), shape)


def drift_step(key, fault, rate):
    """One step of phase drift: every phase offset takes an N(0, rate^2) random-walk
    step (rate in rad per step)."""
    ku, kv = jax.random.split(key)
    return {**fault,
            "drift_u": fault["drift_u"] + rate * jax.random.normal(ku, fault["drift_u"].shape),
            "drift_v": fault["drift_v"] + rate * jax.random.normal(kv, fault["drift_v"].shape)}


# ------------------------------- detection -------------------------------
def detect(key, y, photons=None, sat=None):
    """Detected mesh output. sat: compressed tanh of a saturating detector,
    y -> sat * tanh(y / sat). photons: mean photons per rail per tick at unit amplitude;
    shot noise is Poisson, approximated as Gaussian with variance |y| / photons in
    amplitude units, so the relative noise falls as 1 / sqrt(photons * |y|). None
    disables either effect."""
    if sat is not None:
        y = sat * jnp.tanh(y / sat)
    if photons is not None:
        y = y + jnp.sqrt(jnp.abs(y) / photons + 1e-12) * jax.random.normal(key, y.shape, y.dtype)
    return y


def photons_per_sweep(photons, rails, batch):
    """Photons one settling sweep spends: photons per rail per tick x rails x batch."""
    return float(photons) * rails * batch
