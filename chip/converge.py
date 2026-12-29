"""Free-phase convergence of a trained model on the chip (runbook step 3).

For every test sample, settle the free phase on the evaluation chip draw with a given
solver setting, then apply the per-sample gate of core.ep.free_phase_mask: one more
block sweep on the same draw, relative residual r = ||sweep(z) - z|| / ||z||, pass when
r < tol. The gate's tol 1e-3 is the conv_tol of the Sudoku recipe (sudoku/train.py);
the CIFAR recipe trains without a gate (conv_tol 0).

    measure(params, cc, X, Y, settings) -> {setting name: stats}

stats: accuracy, pass fraction at each tol in TOLS, and residual quantiles. SETTINGS
holds the CIFAR defaults (the Anderson free phase of training and selection, and the
40-sweep plain evaluation) and 300 plain sweeps.
"""
import jax
import jax.numpy as jnp
import numpy as np

from core import ep as E
from vision import model as M
from chip.sim import init_mask, phys_map, dyn

SETTINGS = {
    "anderson40_default": dict(solver="anderson", reduced=True, m=9, T=40),
    "sweep40_default": dict(solver="sweep", T=40),
    "sweep300": dict(solver="sweep", T=300),
}
TOLS = (1e-2, 1e-3, 1e-4)


def measure(params, cc, X, Y, settings=SETTINGS, chunk=500, seed=0):
    """Per-setting convergence stats over (X, Y); every chunk reads its own eval
    draw, the same draws for every setting."""
    mask = init_mask(params["theta"], cc)
    base = jax.random.fold_in(jax.random.PRNGKey(cc.seed), 104729 + seed)
    out = {}
    for name, fcfg in settings.items():
        @jax.jit
        def one(theta, psi, x, y, k):
            th = dyn(phys_map(theta, mask, cc), k, cc, "eval")
            x_inj = M.embed(th, x)
            z = E.free_phase(M, th, x_inj, fcfg)
            _, r = E.free_phase_mask(M, th, z, x_inj, 1.0)
            ok = jnp.argmax(M.readout_z(psi, z), axis=-1) == y
            return r, ok

        rs, oks = [], []
        for i, j in enumerate(range(0, X.shape[0], chunk)):
            r, ok = one(params["theta"], params["psi"], X[j:j + chunk], Y[j:j + chunk],
                        jax.random.fold_in(base, i))
            rs.append(np.asarray(r))
            oks.append(np.asarray(ok))
        r, ok = np.concatenate(rs), np.concatenate(oks)
        out[name] = dict(
            cfg=fcfg, n=int(r.size), acc=float(ok.mean()),
            **{f"pass_{t:g}": float((r < t).mean()) for t in TOLS},
            **{f"r_p{q}": float(np.percentile(r, q)) for q in (10, 50, 90, 99)},
            r_max=float(r.max()), n_nonfinite=int((~np.isfinite(r)).sum()),
            acc_pass_gate=float(ok[r < 1e-3].mean()) if (r < 1e-3).any() else None,
            acc_fail_gate=float(ok[r >= 1e-3].mean()) if (r >= 1e-3).any() else None)
    return out
