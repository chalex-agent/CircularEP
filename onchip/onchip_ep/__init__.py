"""
Equilibrium propagation on four photonic chips: the experiments of the page
`onchip_ep.md`.

- `chips`: the four chips, on two axes, an open or a looped mesh and classical
  or quantum light, read by the mean number of photons.
- `noise`: how well EP approximates the gradient under realistic noise.
- `training`: training the chips by EP on 1D tasks of increasing complexity.
- `run`: runs both benchmarks and writes the summaries in `results/`.
"""
