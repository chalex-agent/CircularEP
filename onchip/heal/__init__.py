"""
Self-healing experiments on Giovanni's photonic EP chips (Track 1).

- `sim`: a vectorised simulator of the chips in their electronic loop, with
  sampled light (photon counting of LED-like light, or homodyne detection of
  a laser), built on the mesh and gradient code of `onchip_ep`.
- `faults`: transforms of the commanded phases into the effective ones:
  fabrication errors, live thermal drift, thermal crosstalk, dead heaters;
  and modulator saturation with limited extinction.
- `tasks`: the four tasks with train / validation / test splits.
- `methods`: training, healing methods and their SRAM accounting.
- `exp`: Exp 1A (shot-noise rescue) and Exp 1B (live faults).
"""
