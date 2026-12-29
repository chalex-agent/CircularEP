"""
The four chips: one reciprocal mesh on the two rails of three units, its two
extra modes either open (Microsoft's chip) or fed back (a photonic loop), lit
by classical light or by single photons, and read by counting photons.

`diagram(loop)` is each chip as an optyx diagram, to draw it and to check
`unitary`, the same mode matrix built in numpy, which the benchmarks use since
it costs microseconds rather than a second a parameter.
"""
from functools import reduce

import numpy as np
from optyx.channel import Diagram, qmode
from optyx.hopfield import Hopfield
from optyx.photonic import BS, Create, Discard, Gate, PhotonLoss
from optyx.sampling import Coherent, Fock, Interferometer

UNITS, LOOP, PARAMETERS = 3, .8, 10
RAILS = 2 * UNITS
ORDER = list(range(0, RAILS, 2)) + [RAILS] + list(range(1, RAILS, 2)) \
    + [RAILS + 1]
LIGHTS = {"classical": Coherent((1., ) * RAILS),
          "quantum": Fock((1, ) * RAILS)}
CHIPS = [(loop, light) for loop in (False, True) for light in LIGHTS]


def name(loop, light):
    return f"{'looped' if loop else 'open'}, {light}"


def real(t):
    """A beam splitter with a real, symmetric mode matrix."""
    s, c = np.sin(np.pi * t), np.cos(np.pi * t)
    return Gate(np.array([[s, c], [c, -s]]), 2, 2, f"R({t:.2f})")


def pairs(modes, depth):
    """The first mode of each beam splitter of `depth` alternating layers."""
    return [list(range(row % 2, modes - 1, 2)) for row in range(depth)]


def mesh(theta, modes=UNITS + 1, depth=3):
    """`depth` layers of real beam splitters on alternate pairs of modes."""
    params, layers = iter(theta), []
    for row in pairs(modes, depth):
        start = row[0] if row else 0
        layer = Diagram.id(qmode ** start)
        for _ in row:
            layer = layer @ real(next(params))
        layers.append(layer @ Diagram.id(qmode ** (modes - start - 2 * len(row))))
    return layers


def diagram(loop):
    """
    The family of chips as optyx diagrams: the rails of each unit split into
    their sum and difference, a palindrome on the sums and one extra mode,
    another on the differences and the other extra mode, the rails
    recombined; the extra modes fed back through a loss, or open.
    """
    def family(theta):
        order = Diagram.permutation(ORDER, qmode ** (RAILS + 2))
        half = PARAMETERS // 2
        layers = [s @ d for s, d in zip(mesh(theta[:half]), mesh(theta[half:]))]
        split = (BS @ BS @ BS) @ qmode ** 2
        step = Diagram.then(split, order, *layers, *layers[-2::-1],
                            order.dagger(), split)
        if loop:
            lossy = qmode ** RAILS @ PhotonLoss(LOOP) @ PhotonLoss(LOOP)
            return (lossy >> step).feedback(mem=qmode ** 2, state=Create(0, 0))
        return qmode ** RAILS @ Create(0, 0) >> step \
            >> qmode ** RAILS @ Discard(2)
    return family


def palindrome(theta, modes=UNITS + 1, depth=3):
    """The mode matrix of the palindrome of `mesh`, in numpy."""
    params, layers = iter(theta), []
    for row in pairs(modes, depth):
        layer = np.eye(modes)
        for first in row:
            t = next(params)
            s, c = np.sin(np.pi * t), np.cos(np.pi * t)
            layer[first:first + 2, first:first + 2] = [[s, c], [c, -s]]
        layers.append(layer)
    return reduce(np.matmul, layers + layers[-2::-1])


def unitary(theta):
    """
    The mode matrix of one tick of the chip on the rails then the extra
    modes, rows the outputs and columns the inputs.
    """
    splitter = np.asarray(BS.kraus.to_path().array).T
    split = np.eye(RAILS + 2, dtype=complex)
    for first in range(0, RAILS, 2):
        split[first:first + 2, first:first + 2] = splitter
    order = np.eye(RAILS + 2)[ORDER]
    half = PARAMETERS // 2
    middle = np.zeros((RAILS + 2, RAILS + 2))
    middle[:UNITS + 1, :UNITS + 1] = palindrome(theta[:half])
    middle[UNITS + 1:, UNITS + 1:] = palindrome(theta[half:])
    return split @ order.T @ middle @ order @ split


class Chip(Hopfield):
    """
    A chip of the four in its electronic loop: a :class:`optyx.hopfield.\
Hopfield` whose network is built from `unitary` rather than from its diagram.
    Fabrication `errors` offset its phases, hidden from whoever sets them:
    the chip at `theta` is the mesh at `theta + errors`.
    """
    def __init__(self, loop, light, errors=0., **options):
        super().__init__(diagram(loop), light, **options)
        self.loop, self.errors = loop, errors

    def network(self, theta, light=None):
        key = tuple(np.ravel(theta))
        if light is None and key in self.networks:
            return self.networks[key]
        light = self.light if light is None else light
        matrix = unitary(np.add(theta, self.errors))
        if self.loop:
            modes = [RAILS, RAILS + 1] + list(range(RAILS))
            network = Interferometer(
                matrix[np.ix_(modes, modes)], 2, source=light,
                transmissivity=LOOP, efficiency=self.efficiency,
                indistinguishability=self.indistinguishability)
        else:
            network = Interferometer(
                matrix, 0, source=light.pad(2), efficiency=self.efficiency,
                visible=range(RAILS),
                indistinguishability=self.indistinguishability)
        if light is self.light:
            self.networks[key] = network
        return network
