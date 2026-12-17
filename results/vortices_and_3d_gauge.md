# The vortex rules and a 3+1D gauge-theory experiment

Paper: U. Borla et al., "Observing many-body dynamics of a 3+1D lattice gauge theory on a quantum
computer", arXiv:2612.25299 (Dec 2026). A Z2 lattice gauge theory with dynamical matter on the
Quantinuum Helios trapped-ion processor (137Ba+ qubits, up to 96 link qubits). Quotes below are
from the paper; the readings in the owner's terms are marked.

## Two paths to the same structure

The paper starts from an established model and examines what happens on hardware. The owner
started from intuition and phase-relational geometry (tori, windings, holes, seams, closure) in
the first session and reached the same shapes by a different route. The overlap is in shapes and
relations, not in numbers: the paper does not test the owner's tori, and the owner's rules did not
compute the paper's results. Arriving at the same structure from both sides suggests the structure
is real.

## Correspondence

| owner's rules (`docs/lineage_rules.md`, `docs/journey.md`) | the paper |
|---|---|
| Seams are open lines ending in vortex pairs | Electric strings end on pairs of point charges |
| Overlapping seams make new seams and vortices | String breaking by creating a charge pair at the new ends |
| Vortex charges on a torus sum to zero; closed loops net to zero | Magnetic flux forms closed loops |
| A vortex on a surface spawns its child along the surface normal | "the extra dimension opens a new decay channel. A membrane can lose area by nucleating a flux loop in its interior" |
| Each climb is "one more hole"; a hole opens a new level | Puncturing, "a decay channel absent in 2+1D"; the hole is bounded by a loop |
| Eversion swaps toroidal and poloidal windings | Electric-magnetic duality: exact in 2+1D, absent in 3+1D |
| Draft 9: every elementary loop encloses a theta-turn vortex, ZX = e^{2 pi i theta} XZ | At theta = 1/2, ZX = -XZ is the qubits' algebra; a magnetic flux is a plaquette whose loop gives -1 (exact match) |

## Puncturing is a phase relation (the owner's claim)

The owner: the puncturing is caused by phase relations. What the paper shows fits this. Removing
one membrane link costs Delta E = 2 (n_p J_p - h_M), and puncturing is strongest at the resonance
h_M = n_p J_p, where "the initial state resonates with the punctured configuration". Equal energy
means equal phase rates: the membrane and the punctured membrane turn in step and can convert into
each other. Away from resonance the membrane is frozen (large h_M) or melts (h_M = 1.5); in
melting "memory of the initial membrane is partly lost".

## The asymmetry, in the owner's terms (speculative reading)

Electric strings "regain nearly half the length they lost while the membranes do not recover".
Seams between point ends can reform; a punctured surface keeps its hole. Possible reading:
"memory is the inherited geometry of possibility": once a hole opens a new level, the system keeps
the changed geometry.

## Open questions the owner's view suggests

- Does a punctured membrane keep a record of its holes (phase around the bounding loop)?
- Does puncturing depend on phase relations around the loop beyond the energy resonance?
- Would the emitted light's handedness (fixed by the field axis) carry any of this, if read with
  polarization-resolved detection along the field? (Standard readout counts photons only.)
