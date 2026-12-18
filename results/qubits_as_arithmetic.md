# Qubits as arithmetic objects (second session, later days)

Written in the owner's framing; computations in `experiments/closure/`. Choices that were Claude's,
not the owner's, are marked. Single runs are illustrations.

## 1. The dweller in arithmetic

- A dweller is a lead z(t) and a lagging reflection z(t - tau); its extent is ln(lead / lag),
  about tau x (rate of change / itself). (Definition: Claude's.)
- Multiplying keeps the extent, the reciprocal reverses it, turning rotates it, adding bends it
  (scaled by z/(z+a)); only addition makes holes.
- Summed along a closed path, the extent / (2 pi i) counts turns about the hole (2.0 for two loops,
  0.0 for a loop not enclosing it). Near a hole it swells like lag / distance and recovers after.
- Ran aground (Claude's claim, corrected by the owner): "the phase gathered is always pi and the
  count does not depend on the lag". A wobbling pass gathers pi + 2 pi k, and a lag longer than the
  path's turning misses or miscounts turns.
- The owner's correction: the lag itself rings as it crosses the edge, like a chime. Modelled as a
  struck oscillator (Claude's model): ring strength = (pi / W) e^{-W d}, matched to 4 digits; the
  side of the hole shows as a ring phase pi apart. The chime keeps what the count forgets: how close
  the pass was. A ladder of pitches gives each passage a signature.

## 2. Nested division as a chord of clocks

- A chain of divisions is a product of bases with exponents (-1)^depth (1/(2/(3/5)) = 2^-1 3 5^-1).
- Letting each exponent turn on its own clock: ln(value) = sum of ln b e^{i theta_b(t)}, a chord.
  The written nested division is one instant of it. Whole-number clock ratios return exactly;
  irrational ones only approach.
- A lagged observer sees each base weighted by clock speed x ln b.
- Nested exponents: addition one level up is multiplication here; a reciprocal here is a sign flip
  one level up; self (1) at one level is the hole (0) of the next.

## 3. Ions, flips and lag (the owner's protocol)

- Ent(A,B) then G(F(A), P(B), tau): F flips A, P turns B about its basis, done in parallel with a
  lead or lag tau. For tau to matter each ion needs its own clock (field-set detuning; Claude's
  addition). Readout = cos^2((wA tau - wB T - phi)/2), checked at five lags.
- Before the flip the pair reads the sum of the clocks (the common field); after it, the difference
  (relative precession, field gradient). The lag sets the balance.
- Reading 0/1 directly hides the lag, P and the clocks (all are turns about z); a quarter-turn
  before reading turns phase into population, and the parity swings with tau.
- Entanglement is not synchronisation: each ion alone has no phase; only the relation does. It is
  made by a momentary shared loop of the ions' motion.
- The flip as eversion: crossing a pole over the outside makes the phase jump by pi; passing
  through to the inner shell keeps phase continuous and flips a sign instead. Eversion preserves
  handedness relative to self. Handedness of precession belongs to the energy structure in its
  static field; only a driven transition (e.g. across the hyperfine gap) changes it.
- Emitted light keeps the handedness: circular along the field, linear side-on. Collected fractions
  for an NA 0.6 lens versus field-to-lens angle are in `emission_geometry.py`; standard readout
  counts photons and discards this.

## 4. Coupled phases inside the closure

- 1/(1/(1+i) + 1/(1-i)) = 1, and 1/(1/(1+e^{iD}) + 1/(1+e^{-iD})) = 1 for every D until the hole.
- Three-way: 1/(1/(1+1+1) x 3) is the alpha = 0 member of an exact family; at a quarter turn one
  branch is 1 + i - i; at a third of a turn the tips spread evenly and the branch is a hole.
- General (exact): give every branch the tip phases A and rotate branch k back by A_k; the root is
  exactly 1 for any angle set A unless sum e^{iA} = 0. Each branch is the world seen from one
  object: the tree is a table of relative measures A_j - A_k, with self (0) on the diagonal.
- To first order the root reads only the common phase (sum of tip phases / N); differentials hide.
- A loop mismatch among the relative measures (not derivable from one set of phases) pulls the root
  off 1: 0.008 at 0.3, 0.20 at pi/2, 0.55 at pi (one choice of phases).
- Branching as an entangling step: a joint ties inner phases to outer ones.

## 5. The qubit as a signed 1

- The owner: the qubit is the arithmetic object; |0> and |1> are 1^(+1) and 1^(-1); the flip can
  wrap two ways; the equator is the stable object; degeneracy at the poles, which are contrast
  maxima in the measurement basis (and minima in an equatorial one).
- Z expectation cos(theta) is the projected exponent.
- 1 as 1*1*1: 39 objects, 2^39 sign patterns, all reading 1 at base 1. Treated as identical, a
  triple's net exponent is 3, 1, -1, -3 in 1, 3, 3, 1 ways, never 0; at base 2 about 0.18% of
  patterns still read 1, at base 3 none. The owner: that count treats them as identical; qubits
  are traceable objects with history, so the 8 patterns are distinct states.
- Base: one qubit is base 2, an entangled pair base 4, n qubits base 2^n, with phase resolution set
  by trials (about 1/sqrt(T)) or entangled qubits (towards 1/N).
- Shor's algorithm starts and ends in basis states and works in phase between; it resolves s/r to
  about 1/2^{2n} with qubits, then recovers r with continued fractions (the first session's climb).
  Fractions with denominators up to R lie about 1/R^2 apart, so resolution delta recovers periods up
  to about 1/sqrt(2 delta).
- The owner: arithmetic restated in interacting objects; entanglement raises the base (coupled
  phase gathers N times as fast) while the partner makes it readable as a differential; n objects
  need n - 1 differentials rather than n^2 relative entries. Cost: fast phase wraps fast and needs a
  ladder of coarser readings to unwrap.

## Page

`viewer/branching_closure.html` (Branching closure): set branches and depth, open tips, turn
phases, twist closures, and show each node as value, unreduced pair, rotor or spin.
