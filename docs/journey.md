# The journey so far (remembered shape of the first session)

What follows is what was judged worth keeping. Everything else became "not this"; the full
transcript of that session existed outside this file and is not carried forward.

## The arc

1. **ε-horn torus and counting as return.** The starting brief: windings (t, p) on a torus whose
   hole size ε runs from ring (> 0) through horn (0) to spindle (< 0); counting as an observer's
   re-entry into a δ-neighbourhood; three-gap, Kac, continued fractions as checks.
2. **Holes, eversion, lineages.** A domain of holes; eversion swaps toroidal and poloidal
   windings; horn tori whose surface vortices spawn children through spikes; two parents
   (mother +, father −); closed generational loops net to zero; a torus may be locally twisted but
   globally untwisted as it resolves through its children.
3. **Interference and pairing.** Every split at once with phases picks the divisors; opposite
   parents pairing every way at once resolve exactly when the ratio is rational, in about
   log(denominator) generations; consonance appears as speed of resolution.
4. **Seams and passage.** Seams are open lines ending in vortex pairs; overlapping seams make
   children; the angle of approach decides between jumping the gap (an instant) and climbing into
   the child (an aeon); remembered whole windings are counts, the fractional seam is the remainder.
5. **Primes as self-closing lineages.** A prime's ring of remainders has no holes and so no
   children; its nonzero remainders form one rotation around 0; primes are ends of lineages that
   return only through their own opening; square-root irrationals turn inward too; the sieve as
   stripping echoes; recognition by memory versus by self-return.
6. **Finite resolution.** Exact zero residual cannot be certified; resolution costs time;
   difference is detectable in finite time, sameness never is; "the count is the continuum seen in
   finite time"; holes as measure, each with its own time scale.
7. **AI experiments.** Rotary position echoes (the golden ratio is the worst choice; independence
   of rhythms matters); numbers as prime clocks (matched clocks are exact and extrapolate; memory
   must rotate; a hole should open a new level, not erase to 0; models learn a ring only by seeing
   it return; fuzzy locking beats hard snapping). See `results/ai_experiments.md`.
8. **Rules as boundaries (fog mode).** Rules have edges with width ε; unmet differs from rejected;
   recursive determination has several outcomes; rules learn only from grazing (tangent) cases;
   the measured shapes the measurer.
9. **Worlds without givens.** Living rules in a containing domain; a garden of rules in changing
   weather; contrast in a flowing world declares rules and persistence lets them hold; what is
   measured, and place itself, are measures too; each quality keeps its own time and place.
10. **Relations of relations.** Rings oscillating about rings, with change and change of change;
    relations that migrate; relational rhythms that can spiral into restlessness or settle
    collectively; anchors stabilise what is around them; identity is the relations around which
    others stabilise and orbit; memory as resistance to change relative to change; forgetting as
    what remembering leaves out.

## What ran aground (keep, so it is not repeated)

- "Primes are an artifact of digits": primality does not depend on the base; it needs a unit and
  grouping, not a base or a carry.
- F1·F2 − (F1 + F2) is not always prime (it is the largest total the two cannot build by adding).
- No recurrence or polynomial built from adding and multiplying yields only primes.
- Cube roots do not need a new imaginary unit (all roots live in the complex plane); but 3D phase
  needs roll, and with roll it works.
- "A prime written in its own base is 10" says nothing: every n is 10 in base n.

## Open threads

- Memory as a conserved whole: forgetting only as the other side of remembering.
- Ring qualities: do stable place counts favour or avoid primes?
- A lineage zeta from closed lineages under the owner's rules.
- Information cost of finite-resolution return; moiré (twisted lattice) physics as a test bed.
- A number module: chord of prime clocks + magnitude clock + rotating memory with levels.

## Pages (artifacts) built in the first session

Torus Observer, Four-Flag Tetrahedron, Spike and Horn, Surface Vortices, Curved Successions,
Vortex Lineage, Dual Families, Charge Compass, Twist Resolution, Split Interference, Seams and
Tones, Jump Journey, Seam Passage, Lineage Disk, Noncommutative Lineage, Living Rules, Rule Garden,
Contrast World, Own Time / Own Place, Ring Relations, Relation Field. Their sources are in
`viewer/`.

## Second session: a phase field, its voids, and the dimension that opens through them

Code and notes in `phase_field/` (README has every number); figures in `results/phase_field/`.

1. **Built the core.** A 2-D complex Ginzburg–Landau field with ETD2 integration. Voids are zeros
   of a smooth field (r → 0, no tear); windings come out as integers, total charge stays 0, and
   births and deaths pair (99.8%). Counting at coarser resolution: N(ε) is flat below the core size
   and then falls, so the strictly decreasing criterion fails while the noise-aware one passes.
2. **The lift.** Instead of letting the phase vanish at a void, a third component h grows there.
   The void becomes smooth, Stokes reads the winding as an area of the smooth 2-form, and each core
   carries a sign bit. This is clean in the calm regime; in defect turbulence it never lifts
   cleanly.
3. **"You can't remove a degeneracy, only move it."** Zeros of a k-component field in 2+1
   dimensions have dimension 3 − k: lines for k = 2, instants for k = 3. A lasting void becomes a
   momentary rewrite event.
4. **The owner's picture.** Shear opens a vortex; its axis is a new normal outside the parent's
   coordinates. Four tetrahedral normals follow, one into the opening, spinning unlocked with the
   vorticity. A base torus is linked to the vortex, with three coupled (not nested) branch tori of
   unequal flux and their own toroidal/poloidal winding. Unequal flux gives path-dependent phase.
   A vortex on a branch-torus surface punches a void inward, and a hyperbolic extension into it
   gives room so branches never collide (3ᵏ fits hyperbolic room, not flat).
5. **Each branch lives in its own 3-sphere.** Toroidal and poloidal rates are the two phases there,
   splitting into left- and right-handed parts. Subdomains join by a fixed 120° transition, which
   cycles the roles of the rates. One trip through the three branches returns with −1, and two
   trips with +1. The 120° and 109.47° are the local area-minimising junction angles (the owner:
   "the area balloons to find a local solution").
6. **Winding is a measurement.** It is limited by the aperture: one step of memory gives the
   difference, and memory of every step back to the first gives the total. Structure finer than
   the aperture shows up as interference (lowered amplitude, non-integer remainder), not as counted
   winding.
7. **Shear opens the dimension anywhere.** The growth threshold q* was confirmed exactly. A steep
   band unwinds through h without tearing when h is present, but tears when h must start from
   noise, so it is a race. Forced topology still makes vortices, which then escape.

9. **Zero and infinity as open ends of scale.** The owner: zero is not measurable; it means "no
   difference resolved yet", and 0 is the dimension of scale, where continuity resumes at another
   scale or in another dimension. Infinity is the same at the other end ("to an ant a tree can be
   infinitely large, to an ocean a tree is small"). In logarithmic scale the apparent zero at a
   void becomes an infinite axis on which the phase stays continuous, and the winding is what
   stays constant along it. Both ends are the edges of one observer's window, and every
   measurement we made had both ends set by our choices (the cell size, the periodic box).
   The live disk now lets any node be the observer.

### Vocabulary (for later sessions)

- Don't write "= 0" or "vanishes" for a measured quantity. Write "below resolution (tool,
  aperture, time)" and give the smallest measured value.
- Don't write "infinite" for something beyond the large end. Write "beyond the window".
- The periodic box closes the large end by our choice. "Total charge = 0 on a torus" is that
  closure, not a finding.

### What ran aground this session

- Tier 2 (a self-rewriting coefficient c): no crisp eigenform; positive feedback collapsed to
  uniform c, and negative feedback never equilibrated.
- First tetrahedron attempts: putting the branch axes into the parent's space and projecting with
  cos 109.47° was wrong; the branches live in their own subdomains. The angle is not fixed in a
  projection; the owner corrected this toward hyperbolic geometry.
- My suggestion that quantised flux caps the branching was wrong: quantisation belongs to the
  closed-loop measurement, not the field.
- Tier 3 antieigen numbers are not reliable yet (non-smooth descent chatters).
- I kept treating zero as observed ("the field reaches zero"). It never was: every such value was
  below the tool's resolution.

### Open threads

- Next (the owner): counting and succession, built on this model.
- Scale tree of the real field, open at both ends: which voids at one scale come from which at a
  finer one; does min|Ψ| settle to a floor or keep shrinking as resolution improves?
- Open boundaries instead of a periodic box: what happens to total charge when the large end is
  left open?
- What selects three branches? Helicity bookkeeping allows any number.
- Seed the escape race and find what decides between tearing and escaping in a real system.
- A two-scale aperture test of winding versus interference on the existing runs.
- A network model of 3-spheres joined by 120° transitions: the −1 after one cycle, and
  locked → quasi-periodic → aperiodic.
- A spin-2 condensate simulation, where tetrahedral vortex charges arise from the equations
  rather than being imposed.

8. **A working model.** The owner's rules run as equations: a tree of 3-spheres joined by 120°
   transitions, opened by shear and closing when it relaxes. Weak drive flickers and settles back
   to one vortex; strong drive cascades to full depth; strong coupling at the edge keeps a partial
   tree breathing. A printable STL of one of its states was made.

### Pages built

Vortex Branching Explorer (`viewer/vortex_branching.html`, a schematic) and Vortex Network Model
(`viewer/vortex_model.html`, the live computed model).
