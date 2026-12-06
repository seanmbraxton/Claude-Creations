# Phase field → voids → winding (and a lift through them)

Second session. Run every script from inside this folder (`cd phase_field`); outputs go to
`out/`. Committed figures and summaries are in `results/phase_field/`; the interactive page is
`viewer/vortex_branching.html`.

Stack: Python 3, numpy, matplotlib (`pip install numpy matplotlib`). All runs are on
a periodic grid with dx = 1 and dt = 0.05. Every number below comes from the outputs in `out/`.

| file | what |
|---|---|
| `cgl.py` | Tier 1 core: CGL, ETD2 pseudo-spectral integrator, plaquette winding, N(ε), core diagnostics, birth/death tracker |
| `viz.py` | hue = phase, brightness = r/max r, ○ = +1, ● = −1; time series; spectrally upsampled core zoom |
| `run.py` | Tier 1 CLI; prints a pass/fail for each success criterion and writes `summary.json`/`summary.png` |
| `lift.py` | Tier 1b: void resolved by a third field component (see below) |
| `selfrewrite.py` | Tier 2: slow c(x,y,t) rewritten by local intensity |
| `hyper.py` | Tier 3: nonlinear hypergraph Laplacian, λ₂, power-iteration eigenpairs, antieigen descent |
| `shear_escape.py` | does the extra dimension open wherever shear makes the flow discontinuous? |
| `picture.py` | schematic of the owner's branching picture (still + animation) |
| `network.py` | the working model: a tree of 3-spheres joined by 120° transitions, opened by shear |
| `print_model.py` | a printable STL of a state the working model reaches |

```bash
python run.py --b 2 --c -1 --init noise --steps 8000 --out out/turb
```
```bash
python run.py --b 0 --c 0  --init noise --steps 8000 --out out/calm
```
```bash
python run.py --b 2 --c -1 --init shear --steps 6000 --frames 100 --gif --out out/shear
```
```bash
python lift.py --b 0 --c 0 --out out/lift_calm
```
```bash
python selfrewrite.py --feedback pos --out out/t2_pos
```
```bash
python hyper.py --metric euclid --out out/hyper
```

Each N = 256 run takes about 1–1.5 minutes on one core.

## Tier 1 — results (N = 256)

| criterion | turbulent b=2,c=−1 (t=400) | calm b=c=0 (t=400) | shear seam b=2,c=−1 (t=300) |
|---|---|---|---|
| 1 every winding is an integer, \|W\| ≤ 1 | PASS (max deviation 4e-16) | PASS | PASS |
| 2 total charge = 0 at every step | PASS | PASS | PASS |
| 3 births/deaths occur as ± pairs | PASS: 99.76% of 29,656 events | PASS: 192 deaths, 0 births | PASS: 99.81% |
| 4 r → 0 at the core, A smooth | PASS: core r/median r = 0.09, max edge jump at a core = 0.72 of the global max, 100% of cores have an interior zero of the bilinear field | PASS | PASS |
| 5 N(ε) strictly decreasing | **FAIL**: flat to within 1% for ε ≤ 4 | PASS | **FAIL**: 241.7 → 242.8 → 244.8 for ε ≤ 4 |
| 5b same, within 2 SEM of snapshot noise | PASS | PASS | PASS |

N(ε) is the mean over 21 late-time snapshots. In the turbulent run it is 253, 253, 251, 188, 68, 19, 5 for ε = 1…64. It has a **plateau below the core size** (ξ ≈ 2–4 cells), then a steep fall. Coarse-graining cannot remove a void smaller than the grain until the grain exceeds the core. The strict criterion as written in the brief fails because of that plateau. 5b is my addition, not a criterion from the brief.

The calm case is pure coarsening: zero births, only pair annihilations. The turbulent case sits at a steady N ≈ 250, about 19 pair births and 19 pair deaths per unit time.

**Honesty notes.**
- Criteria 1 and 2 are lattice identities. Each wrapped edge difference is counted twice with opposite signs, so ΣW = 0 *exactly* on a torus, whatever the field does. Criteria 1 and 2 test the bookkeeping. The physics is in criterion 4: the nonzero plaquettes are exactly where the smooth field has a zero. `core_zoom.png` shows this: |A| → 0 at the crossing of Re A = 0 and Im A = 0, with no tear.
- Criterion 3 needs tracking. A same-sign "birth + death" 2–6 cells apart in one step is a fast defect jumping cells, so it is logged as a *hop*. The turbulent run had 959 of these.

## Tier 1b — the extra dimension at the void (`lift.py`)

At a zero of A ∈ ℂ the phase has no referent, and the singular 1-form dθ has
d(dθ) = 2π W δ. The lift adds a real component h:

```
dA/dt = A + (1+ib)∇²A − (1+ic)(|A|² + β h²) A
dh/dt = μ h + D ∇²h − (β|A|² + h²) h        (symmetric coupling: gradient flow when b=c=0)
```

h = 0 is stable in bulk (β|A|² > μ). It is unstable where |A| → 0, and the h-only state is unstable when μβ < 1. So h lives only on the voids. Then n = (Re A, Im A, h)/|Ψ| ∈ S² is defined everywhere.

dθ is replaced by the smooth connection a = (1 − n_z) dθ. Its exterior derivative **da = Ω = n·(∂ₓn × ∂ᵧn)** is a smooth 2-form. By Stokes, the winding is now read as the area that 2-form sweeps, not as a loop around a hole. Each void also carries a new bit, sgn h: which hemisphere it escaped to.

The calm regime (μ = 0.6, β = 1.2, D = 0.05, N = 256, t = 400; `out/lift_calm/`) works cleanly:
- **No void stays degenerate:** min |Ψ| stays at least 0.04 in late time, versus min |A| = 0.002. h ≈ 0.59 at cores and 0.01 in bulk.
- **The delta becomes smooth:** the central plaquette carries a median of 8% of a core's flux. The unlifted delta puts 100% there.
- **Stokes holds:** flux per core / 2π = 0.99996 ± 2e-5, and the sign rule (flux sign = W·sgn h) holds for 100% of cores.
- **The new bit is stable:** sgn h flipped on 5 of 34,470 tracked core-steps.
- **New conserved charge:** the total skyrmion number Q₂ = ΣΩ/4π is an integer to 1e-13. It changed 25 times while about 49 pairs annihilated. A pair whose two cores escaped to the same side annihilates smoothly. A pair whose cores escaped to opposite sides holds a unit of Q₂, and can annihilate only by passing |Ψ| through 0.

Defect turbulence does not lift cleanly (`out/lift_turb/`, μ = 0.75, β = 1.25). Cores lift (h ≈ 0.57), but h leaks into the bulk (rms 0.18), and Q₂ jumped 606 times. The scan in μ, β, D found no clean window.

The structural reason: in (x, y, t), the zeros of a 2-component field are lines, the voids' worldlines. The zeros of a 3-component field are isolated points. The lift turns a persistent void into a momentary event where history is rewritten (Q₂ changes). Turbulence creates pairs constantly, and each creation passes through such a point.

## Tier 2 — self-rewriting c (exploratory; `out/t2_pos`, `out/t2_neg`; τ = 50, t = 600)

- **Positive feedback** (bright → calm c, dark → turbulent c) collapses to *uniform* turbulent c ≈ −1.46 (spatial std 0.012, |c − g| = 0.015). There are no domains, and defect density is uncorrelated with c (r = 0.02).
- **Negative feedback** keeps c heterogeneous (−1.08 to −0.28) and never equilibrates (|c − g| ≈ 0.27 throughout). Defect density vs c: r = −0.13.
- **Turning angle:** the brief's 1 − Re⟨A′, A⟩/‖·‖‖·‖ is dominated by the global phase rotation of CGL, so `selfrewrite.py` also logs a gauge-free 1 − |⟨A′, A⟩|/‖·‖‖·‖. The gauge-free turning tracks defect count (r = 0.40 / 0.52). Against the rewrite rate |∂ₜc| it correlates weakly, with opposite sign in the two feedback modes (r = +0.21 / −0.37).

So far there is no crisp eigenform: no defect arrangement locks to an equilibrated c. That is consistent with the brief's "open bet".

## Tier 3 — hypergraph antieigen (research sketch; n = 12 vertices, 10 hyperedges)

L_H is the max/min diffusion operator, with ties split evenly rather than by CLTZ's flow LP. Inside a region with a fixed active set it equals a graph Laplacian M_σ, so it is piecewise linear.

| | Euclidean metric | degree metric (D⁻¹L) |
|---|---|---|
| λ₂ = min Rayleigh quotient on 1⊥ (best of 20 descents) | 0.453 | 0.312 |
| nonlinear eigenpairs from power iteration (residual < 1e-7) | 11, in [5.49, 7.53] | 24, in [1.74, 2.00] |
| antieigen μ_min = min cos∠(x, L_H x) | **0.445** | **0.581** |
| linear benchmark: Gustafson μ of the clique expansion | 0.500 | 0.731 |
| descents ending on a switching surface | 57% | 60% |

Findings:
- In both metrics the most-turned nonlinear state turns *harder* than the linear clique-expansion benchmark.
- The best Euclidean minimiser sits on a switching surface (tie margin 3e-7). Its own piece has μ_lin = 0 because the active graph there is disconnected, so the minimum is cut off by the piece boundary, not set by an interior linear antieigenvector.
- The antieigen states differ between the two metrics, confirming that the object is not canonical.
- Each descent crosses switching surfaces 500–2,800 times.
- **Limits:** plain gradient descent chatters on this nonsmooth problem. The spread across restarts (μ 0.445–0.62; λ₂ 0.45–1.06) shows the minima are not reliably global. The λ₂ minimiser also has residual 0.28 under even tie-splitting, because it sits on a tie where L_H is set-valued. A bundle or proximal method and CLTZ's exact tie resolution are the next steps.

## Shear opens the extra dimension (`shear_escape.py`; μ = 0.85, β = 1, D = 0.05)

A phase gradient q can only be carried while |A|² ≈ 1 − q², so in the lifted model the
out-of-plane component grows wherever q > q* = √(1 − μ/β) ≈ 0.387, with no vortex needed.

- **Threshold, uniform gradient, no defects:** the measured growth rate of h matches
  μ − β(1 − q²) to four decimals at q = 0.196, 0.295, 0.393, 0.491 and 0.589.
- **Steep band, no forced vortex** (peak gradient 0.79): both runs unwind the band (1.6 → about
  0.2 turns). The control's amplitude collapses to 0.07 along the band (a phase slip). With h
  seeded at 0.05, h opens along the whole band (peak 0.78), |Ψ| never drops below 0.58, and h
  closes again once the gradient has relaxed.
- **It's a race:** with h seeded only by 10⁻³ noise, the slip outruns the escape and |Ψ| dips
  near zero. A moderately steep band (peak 0.63) simply spreads in the plane and nothing escapes.
- **Topology can't be escaped:** a periodic ±q seam forces 2m vortices per seam; the lift only
  makes their cores escape (|Ψ| ≥ 0.26 while |A| → 0.017).

Single runs: illustrations, not statistics.

## Pictures

- `picture.py` → `structure.png` / `structure.gif`: shear seam → vortex → axis (new normal) →
  tetrahedral frame → base torus + three unequal coupled tori → a vortex on a branch-torus surface
  punches a void inward → the structure repeats down a throat; plus the same branching in the
  hyperbolic disk with flux as width and accumulated phase as hue.
- `viewer/vortex_branching.html`: the interactive version (rotation and phase-locking, flux
  imbalance, rational vs incommensurate winding, recursion depth, shear escape vs tearing, the
  measuring loop's path-dependent phase, and one cycle through the three branches returning −1
  after 360° and +1 after 720°). Schematic: sizes, rates and λ are illustrative.

## The working model (`network.py`; live page `viewer/vortex_model.html`)

Every shape is computed. A tree of nodes; each node is its own 3-sphere, z = (z₁, z₂) ∈ ℂ²,
with arg z₁ the toroidal phase and arg z₂ the poloidal phase.

**Owner's rules:**
- each node turns freely in its own 3-sphere;
- children join their parent by a 120° transition U_k about tetrahedral leg k, with U_k³ = −1,
  U_k⁶ = +1, and the U_k not commuting (all checked);
- shear above threshold opens three unequal branches; a branch opens only while the shear lasts;
- the measuring loop reads the Bargmann product around the root's three branches.

**My choices** (flagged in the code):
- shear is driven by the surface slipping at Δω;
- the pull between nodes is weighted by flux, and strain is shared by flux;
- branches grow at σ = μ − β(1 − s²) (the measured escape rate);
- smaller flux spins faster;
- split shares are set by the parent's phase.

The Python model and the browser model agree to five decimal places on identical inputs.

**Regimes (sweep over Δω and K, T = 200, one start state):**

| | what happens |
|---|---|
| Δω ≤ 0.2, any K | branches flicker (2–4 openings, 6–9 closings) and the tree settles back to one vortex |
| Δω ≥ 0.3, K ≤ 0.8 | cascade to depth 4 with 34–41 open nodes; nothing closes |
| K = 1.6, Δω = 0.3 | a partial tree (about 14 open nodes, depth 3) that keeps opening and closing (9 closings) |
| K = 1.6, Δω = 0.6 | the tree stops at about 26 nodes |

The threshold rule is built in. Where the switch falls (between Δω = 0.2 and 0.3, nearly
independent of K), flicker versus cascade, and the partial trees at strong coupling all emerge.
The periodic / quasi-periodic / aperiodic labels use fixed entropy cut-offs and vary between runs:
read them as rough.

**Hyperbolic disk view** (on the same page, Disk or Both): the live tree projected into a
Poincaré disk.
- **Layout:** the root vortex sits at the centre and the rim is the main enclosure.
- **Placement:** each branch is one exact hyperbolic step from its parent, made by a Möbius move
  that keeps angles. The three onward legs are 60° apart, with the fourth leg back to the parent,
  so every level has the same hyperbolic size and the whole tree fits inside the circle at any
  depth.
- **Encoding:**
  - hue is the phase carried from the root through every 120° join, the step-by-step comparison
    the measuring loop uses;
  - width is flux; opacity is how far a branch has opened;
  - the whole disk turns with the root's rotation.

**Observer re-centring:** tap any node in the disk to stand there. The disk moves by an exact
hyperbolic motion until that node is at the centre.
- **No stretching:** the move distorts nothing, and the rim stays infinitely far in every direction.
- **Two readings of one rim:** from the root, small branches sit near the rim ("too small"); from
  a small branch, the root sits near it ("too large").
- **Zero and infinity:** both are the same rim, the edge of one observer's window, not properties
  of the things measured.

## Printable snapshot (`print_model.py`)

- **State:** Δω = 0.6, K = 0.8, depth limited to 2, frozen at t = 150 with 13 live nodes.
- **Solid:** one watertight body, 98 × 98 × 58 mm, 44.6 cm³, 138k faces
  (`results/phase_field/vortex_snapshot.stl`).
- **What's in it:** the plate carries the phase as relief (ridges where cos(phase) is high)
  fading into the vortex. Tori are sized by flux and turned to their computed phase; the throat
  and sub-unit sit on branches that opened further.
- **Print rules:** rods ≥ 1.2 mm radius, tubes ≥ 1.1 mm, every torus held to its leg by spokes.
- **Printing:** tilted tori overhang, so print FDM with tree supports, or use resin.

## Spiral probe (`spiral_probe.py`): the owner's measurement around a core

**The probe:**
- Go out along a spiral (one revolution about the vortex axis per resolution step ε in log-scale)
  counter-clockwise, and come back clockwise, offset by ε.
- Each closed thin band reads the vorticity of the amplitude-weighted flow |A|²∇phase passing
  through it.
- The bands tile the window from the inner radius to the outer one.
- Because the radius is tied to the angle, every point is crossed from one direction only, so
  the starting axis is swept over 48 directions.

**Results on the calm run, most isolated +1 core, window r = 0.15–12 cells:**
- The charge is spread over scale, peaking at 1–2.5 cells.
- The window total converges toward 0.975 as ε shrinks (1.089, 0.964, 0.972 at ε = 1, 0.4, 0.1).
- The remainder outside the window: 0.0075 inside r = 0.15, and 0.018 beyond r = 12.
- Sweeping the starting axis changes the total by only 0.0037.

**Results on the turbulent run, most isolated −1 core:**
- The direction-dependence (the spread across starting axes) grows outward, from about 0 at the
  core to 0.42 in the 5.5–12 cell band.
- The window total ranges over −0.11 to −0.53 (mean −0.32) depending on the starting axis.
- A pair 1 cell apart reads +0.0002 in a window that stops at 0.33 cells: below resolution there.

Single snapshots; illustrations, not statistics.

## Two angles on a lifted core (`torus_probe.py`, on `out/lift_calm/final_field.npz`)

Around six calm lifted cores, each loop is averaged over the full turn, so the starting axis drops
out. Per radius:
- **Toroidal angle (in-plane phase):** turns exactly ±1 per revolution at every radius.
- **Poloidal angle Θ = atan2(|A|, |h|) (out-of-plane tilt):** locked to the radius by the core
  profile. It reads 5.7° at r = 0.15 (near the pole), 27° at 0.67, 55° at 1.2, 86° at 2.2 and 90°
  (in the plane) beyond r ≈ 3. One core spans a quarter of a poloidal circle, from the pole to the
  plane.
- **The cubic N = |h|(g² − n²) is not constant:**
  - about −0.003 inside, peaking at −0.12 to −0.13 near r ≈ 1.2–1.7, and below 10⁻³ beyond r ≈ 4;
  - the profile repeats almost identically from core to core, a reproducible signature of the hole's
    shell;
  - the current equations do not conserve it, so a field that does would need a different equation.

`lift.py` now also saves `final_field.npz` (A and h).

## Do stalling cores branch? (`branching_test.py`)

**The owner's claim:** where the phase rate around a core leaves the window (stalls or reverses),
secondary branches follow.

**Setup:** turbulence, N = 128, t = 50–350, four seeds.
- Every 1 time unit, each core gets a score: the smallest local rate on loops of radius 1 and 2
  cells, relative to the net turn (1 = even, 0 = stalls, below 0 = runs backward).
- Pair births within 6 cells over the next 5 time units are counted.
- Comparison: the most-stalled quarter of cores against the steadiest quarter, inside each
  nearest-neighbour range (to control for crowding).

**Results:**
- A strict pass/fail rule fails for more than 99% of turbulent cores; 66% have locally reversing
  phase within 2 cells.
- In 17 of the 20 comparisons (4 seeds × 5 crowding ranges), more births follow near the most-stalled
  cores, typically 1.2–1.3×, with a range of 0.89–1.59.
- The second generation (do children of stalled parents stall more?) is inconclusive: 21–66
  children per group, mixed direction.

Per-seed numbers are in `results/phase_field/branching/`. A consistent but modest tendency, not a
rule; the score and the radii are my choices.

## Where do the branches appear? (`branching_direction.py`)

**Setup:** for each core (turbulence, four seeds) I find, on a loop of radius 2 cells, the angle
where the phase rate is lowest (the stall or reversal point) and where it is highest. Births at
1.5–6 cells over the next 3 time units are located by their angle around the core. Uniform would
put 25% within ±45° of any chosen direction.

**Fraction of births within ±45°:**

| direction | seed 3 | seed 4 | seed 5 | seed 6 |
|---|---|---|---|---|
| the stall point | 14.7% | 13.5% | 13.9% | 13.6% |
| the fastest point | 48.2% | 48.4% | 48.6% | 50.4% |
| the nearest other core | 23.6% | 20.5% | 19.2% | 22.7% |
| stall point, cores whose stall faces away from their neighbour | 13.1% | 14.1% | 14.3% | 11.7% |

**Results:**
- Births avoid the stall: the histogram dips to its lowest at the stall angle and peaks around
  ±90° from it.
- Births concentrate where the phase runs fastest (p below 10⁻⁶⁰ in every seed).
- Births are nearly unrelated to the direction of the nearest core, so the result is not
  "births between cores".

**Reading:** branching comes from the crowded end of the rate window (the phase changing very
fast, toward the ∞ side), not from the stalling end (toward the 0 side). This matches the escape
threshold: a gradient too steep for the plane tears or escapes.

**Caveat:** a new pair may already be forming below detection when it speeds up the phase on the
loop, so this may be a precursor rather than a cause. The horizon dependence has not been checked.

## Is branching a carry? First test (`carry_test.py`): not supported as designed

**Predictions:**
1. The parent core's crowding (its peak relative rate on a loop of radius 2) should drop after a
   nearby birth.
2. The crowding just before a birth should cluster at a threshold, a "base".

**Setup:** four seeds, 67–86 parents each, about 4,500 control cores.

**Results:**
- **Relief:** after a birth, the parent's crowding rose instead of falling (median change +0.33 to
  +1.20). Only 24–45% of parents dropped, against about 48% of controls, which barely changed
  (median change about +0.05).
- **Threshold:** the parents' crowding before birth had a median of 2.9–3.4, against 2.7 for
  controls and 3.2 for all cores. It was no more tightly clustered than for all cores (spread
  ratio 0.71–1.05). No base appeared.

**Design flaw (mine):** the newborn pair appears 1.5–6 cells away, so it often sits next to the
parent's 2-cell loop and itself speeds up the phase there. The "after" reading is contaminated by
the carried unit.

**Better tests:**
- a loop large enough to enclose the parent and the newborn pair (the pair is net zero, so the
  carry predicts the outer loop evens out);
- for a threshold, the phase gradient and amplitude at the birth site itself just before the
  birth.

## A restoring force against opening a branch (`restoring_test.py`)

**The owner's idea:** something like surface tension resists growing another dimension.

**Setup:** turbulence, four seeds, about 1,430–1,540 newborn pairs each. Every pair is tracked
until either member disappears.

**Results:**
- **Most births fail:** 40–44% close within 0.5 time units, and 50–54% within 1; only 15–19%
  survive 5 time units or more.
- **Lifetimes fall into two groups:** a peak of flickers lasting a step or two, a dip, then a
  second hump of survivors lasting about 2–6 time units (log-lifetime histograms in the JSON).
- **Survival grows with how far apart the pair gets in its first 0.5 time units:**
  - below 1.5 cells, 0–14% survive;
  - at 1.5–2.5 cells, 15–25%;
  - at 2.5–3.5 cells, 17–34%;
  - at 3.5–5 cells, a peak of 30–40%;
  - beyond that, it declines slightly (24–33%), probably from meeting other defects in dense
    turbulence.

  The rise sits around 2–3 core sizes (the core's half-scale is about 1.8 cells). It is gradual,
  not a sharp step. The smallest-separation bin is small (16–26 pairs), and the separation is
  known only for pairs alive at 0.5.

**Reading:** carries are attempted constantly and mostly undone. A new branch holds when it gets
far enough apart to resist being pulled back. The threshold looks like a size, not a level of
crowding.

**Caveat:** the shortest lifetimes (0.05–0.1) may partly be detection flicker rather than physical
births.

## A place that counts (`counting_disk.py`)

**Setup:** a calm field on a closed (periodic) box, so its total winding stays fixed. A rotation
drive Ω acts only inside a disk of radius 24 and ramps slowly from 0 to 0.2 over t = 1500.

**Without fluctuations:** nothing enters at all up to Ω = 0.06. Turning inside needs a void inside
and an opposite void outside at once, and the field resists that.

**With small noise (0.02·√dt per step):**
- **Resistance:** the count stays at 0 until Ω ≈ 0.104.
- **Burst:** then 13 voids enter within ΔΩ ≈ 0.003, in steps 2, 4, 6, 11, 13. Each step is matched
  exactly by opposite voids outside.
- **Placement:** the 13 opposite voids settle as an evenly spaced ring just outside the disk's edge;
  the 13 inside form a cluster.
- **Count holds:** it then stays at 13 while Ω doubles to 0.2.
- **Phase speeds up elsewhere:** in the ring just outside the disk, the phase rate jumps from
  0.007 to about 0.05 at the burst, then climbs steadily to 0.082 while the count stays fixed.

Single run; the capacity of 13 and the burst size are not yet explained (disk size, edge width
and noise are my choices).

## Playing with the counting place (`counting_lab.py`)

Ten runs in parallel. The calm field and rotation drive are the same as in `counting_disk.py`,
with noise 0.02 unless stated. Event lists are in `results/phase_field/counting/lab_events.json`;
the figure is `lab.png`.

**Memory (R = 24, drive 0 → 0.2 → 0):**
- **Up:** the count enters at Ω = 0.106 (0 → 13 in a burst), then 13 → 14 at 0.196.
- **Down:** the count holds until the drive falls to 0.053, half the drive that made it. It then
  leaves mostly one at a time (14 → 4 by Ω = 0.045).
- **A last 4 hold on:** they stay down to Ω ≈ 0.013 before leaving.
- The count outlasts its cause: hysteresis, a remembered count.

**Size (R = 8–32; first break, then the count held after it):**

| R | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|
| first break, Ω | 0.449 | 0.260 | 0.177 | 0.132 | 0.106 | 0.087 | 0.074 |
| Ω × R² | 28.7 | 37.4 | 45.2 | 53.0 | 61.3 | 67.9 | 75.6 |
| count held | 4 | 5 | 7 | 9 | 13 | 14 | 16 |

- **Count follows the edge:** the count held grows roughly as R/2, with the size of the edge, not
  the area. The opposite voids sit evenly spaced on the rim.
- **Barrier grows with size:** the drive needed, scaled by area, rises steadily with size.
- **Entry pattern:** R = 16 and 20 enter almost one at a time; larger places burst.

**Second break:** at roughly 1.8–2× the first drive, a second group enters:
- R = 28: 14 → 17 at Ω ≈ 0.167–0.170;
- R = 32: 16 → 21 at Ω ≈ 0.143–0.148;
- R = 24: 14 → 22 at Ω ≈ 0.21–0.24 in the push run.

**Push run:** the field blew up numerically at Ω ≈ 0.24 (the explicit step is too large for
that drive). Everything past that point is invalid.

**Noise:** more noise (0.05, 0.08) brings entry slightly earlier (0.102, 0.099) and splits
bursts into smaller steps. The second stage arrives at Ω ≈ 0.18–0.19.

Single runs per setting: illustrations. The disk size, edge width, noise and ramp rate are my
choices.

## Division in the medium (`remainder_ring.py`)

**Setup:** n same-turning voids start at random. There are k pinning wells ("places") on a ring at
radius 22, with the n opposite voids held far out at radius 54. Each run settles for T = 400, for
10 divisions (n/k from 7/5 to 13/9) with 2 seeds each.

**No wall (wells of width 3):**
- Only 3–7 of the 7–13 voids stay inside.
- Same-turning voids push the extras out to the far ring, where pairs cancel.
- With no wall, this medium ejects its remainder.

**Confining wall at r = 34–42 and wider wells (width 5):** all n stay inside.
- **No stacking:** a place never holds two. The quotient never reaches 2, so "n = qk + r" with
  remainder places never happens.
- **A second ring:** everything the place ring does not take forms a second ring at r ≈ 31,
  further out (at larger scale), pressed against the wall.
- **Places given up:** the inner ring holds only 4–8 voids, often fewer than k. For example,
  13 over 8 places settled as 4 inside + 9 outside, and 12 over 7 as 5 + 7.

**Caveats:**
- Gaps within each ring are still uneven at T = 400 (std/mean 0.36 inner, 0.51 outer), so the ring
  is not settled. The evenness test (are remainder gaps only floor(k/r) and ceil(k/r)?) is not
  answered yet.
- The second ring's radius is set by my wall.

## Births measured against a cyclic relation, not time (`relational_births.py`)

**Why a relation:** a single phase means nothing here (shifting all phases by the same amount
changes nothing), so the "clock" is a relation. Each core's own phase offset is read on a loop of
radius 2, with angles measured toward its nearest neighbour. The relation is the difference of the
two offsets, a cyclic number from −180° to 180°.

**Comparison:** for every birth, I read the relation between the parent and its nearest
neighbour just before the birth, and compare it with the same relation sampled across all core
pairs.

**Results (4 seeds):** births strongly prefer the half-cycle, where the relation is near ±180°
(e^{iΔ} ≈ −1), and avoid the in-phase region near 0°.

| relation | −180…−150° | −150…−120° | −30…0° | 0…30° | 150…180° |
|---|---|---|---|---|---|
| births / expected, same-turning pairs | 1.5–3.8 | 2.3–5.2 | 0.6–1.2 | 0.5–0.9 | 2.1–3.5 |
| births / expected, opposite-turning pairs | 2.9–4.5 | 1.6–3.0 | 0.8–0.9 | 0.8–0.9 | 1.1–2.4 |

- χ² against the control: 68–206 with 11 degrees of freedom in every seed and pair type.
- Same-turning pairs: 237–314 births per seed; opposite-turning pairs: 977–1068.
- **Caveat:** an emerging pair may already bias the relation just before it is detected (the
  precursor question again).

## Third-order relations: the loop of relations around three cores (`relational_triads.py`)

**The quantity:** T = D(p,o1) + D(o1,o2) + D(o2,p), around the parent p and its two nearest
cores, read without time. Four seeds, about 1,200–1,400 births each.

**Results:**
- **No consistent preference beyond the pair relation:**
  - across all triangles, χ² is 13–30 (11 degrees of freedom), and the bins that stand out
    differ from seed to seed;
  - among triangles whose parent pair is already near the half-cycle (155–188 births per seed),
    χ² is 7–57, again with no repeated pattern.
- **An exact identity from geometry:** when all three cores turn the same way, T is always ±180°
  (a relation of −1). This is forced by how the relations are read (the angles of a triangle add
  to a half-turn), so it is built in, not learned from the dynamics. Triangles with mixed turning
  have no such constraint.
- **Births where relations are less correlated:** the median correlation of the three pairwise
  relations is lower at births (0.54–0.57) than in the control (0.59–0.61), in all four seeds. The
  effect is small but consistent: strongly correlated relations hold together, and weaker
  correlation goes with branching.

## Tetrahedral unit seen in the plane (`tetra_enclosure.py`): no effect

**The owner's statement:** the smallest closed simplex in which new relations form is the
tetrahedral unit around an ε-centre. In the plane I read this as a core enclosed by the triangle
of its three nearest neighbours.

**Results (four seeds, 1,214–1,382 births each):**
- **Enclosure:** parents are enclosed about as often as cores in general (0.22–0.28 against
  0.26). Within each crowding range the ratio scatters around 1, from 0.70 to 1.50, in both
  directions.
- **Location:** births of enclosed parents fall inside the enclosure about as often as random
  points at the same distance would (0.53–0.64 against 0.56–0.62).

**Reading:** a flat field cannot hold a tetrahedron. Its fourth direction is the out-of-plane one,
so a fair test needs the lifted field or a 3-D field.

## The tetrahedral unit in the lifted field (`tetra_lifted.py`)

**Setup:** lifted turbulence (μ = 0.75, β = 1.25), four seeds, about 1,000–1,300 births each. At a
core, the four field-space directions are the core's own and the field read 2 cells toward each
of its three nearest neighbours. They close a tetrahedron around the void when the centre of
field space lies inside them.

**Results:**
- **Closed tetrahedra are rare everywhere:** 0.9–1.6% at births against 0.8–1.0% for all cores.
  There is a slight excess in 3 of 4 seeds, from only about 10–20 births, so it is not
  established. The covered fraction of the sphere looks the same (medians 0.007–0.010 against
  0.011–0.012).
- **Lifted cores branch less, consistently:** the parent's core is lifted (|h| > 0.3) in 55–59%
  of births, against 71–74% of all cores, in all four seeds. Escaping into the extra dimension
  and branching act as alternatives: a core that has resolved its continuity through the lift
  needs to branch less.
- **Why closure almost never happens:** with one extra component, the lift bulges toward one pole
  at a core, while its neighbours sit near the in-plane equator. Closing around the void needs
  directions on both sides, which this medium rarely produces.

## Opposite escapes (`tetra_pairs.py`)

**Setup:** each core is classed by itself and its nearest neighbour: both lifted to the same side,
lifted to opposite sides, only one lifted, or neither lifted. Lifted turbulence, four seeds.

**Branching by class:** a class's share of births divided by its share of cores. The ordering is
the same in every seed.

| class | share of cores | birth ratio | closed tetrahedra (all cores) |
|---|---|---|---|
| same side | 0.41–0.46 | 0.67–0.76 | 0.2–0.4% |
| opposite sides | 0.13–0.15 | 0.88–0.91 | 1.3–2.0% |
| one lifted | 0.29–0.31 | 1.10–1.31 | 1.0–1.5% |
| neither | 0.11–0.14 | 1.59–1.74 | 1.4–2.0% |

**Results:**
- **Branching follows unresolved continuity:** a shared escape (both cores lifted the same way)
  branches least. Opposite escapes branch more, then one lifted, then neither lifted, which
  branches most.
- **Closure is suppressed by a shared escape:** closed tetrahedra are 5–7× rarer in same-side
  pairs. Opposite-side pairs reach the unlifted rate but do not exceed it.
- **Closure doesn't predict births** within a class: 0–2% of births across classes, from a few
  births each.

## Dual tetrahedra: counter-rotating pairs (`tetra_dual.py`)

**The owner's idea:** a dual tetrahedron is the pair counter-rotating. Turning a unit inside out
through the centre reverses both its rotation (winding) and its escape (sign of h).

**Setup:** pairs where both cores are lifted, sorted by rotation × escape, in four seeds. About
13,800–15,600 control pairs and 470–560 births per seed.

| class | share of pairs | eight directions close around the void | birth ratio |
|---|---|---|---|
| dual: counter-rotating, opposite escape | 0.17–0.20 | **64–70%** | **1.17–1.29** |
| counter-rotating, same escape | 0.60–0.65 | 2–3% | **0.86–0.90** |
| co-rotating, opposite escape | 0.05–0.07 | 78–81% | 0.70–1.35 (21–44 births) |
| co-rotating, same escape | 0.11–0.14 | 4–5% | 1.04–1.37 |

**Results:**
- **Closure comes from opposite escape:** with opposite escapes, the two units together close
  around the void 64–81% of the time, against about 1% for a single unit. Rotation direction
  barely matters for closure.
- **Branching follows the pair's net unit at the next level:** the out-of-plane count is
  ½(W₁·sgn h₁ + W₂·sgn h₂).
  - The dual pair and the co-rotating same-escape pair each carry a whole unit (±1), and branch
    more (1.04–1.37).
  - The counter-rotating same-escape pair is neutral (0), the most common pair, and branches
    least (0.86–0.90).
- **Dual against neutral:** dual pairs branch 1.3–1.5× as often as neutral pairs, in every seed.

**Caveats:**
- The co-rotating opposite-escape class is small (21–44 births per seed) and inconsistent.
- The lift threshold, the 2-cell reading and the charge interpretation are my choices.

## The four-component field (`four_field.py`)

**The field:** Ψ = (A, B), with A and B both complex. B grows where A is weak and is suppressed where
A is strong. Turbulent regime, μ = 0.75, β = 1.25, D = 0.05, four seeds, compared on the same seeds
with the three-component lifted field.

**Continuity: the prediction did not hold at this resolution.**
- min|Ψ| over the box has a median of 0.027–0.031 (four components) against 0.026–0.029 (three).
- 88–94% of steps have min|Ψ| < 0.05 with four components, against 91–95% with three.
- A-void births per unit time are unchanged (9.5–10.0 against 9.1–10.4).

**B is active, so the cause is not a passive B:**
- B's magnitude at A's cores: median 0.77–0.79; 77–84% of cores are lifted (|B| > 0.3).
- Newborn cores start unlifted (|B| at cores as low as 0.002–0.005), the same race as before.
- B develops its own voids, 120–220 of them, against 82–90 for A. The added dimension turns too:
  it is a second phase with its own counts, not a filler.

**Closure:**
- Five-direction units (a core plus four neighbours) never enclose the centre: 0 of about 25,000.
- Pairs (ten directions) close about 3% of the time. Closed pairs have more births in 3 of 4 seeds
  (ratio 1.01, 1.27, 1.75, 1.41), the same direction as the dual pairs in the lifted field, on small
  numbers.

## Tuning the dual-pair effect (`optimize_dual.py`)

**Objective:** the contrast, dual-pair birth ratio divided by neutral-pair birth ratio, with at
least 40 dual births per seed.

**Method:** a grid over μ ∈ {0.65, 0.75, 0.85}, β ∈ {1.1, 1.25, 1.4}, D ∈ {0.02, 0.05, 0.1},
searched on seeds 3 and 4. The three best settings, plus the original, were then re-run on held-out
seeds 11–14. Full tables are in `results/phase_field/optimize/`.

| setting (μ, β, D) | held-out contrast (seeds 11–14) | dual births per seed | area lifted (\|h\| > 0.3) | \|h\| in bulk (rms) |
|---|---|---|---|---|
| 0.85, 1.25, 0.10 | 1.42, 1.41, 1.30, 1.29 (mean 1.36) | 111–127 | 48% | 0.28 |
| 0.75, 1.40, 0.10 | 1.09, 1.60, 1.20, 1.41 (mean 1.33) | 48–58 | **14%** | **0.12** |
| 0.85, 1.10, 0.10 | 1.34, 1.40, 1.21, 1.23 (mean 1.30) | 54–88 | 61% | 0.35 |
| 0.75, 1.25, 0.05 (original) | 0.90, 1.29, 1.05, 1.17 (mean 1.11) | 67–124 | 22% | 0.18 |

The lift statistics come from one run per setting at t = 200, seed 11.

**Results:**
- **D = 0.1 wins:** all three winners use the widest lift spread. A more spread-out extra
  dimension around each core sharpens the dual effect.
- **Closure is insensitive to the parameters:** dual pairs close 66–72% of the time in every
  setting.
- **The original estimate was optimistic:** the original setting gives a mean contrast of 1.11 on
  new seeds (one seed below 1), against 1.3–1.5 on the seeds it was first measured on.
- **The strongest setting changes the medium:** at μ = 0.85, β = 1.25 the lift covers half the
  area, no longer only the voids.
- **The setting that keeps the owner's picture (lift only where the plane fails):** μ = 0.75,
  β = 1.4, D = 0.1. It has nearly the same effect (mean 1.33) with the lift on 14% of the area, but
  fewer dual births, so it needs more seeds.
- μ = 0.65 lifts too little to form dual pairs.

## A regime that remembers, forgets and counts dually (`counting_dual.py`)

**Goal (the owner's):** a stable condition that both remembers and forgets, where the count rises in
a dual way once enough shear or vorticity has built up.

**Setup:** the counting place in the lifted calm field. The drive ramps 0 → 0.2 → 0 (t = 0–1000–2000).

**Measures:**
- memory width: (entry drive − half-gone drive) / entry drive;
- forgotten: the share of the peak count released by the end;
- duality: |Q₂| / count, the share of units carrying a whole unit at the next level.

**Sweep 1, noise in A only: invalid.** The lift had decayed to about 1e-145 before any void entered,
so every setting matched the no-lift baseline.

**Sweep 2, noise in A and h:**
- Every setting remembers (memory width 0.65) and fully forgets.
- Duality is 0–25%, no better than the baseline, because escape directions are independent coin
  flips. Partners sit more than 24 cells apart and cannot coordinate.

**Sweep 3, handedness coupling (my choice, motivated by the owner's helicity coupling):** the lift
is nudged along the local rotation of the flow with strength κ. Setting: μ = 0.75, β = 1.4, D = 0.1.

| κ | peak count | memory width | forgotten | duality (Q₂/count) |
|---|---|---|---|---|
| 0 | 12 | 0.656 | 1.0 | 0.00 |
| 0.05 | 12 | 0.648 | 1.0 | **1.00** |
| 0.2 | 12 | 0.644 | 1.0 | **1.00** |
| 0.5 | 12 | 0.624 | 1.0 | **1.00** |

- With κ ≥ 0.05, every unit enters as a dual pair, and the median of Q₂/count is 1.0 throughout.
- Remembering and forgetting are kept.
- With κ = 0.05 and 0.2, Q₂ = 2 remained after the in-plane count was fully released.
- **What holds the residue:** a rerun of κ = 0.2 (stochastic; this time Q₂ = 1 remained) shows one
  + void and one − void left inside the place. Their net in-plane count is 0, but they escaped
  opposite ways (h from −0.85 to +0.83 across the pair), so together they carry one whole unit at
  the next level (Q₂ = +0.97 in that region, 61 cells; min|A| 0.042, min|Ψ| 0.118).
- **Why it stays:** a dual pair can only cancel by passing |Ψ| through zero, which the lift
  protects against. The place has forgotten its count in the plane but still holds a count at the
  next level.
- **Not yet checked:** whether the pair survives indefinitely; this is a single run.
- Single seed per setting.

## Is the dual regime an artefact of construction? (`robustness_dual.py`)

Seven conditions × 2 seeds, at μ = 0.75, β = 1.4, D = 0.1.

| case | entry drive | memory width | forgotten | duality | next-level count left |
|---|---|---|---|---|---|
| tuned (noise 0.02, κ = 0.2) | 0.106–0.108 | 0.54–0.64 | all | 1.0 | 0, 2 |
| noise ×2.5 | 0.103–0.105 | 0.57–0.60 | all | 1.0 | 0, 0 |
| noise ×5 | 0.097–0.099 | 0.49–0.54 | all | 1.0 | 1, 1 |
| disorder ±30% | 0.081–0.090 | 0.40–0.47 | all | 1.0 | 2, 0 |
| disorder + noise ×2.5 | 0.081–0.089 | 0.45–0.49 | all | 1.0 | 0, 0 |
| weak coupling κ = 0.02 vs noise ×2.5 | 0.103–0.105 | 0.59–0.61 | all | 1.0 | 0, 2 |
| no coupling, disorder + noise | 0.081–0.089 | 0.49–0.52 | all | 0.00–0.14 | 1, 0 |

**Results:**
- **Duality is built in by the coupling.** Without it, disorder and noise produce none (0–0.14).
  With it, duality is 1.0 under 5× noise, 30% disorder and a 10× weaker coupling. The mechanism is
  robust once present, but the medium does not supply it.
- **Memory is robust but shrinks:** the width falls from 0.54–0.64 to 0.40–0.49 under disorder.
  Weak spots let the count enter earlier (drive 0.081–0.09 against 0.107).
- **Forgetting is complete in every case.**
- **The next-level leftover is occasional, not reliable:** a protected trace of 1–2 remained in 7
  of 14 runs.

## Audit: what is scaffolding (owner's review)

The owner's core:
- the medium extends continuously into a direction it does not yet occupy, to stay stable;
- the tetrahedral structure is the pathway for that extension while circulation on the surface is
  kept;
- singularities, at zero or at infinity, are transitions between domains.

Count is not yet defined by the owner, so the count-based work above is provisional. That covers:
vortex counts, place capacities, "remainders to the next whole", births tallied per class, and
dual "units".

Scaffolding of mine, not findings:
- `network.py` and both explorer pages;
- the cubic N law;
- the closure operationalisation (sampled directions, hull test);
- the κ coupling;
- the counting-disk, well and wall scenarios.

Continuous results that stand:
- the escape threshold, and escape versus tearing;
- the rate window;
- the spread of the spiral probe over scale;
- crowding and the half-cycle relation at new structure;
- the opened domain developing its own singularities.

## A count revealed by closure (`closure_iteration.py`)

**The owner's condition:** count only if an iterative branching method returns to closure and the
method reveals it.

**The iteration:** at each step, turn about the incoming axis by a continuous 2πι, branch along the
onward axis the turned frame points most toward, then transfer so the next node's back axis is the
one just travelled. Closure means the accumulated frame returns to within ε of the start, either as
an orientation or as a full return on the 3-sphere. Choices of mine: the most-aligned branching rule
and the most-direct transfer.

**Results:**
- **Pure branching (ι = 0):** each step turns the frame by 70.53°, the tetrahedral angle
  arccos(1/3). Five steps reach 352.64°: near closure, with a gap of 7.36° that never closes.
- **The revealed counts are the step's return times:** the continued fraction of 70.53°/360° is
  [0; 5, 9, 1, 1, 2, 2], so the closure step counts are 5, 46, 51, 97, 245, 587, …. Which one
  appears depends on the resolution: 5 at coarse ε, then 51, 97 and 245 as ε shrinks.
- **With continuous turning ι:** the first-closure count forms a fan of plateaus (5, 4, 3, 2, …)
  between regions that close only at ever larger counts.
- **Finer resolution:** a growing share of ι never closes within 400 steps (24% at ε = 0.01 for
  orientation, 62% for the full 3-sphere).
- **The full 3-sphere return needs twice the steps in places** (5 → 10).

### Recognition as autocorrelation (owner: correlation of the memory carried with the memory now)

Read the closure iteration with no ε at all. C(n) = |correlation of the carried frame with the
starting frame| after n steps (the scalar part of the accumulated quaternion; ι = 0).

**Record peaks** (each a return more familiar than any before): n = 5 (C = 0.99794), 46 (0.99929),
51 (0.99965), 97 (0.99994), 245 (0.99999), 587 (0.99999). These are exactly the
continued-fraction return times. The threshold is not imposed: a step is recognised when the
correlation exceeds every earlier one, so it is set by the memory's own history. 1 − C is what is
left unclosed at each recognition.

Reproduce:

```
python -c "import numpy as np, closure_iteration as ci; w,_=ci.iterate(0.0,700); C=np.abs(w); b=0
for i in range(1,len(C)-1):
    if C[i]>C[i-1] and C[i]>=C[i+1] and C[i]>b: print(i+1, C[i]); b=C[i]"
```

## What the field itself distinguishes as a landmark (`landmark_test.py`)

**The owner's point:** before count, the field needs a reference point that is distinguishable from
the rest. Measure correlation of correlation.

**The measure:** for 8×8 patches over 60 frames (one per time unit), with no knowledge of voids:
- persistence: correlation with the patch's own past, across lags;
- distinctness: one minus the correlation with neighbouring patches at the same moment;
- signature stability (correlation of correlation): the patch's lag-correlation profile in the
  first half of the window, correlated with the profile in the second half.

**Calm field:**
- Every patch persists (about 1.0, since the field is nearly static), so distinctness decides.
- Patches containing a void are 44× more distinct (0.397 against 0.009).
- The top 10% of landmark scores contain voids 14.4% of the time, against a 1.5% base rate. That
  means about 96% of void patches rank among the top 10% of landmarks.
- Their signatures are the most stable (1.00 against 0.955).
- Without being told, the field's own landmarks are its voids.

**Turbulent field:**
- Fixed patches find no landmarks. Voids move too fast to stay in any patch for more than half the
  window, and patches persist only 0.73.
- A landmark in a flowing medium cannot be recognised from a fixed place: it has to be carried,
  following the patch that best matches its own past.

## Arithmetic relative to what the medium can distinguish (`ring_arithmetic.py`)

**Setup:** the counting place leaves rings of evenly spaced voids around its edge; place radii 8–32
gave rings of 4, 6, 8, 9, 16, 19 and 21 landmarks. A walker steps k landmarks at a time, carrying
the field around the starting landmark in a fixed orientation. A return is recognised when the
similarity reaches the familiarity threshold. Bookkeeping predicts the first return at n/gcd(n, k).

**Results:**
- **When landmarks are distinguishable, recognition reproduces the bookkeeping exactly** (100% in
  every ring). This holds with wide patches (21 cells), or narrow patches (11 cells) with strict
  familiarity (0.99, and 0.95 except in the 21-ring).
  - The prime ring (19) never returns early, at any step size.
  - Composite rings return early at exactly their shared-factor step sizes: 4-ring 1 of 3, 6-ring
    3 of 5, 8-ring 3 of 7, 9-ring 2 of 8, 16-ring 7 of 15, 21-ring 8 of 20.
- **When neighbouring landmarks look more alike than the familiarity threshold, the arithmetic
  collapses.** This happens with narrow patches at familiarity 0.8, and in the 21-ring at 0.95.
  Every step size "returns" early (100%), and the prime ring loses its character (agreement with
  bookkeeping 0–21%).
- **Bigger rings are harder to tell apart:** neighbour similarity with narrow patches rises with
  ring size (0.60 for 4, 0.69 for 6, 0.77 for 8, 0.83 for 9, 0.81 for 16, 0.84 for 19, 0.87 for 21).
  A given resolution supports arithmetic only up to the ring size where neighbours become
  indistinguishable.

**Caveats:**
- When everything is distinguishable, reproducing the bookkeeping is expected; the informative part
  is how it fails.
- Failure is total, not selective: false recognitions come from neighbours (the most similar), not
  from symmetric positions. So a blurred medium did not produce a different factorisation; it lost
  arithmetic altogether.
- One ring per size, one seed.

## Partial landmarks (`partial_landmarks.py`)

**Setup:** lifted rings in which each void escapes up or down, chosen by the medium. The walker sees
the plane coarsely (neighbours look alike) but distinguishes the escape side.

**The pattern of sides:** not arranged. Lag-1 correlations range from −0.33 to +0.37 and the up
share from 0.25 to 0.67 across rings of 6, 8, 11, 17, 19 and 21. The medium does not alternate.

**Recognised returns are neither the full arithmetic nor the up/down pattern alone. Each is one of:**
- the full return;
- a near-return landing exactly one landmark away from the start, when that neighbour shares the
  start's side.

**The steps to land one place forward or back are the step's inverse around the ring, and n minus
it.** All match the observations:

| ring n | step k | observed | inverse, n − inverse |
|---|---|---|---|
| 21 | 2 | 10, 11 | 11, 10 |
| 21 | 4 | 5, 16 | 16, 5 |
| 21 | 5 | 4, 17 | 17, 4 |
| 17 | 3 | 6, 11 | 6, 11 |
| 19 | 7 | 8, 11 | 11, 8 |
| 8 | 3 | 3, 5 | 3, 5 |
| 11 | 4 | 3, 8 | 3, 8 |

- **Prime rings:** every step size has such near-returns.
- **Composite rings:** only step sizes sharing no factor with n have them. The rest return fully, and
  early, as before (21: steps of 3, 6, 9, … return at 7; steps of 7 and 14 return at 3).
- **Interpretation:** a partly blurred medium recognises landing one unit away. The time to do so
  is the step's inverse, which exists for every step only in prime rings.
- One run per ring.

## Blurring distinction: recognised returns follow record-closeness steps (`blur_euclid.py`)

**Setup:** on the medium's own rings (6, 8, 9, 16, 19, 21 landmarks), the familiarity threshold is
lowered from 0.999 to 0.3 in 40 steps, so more and more landmarks look like home. For every step size
and start, I record the first recognised return.

**Prediction:** it should be a record-closeness step, one where the walker lands closer to its start
than ever before. For k/n these are the steps Euclid's algorithm produces.

**Results:**

| ring | first returns that are record-closeness steps | chance |
|---|---|---|
| 6 | 96.5% | 33% |
| 8 | 96.0% | 32% |
| 9 | 95.0% | 28% |
| 16 | 94.6% | 18% |
| 19 | 95.3% | 19% |
| 21 | 92.7% | 14% |

**Why:** the medium's similarity between its landmarks falls almost monotonically with ring
distance. For the 21-ring it is 1.0, 0.865, 0.628, 0.438, 0.373, 0.345, 0.274, 0.195, 0.159, 0.155,
0.171. Given that, blurred recognition must hit record-closeness steps. The content is that the
medium's own landmarks carry their separation as similarity, so blurred recognition performs
Euclid's algorithm. The 3–7% misses come from places where the similarity is not monotone
(irregular landmarks).

## Forgetting as the blur (`forgetting_blur.py`)

**Setup:** the walker's carried image of the start is smoothed more with every step (blur width =
rate × steps, in cells). It compares at the resolution its memory still has, and recognises a return
at 95% similarity. Rings of 6–21 landmarks; forgetting rates 0–2.

**Results:**
- **Slow forgetting recognises only true returns** (100% true returns, 100% record steps). This holds
  up to a rate of 0.8–1.2 for small rings, but only up to 0.1 for the 19- and 21-rings. Larger rings
  need a more persistent memory to keep their true returns.
- **Faster forgetting settles for earlier, farther returns.** For the 19-ring at rate 2.0, it
  recognises home at step 12.7 instead of 19, on average 3.1 landmarks from the start, with only 19%
  true returns. The mean rung of the record ladder falls (19: 3.56 → 3.23; 21: 3.0 → 2.59).
- **Forgetting during the walk breaks Euclid's order.** The share of recognitions at record steps
  falls (19: 100% → 29%; 21: 100% → 55%). The walker accepts a return worse than one it had already
  passed, because by then it remembers less. A fixed blur, set before the walk, kept the record order
  (93–97%); a blur that grows as it travels does not.
- **Reading:** to keep succession coherent, memory must keep the record of its past comparisons even
  as the detail of the start fades.
