"""CLI for Tier 1.

Examples
  python run.py --b 2 --c -1 --init noise --steps 6000 --out out/turb
  python run.py --b 0 --c 0  --init noise --steps 6000 --out out/calm
  python run.py --b 2 --c -1 --init shear --steps 4000 --out out/shear --frames 100
"""
import argparse
import json
import os
import time

import numpy as np

import cgl
import viz


def run(args):
    os.makedirs(args.out, exist_ok=True)
    sim = cgl.CGL(N=args.N, b=args.b, c=args.c, dt=args.dt)
    if args.init == "noise":
        A0 = cgl.init_noise(args.N, args.noise, args.seed)
    else:
        A0 = cgl.init_shear(args.N, args.shear_m, seed=args.seed)
    sim.set_field(A0)

    tracker = cgl.EventTracker(args.N, R_track=args.r_track, R_pair=args.r_pair)
    ts = dict(t=[], N=[], Np=[], Nm=[], Q=[])
    max_int_err = 0.0
    max_absW = 0
    max_absQ = 0
    frames = []
    neps_snaps = []
    eps_list = [e for e in (1, 2, 4, 8, 16, 32, 64) if args.N % e == 0 and args.N // e >= 4]
    snap_every = max(args.steps // 2 // args.eps_snaps, 1)
    t0 = time.time()

    for n in range(args.steps + 1):
        if n > 0:
            sim.step()
        if n % args.every:
            continue
        W, raw = cgl.plaquette_winding(sim.A, return_raw=True)
        max_int_err = max(max_int_err, float(np.abs(raw - W).max()))
        max_absW = max(max_absW, int(np.abs(W).max()))
        Q = int(W.sum())
        max_absQ = max(max_absQ, abs(Q))
        ts["t"].append(sim.t); ts["Q"].append(Q)
        ts["Np"].append(int((W > 0).sum())); ts["Nm"].append(int((W < 0).sum()))
        ts["N"].append(ts["Np"][-1] + ts["Nm"][-1])
        # tracking only once the field has an amplitude (noise phase is meaningless)
        if sim.t >= args.track_from:
            tracker.update(sim.t, W)
        if n >= args.steps // 2 and (n - args.steps // 2) % snap_every == 0:
            neps_snaps.append(cgl.count_vs_resolution(sim.A, eps_list))
        if args.frames and n % args.frames == 0:
            p = os.path.join(args.out, f"frame_{n:06d}.png")
            viz.save_field(p, sim.A, W, f"b={args.b} c={args.c}  t={sim.t:.1f}  N={ts['N'][-1]}")
            frames.append(p)
        if n % max(args.steps // 10, 1) == 0:
            print(f"  step {n:6d}  t={sim.t:7.1f}  N={ts['N'][-1]:5d}  Q={Q:+d}  "
                  f"|A|max={np.abs(sim.A).max():.3f}  ({time.time()-t0:.1f}s)", flush=True)

    A = sim.A
    W = cgl.plaquette_winding(A)
    Neps_final = cgl.count_vs_resolution(A, eps_list)
    Neps = np.mean(neps_snaps, axis=0) if neps_snaps else np.array(Neps_final, float)
    core = cgl.core_diagnostics(A, W)
    zero_frac = cgl.subcell_zero_check(A, W)
    tot = tracker.totals

    # ---- success criteria --------------------------------------------------
    crit = {}
    crit["1_integer_windings"] = dict(
        max_deviation_from_integer=max_int_err, max_abs_winding=max_absW,
        passed=bool(max_int_err < 1e-9 and max_absW <= 1))
    crit["2_total_charge_zero"] = dict(max_abs_total_charge=max_absQ, passed=bool(max_absQ == 0))
    nev = tot["births"] + tot["deaths"]
    unp = tot["birth_unpaired"] + tot["death_unpaired"]
    crit["3_pair_events"] = dict(**tot, frac_paired=(1 - unp / nev) if nev else None,
                                 passed=bool(nev == 0 or unp / nev < 0.02))
    crit["4_core_r_zero_field_smooth"] = dict(
        **core, frac_cores_with_interior_zero=zero_frac,
        passed=bool(core["core_r_ratio"] < 0.35 and core["core_jump_ratio"] <= 1.0
                    and (zero_frac != zero_frac or zero_frac > 0.95)))
    crit["5_N_eps_monotone"] = dict(
        eps=eps_list, N_eps_mean=[round(float(x), 2) for x in Neps], n_snapshots=len(neps_snaps),
        N_eps_final_snapshot=Neps_final,
        passed=bool(all(np.diff(Neps) <= 0) and Neps[-1] < Neps[0]))
    # 5b: same test allowing for snapshot noise (2 standard errors of the mean)
    sem = (np.std(neps_snaps, axis=0) / np.sqrt(len(neps_snaps))) if len(neps_snaps) > 1 else np.zeros(len(Neps))
    tol = 2 * np.sqrt(sem[:-1]**2 + sem[1:]**2)
    crit["5b_N_eps_monotone_within_noise"] = dict(
        max_increase=float(np.max(np.diff(Neps))), tolerance_2sem=[round(float(x), 2) for x in tol],
        passed=bool(all(np.diff(Neps) <= tol) and Neps[-1] < Neps[0]))
    summary = dict(params=vars(args), final_t=sim.t, final_N=int(np.count_nonzero(W)),
                   criteria=crit, runtime_s=time.time() - t0)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    np.savez_compressed(os.path.join(args.out, "final_field.npz"), A=A, t=sim.t)
    np.savez_compressed(os.path.join(args.out, "timeseries.npz"), **{k: np.array(v) for k, v in ts.items()})
    title = f"b={args.b}, c={args.c} (1+bc={1+args.b*args.c:+g}), init={args.init}, t={sim.t:.0f}, N={summary['final_N']}"
    viz.save_summary(os.path.join(args.out, "summary.png"), A, W, ts, eps_list, Neps, title)
    pos, _ = cgl.defect_positions(W)
    if len(pos):
        viz.save_zoom(os.path.join(args.out, "core_zoom.png"), A, W)
    if frames and args.gif:
        try:
            from PIL import Image
            ims = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in frames]
            ims[0].save(os.path.join(args.out, "anim.gif"), save_all=True,
                        append_images=ims[1:], duration=80, loop=0)
        except Exception as e:  # pragma: no cover
            print("gif failed:", e)

    print("\nSuccess criteria:")
    for k, v in crit.items():
        print(f"  [{'PASS' if v['passed'] else 'FAIL'}] {k}: " +
              ", ".join(f"{kk}={vv:.4g}" if isinstance(vv, float) else f"{kk}={vv}"
                        for kk, vv in v.items() if kk != "passed"))
    return summary


def parse(argv=None):
    p = argparse.ArgumentParser(description="2-D complex Ginzburg-Landau: voids & winding")
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--b", type=float, default=2.0)
    p.add_argument("--c", type=float, default=-1.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--init", choices=["noise", "shear"], default="noise")
    p.add_argument("--noise", type=float, default=1e-2)
    p.add_argument("--shear-m", type=int, default=8, help="shear wavenumber index (q=2*pi*m/N)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=1, help="measure every k steps")
    p.add_argument("--track-from", type=float, default=20.0,
                   help="start birth/death tracking at this t (after amplitude saturates)")
    p.add_argument("--r-track", type=float, default=1.5)
    p.add_argument("--r-pair", type=float, default=4.0)
    p.add_argument("--frames", type=int, default=0, help="save a frame every k steps (0=off)")
    p.add_argument("--gif", action="store_true", help="assemble frames into anim.gif")
    p.add_argument("--eps-snaps", type=int, default=20,
                   help="number of late-time snapshots averaged for N(eps)")
    p.add_argument("--out", default="out/run")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
