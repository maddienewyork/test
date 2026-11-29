"""Power, probability of success and enrollment analyses for two Oculis trials.

    python analyses/oculis_trials.py                  # markdown report to stdout
    python analyses/oculis_trials.py --json out.json  # also chart data (used by the visual report)

PREDICT-1 (licaminlimab, TNFR1-genotype dry eye disease) and PIONEER-1
(privosegtor + methylprednisolone in acute optic neuritis).

Inputs come from public disclosures plus figures supplied by the user (Nov 2026).
Anything not disclosed is an ASSUMPTION, flagged inline. Edit and re-run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trialpower import (Binary, Continuous, EffectPrior, Phase2Evidence, TrialDesign, assurance,  # noqa: E402
                        pos_curve, power_grid, simulate_pos)
from trialpower.enrollment import EnrollmentPlan, simulate_enrollment  # noqa: E402

SEED = 2026
SIMS = 200_000


def pct(x):
    return f"{100 * x:.0f}%"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def r3(a):
    return [round(float(x), 4) for x in a]


# =============================================================================
# PREDICT-1 — licaminlimab, TNFR1-mediated dry eye disease
# =============================================================================
# Public: 176 randomized; ~2/3 carry the TNFR1 variant = primary population;
# primary = change in global ocular discomfort (0-100) to Day 29 vs vehicle.
# Phase 2 symptoms trial (user-supplied table, per-protocol, MMRM), Day 29:
#   licaminlimab -7.9 (SE 1.45, n=64) vs vehicle -3.6 (SE 1.49, n=60)
#   difference -4.3 (SE 2.08), p=0.041  -> implied SD of change ~11.6
P1_N_TOTAL = 176
P1_N_PRIMARY = round(176 * 2 / 3)               # ~117 TNFR1-variant patients
P1_RATIO = 1.0                                  # ASSUMPTION: 1:1
P1_ALPHA = 0.05                                 # ASSUMPTION: two-sided 5%
P1_DROPOUT = 0.05                               # ASSUMPTION
PH2_DIFF, PH2_SE, PH2_NT, PH2_NC = -4.3, 2.08, 64, 60
PH2_SD = PH2_SE / math.sqrt(1 / PH2_NT + 1 / PH2_NC)    # 11.6, model-adjusted SD of change in Phase 2
P1_SD = 20.0                                    # USER CHOICE: conservative Phase 3 SD (~raw Day 29 SD)
# Genotype subgroups (Donnenfeld et al. 2024, Phase 2 symptoms trial; post hoc, later retracted, tiny n):
# mean change in global ocular discomfort, (licaminlimab, n, vehicle, n).
GENO = {"CC": (-29.48, 4, -1.08, 8), "CT": (-0.09, 25, -4.05, 19), "TT": (-3.90, 14, -4.03, 16)}
# USER ASSUMPTION: the PREDICT-1 "TNFR1 genotype" population is CC. Natural CC prevalence is ~14%
# (12/86 genotyped), so the genotype screening phase enriches CC to ~2/3 of the 176 randomized.
GENO_SD = P1_SD                                 # SD for subgroup SEs (raw changes; conservative 20)


def _geno(k):
    d, nd, v, nv = GENO[k]
    return d - v, GENO_SD * math.sqrt(1 / nd + 1 / nv)


CC_D, CC_SE = _geno("CC")                       # -28.4 +/- 12.2


def cc_shrunk(tau, se_cc=CC_SE):
    """Bayesian subset analysis (Spiegelhalter, Dixon & Simon style) for the CC effect.

    CC effect = overall Phase 2 effect + CC-specific interaction delta, with a skeptical prior
    delta ~ N(0, tau^2) set before looking at the genotype table. The interaction is estimated as
    CC effect - overall effect; with SE_cc large (n=4 v 8) the data get weight tau^2 / (tau^2 + SE^2).
    Returns (posterior mean effect, posterior SD incl. uncertainty in the overall effect, data weight).
    """
    w = tau ** 2 / (tau ** 2 + se_cc ** 2)
    delta = w * (CC_D - PH2_DIFF)
    var_delta = 1 / (1 / tau ** 2 + 1 / se_cc ** 2)
    return PH2_DIFF + delta, math.sqrt(var_delta + PH2_SE ** 2), w


P1_TAU = 5.0      # ASSUMPTION: a priori, CC effect up to ~3x the overall effect is plausible (95% range)
P1_TAUS = [3.0, 5.0, 7.0, 10.0]


def predict1():
    ep = Continuous(sd=P1_SD, higher_is_better=False)
    d = TrialDesign(ep, P1_N_PRIMARY, P1_ALPHA, 2, P1_RATIO, P1_DROPOUT)
    m_, s_, _ = cc_shrunk(P1_TAU)
    prior = EffectPrior.normal(ep, m_, s_)
    res = simulate_pos(d, prior, None, 1, SIMS, SEED)
    data = {"sd": P1_SD, "ph2_sd": PH2_SD, "n": P1_N_PRIMARY, "mde80": d.mde(0.8), "mde90": d.mde(0.9),
            "critical": d.critical_effect(), "pos": res.pos, "pos_quad": res.pos_assurance,
            "p_benefit": res.prob_true_benefit, "ppv": res.ppv_benefit,
            "prior_mean": float(ep.from_benefit(prior.mean_benefit)), "prior_sd": prior.sd_benefit,
            "power_at_expected": d.power(float(ep.from_benefit(prior.mean_benefit)))}

    out = ["## PREDICT-1 (licaminlimab, TNFR1-genotype dry eye disease)", ""]
    out.append(f"Primary population ≈ **{P1_N_PRIMARY}** TNFR1 CC-genotype patients, 1:1, two-sided α={P1_ALPHA}, "
               f"{pct(P1_DROPOUT)} dropout. **SD of change = {P1_SD:.0f}** (conservative; Phase 2 model-adjusted SD was "
               f"{PH2_SD:.1f}, raw Day 29 SD ≈ 15–21). Phase 2 prior SEs are kept as observed.")
    out.append("")
    effs = [-4.0, -6.0, -8.0, -9.0, -10.0, -11.0, -12.0, -15.0, -20.0]
    rows = [[f"{e:+g}", pct(d.power(e)), d.sample_size(e, 0.8)["n_total"], d.sample_size(e, 0.9)["n_total"]]
            for e in effs]
    out.append(table(["True difference vs vehicle", f"Power at N={P1_N_PRIMARY}", "N for 80%", "N for 90%"], rows))
    out.append("")
    out.append(f"* **MDE** (80% / 90% power): **{d.mde(0.8):.1f}** / {d.mde(0.9):.1f} points.")
    out.append(f"* **Critical observed difference**: **{d.critical_effect():.1f}** points.")
    out.append("")

    sds = [11.6, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0]
    heff = [-4.0, -6.0, -8.0, -9.0, -10.0, -11.0, -12.0, -15.0]
    g = power_grid(d, None, ("effect", heff), ("sd", sds))
    data["heat"] = {"x": heff, "y": sds, "z": [r3(row) for row in g]}
    curve = np.linspace(0, -30, 121)
    data["power_curve"] = {"effect": r3(curve), "power": r3(d.power_curve_effect(curve))}

    out.append("### Probability of success")
    rows, data["scenarios"] = [], []

    def add(name, m, sd_, w):
        p = assurance(d, EffectPrior.normal(ep, m, sd_))
        rows.append([name, "–" if w is None else pct(w), f"{m:+.1f} ± {sd_:.1f}",
                     "–" if w is None else pct(1 - m / CC_D), pct(p)])
        data["scenarios"].append({"name": name, "data_weight": w, "expected": m, "expected_sd": sd_,
                                  "implied_haircut": None if w is None else 1 - m / CC_D, "pos": p})

    for tau in P1_TAUS:
        m, sd_, w = cc_shrunk(tau)
        add(f"Shrunk, τ={tau:g}" + (" (base)" if tau == P1_TAU else ""), m, sd_, w)
    add("Face value, 20% haircut", CC_D * 0.8, CC_SE, None)
    add("No genotype effect", PH2_DIFF, PH2_SE, None)
    out.append(f"Genotype table (drug − vehicle): CC {CC_D:+.1f} ± {CC_SE:.1f} (n=4 v 8), CT "
               f"{_geno('CT')[0]:+.1f}, TT {_geno('TT')[0]:+.1f}. Primary population assumed CC. The CC effect is "
               f"shrunk toward the overall Phase 2 effect ({PH2_DIFF:+.1f}) with a skeptical prior on the CC-specific "
               f"interaction, N(0, τ²); τ=5 means a CC effect up to ~3× the overall effect was plausible beforehand.")
    out.append("")
    out.append(table(["CC-effect model", "Weight on CC data", "Expected CC effect", "Implied haircut", "PoS"], rows))
    out.append("")
    out.append(f"Base case: **PoS {pct(res.pos)}** (quadrature {pct(res.pos_assurance)}); "
               f"P(true effect favours drug) {pct(res.prob_true_benefit)}; P(a win is real) {pct(res.ppv_benefit)}.")
    out.append("")
    sd_rows = [11.6, 15.0, 20.0]
    z = []
    for sd_ in sd_rows:
        ep_ = Continuous(sd=sd_, higher_is_better=False)
        d_ = TrialDesign(ep_, P1_N_PRIMARY, P1_ALPHA, 2, P1_RATIO, P1_DROPOUT)
        z.append([assurance(d_, EffectPrior.normal(ep_, *cc_shrunk(t)[:2])) for t in P1_TAUS])
    out.append("PoS by τ × Phase 3 SD (Phase 2 SEs at SD 20):")
    out.append("")
    out.append(table(["", *[f"τ={t:g}" for t in P1_TAUS]],
                     [[f"SD {sd_:g}"] + [pct(v) for v in row] for sd_, row in zip(sd_rows, z)]))
    data["sens"] = {"haircuts": P1_TAUS, "rows": sd_rows, "z": z}

    # distribution of true effect, split by success (for the chart)
    te, ok = res.true_effect, res.success
    bins = np.linspace(-30, 10, 81)
    hs, _ = np.histogram(te[ok], bins)
    hf, _ = np.histogram(te[~ok], bins)
    data["hist"] = {"edges": r3(bins), "success": r3(hs / len(te)), "failure": r3(hf / len(te)),
                    "null_mass": float((te == 0).mean()), "null_success": float(ok[te == 0].mean()) if (te == 0).any() else None}
    ns = np.unique(np.geomspace(40, 600, 30).round())
    data["pos_curve"] = pos_curve(d, prior, ns)
    return "\n".join(out), data


# =============================================================================
# PIONEER-1 — privosegtor + IV methylprednisolone, acute optic neuritis
# =============================================================================
# Public + user: ~210 pts, 2:1 privosegtor:placebo (both + methylprednisolone);
# primary = proportion gaining >=15 letters LCVA at Month 3; population ~2/3 MS,
# ~1/3 non-MS ON. First patient treated 23 Aug 2026; company expects 50% enrolled
# by YE2026 (seasonal peak fall-spring), completion 2027, data by YE2027.
# ACUITY Phase 2 (~33-36 pts): ~18-letter LCVA difference at M3, p=0.004.
P2_N = 210
P2_RATIO = 2.0
P2_ALPHA = 0.05                    # ASSUMPTION
P2_DROPOUT = 0.10                  # ASSUMPTION
# ACUITY 2.5% LCVA, MMRM LS mean change at Month 3 (mITT, company slide supplied by user):
#   privosegtor 3 mg/kg + steroid 48.1 (N=15) vs placebo + steroid 30.0 (N=14); difference ~18, p=0.004
ACUITY_DIFF = 48.1 - 30.0
ACUITY_SE = ACUITY_DIFF / stats.norm.isf(0.004 / 2)        # 6.3 letters (from p-value)
LCVA_SD = ACUITY_SE / math.sqrt(1 / 15 + 1 / 14)           # ~17 letters
PLACEBO_GAIN = 30.0                # ACUITY placebo + steroid mean gain at Month 3 (disclosed)
# Responder rates (>=15-letter gain) were not disclosed: they are derived assuming normally distributed
# changes (ASSUMPTION). With a 30-letter placebo gain most patients clear 15 letters, so the endpoint
# works near its ceiling and the normal tail drives the answer.
P2_HAIRCUT = 0.40                  # ASSUMPTION: very small Phase 2
MS_FRAC = 2 / 3


def responder_rate(mean_gain, sd=LCVA_SD, thr=15.0):
    return float(stats.norm.sf((thr - mean_gain) / sd))


def pioneer_prior(placebo_gain=PLACEBO_GAIN, haircut=P2_HAIRCUT, non_ms_effect=1.0,
                  non_ms_placebo_gain=None):
    """ACUITY mean-LCVA difference -> prior on the >=15-letter responder difference.

    The population is a mix: MS-ON (2/3) and non-MS ON (1/3).
    non_ms_effect: fraction of the MS-ON drug effect (in letters) seen in non-MS ON.
    non_ms_placebo_gain: mean LCVA gain on steroid alone in non-MS ON (default: same as MS).
    Returns (overall placebo responder rate, prior on the overall responder difference).
    """
    g_non = placebo_gain if non_ms_placebo_gain is None else non_ms_placebo_gain
    rng = np.random.default_rng(SEED)
    delta = ACUITY_DIFF * (1 - haircut) + ACUITY_SE * rng.standard_normal(400_000)
    pc_ms, pc_non = responder_rate(placebo_gain), responder_rate(g_non)
    rd_ms = stats.norm.sf((15 - placebo_gain - delta) / LCVA_SD) - pc_ms
    rd_non = stats.norm.sf((15 - g_non - delta * non_ms_effect) / LCVA_SD) - pc_non
    rd = MS_FRAC * rd_ms + (1 - MS_FRAC) * rd_non
    pc = MS_FRAC * pc_ms + (1 - MS_FRAC) * pc_non
    return pc, EffectPrior(float(rd.mean()), float(rd.std()))


# ACUITY 3 mg/kg vs placebo, adjusted LCVA difference at Month 3 by MS status (user-supplied):
ACUITY_SUB = {"MS": (15.37, 0.049), "non-MS": (24.22, 0.045)}
SUB_SE = {k: v[0] / stats.norm.isf(v[1] / 2) for k, v in ACUITY_SUB.items()}   # MS 7.8, non-MS 12.1
P2_TAU = None     # USER CHOICE: take ACUITY's MS < non-MS split as observed (no pooling)
P2_TAUS = [0.0, 5.0, 10.0, None]   # None = no pooling (take each subgroup's estimate at face value)


def subgroup_effects(tau, n=400_000, rng_seed=SEED):
    """Joint posterior draws of the MS and non-MS LCVA effects (letters), before any haircut.

    Normal hierarchical model: y_g ~ N(theta_g, SE_g^2), theta_g ~ N(mu, tau^2), flat prior on mu.
    tau=0 forces equal effects; tau=None treats each subgroup separately.
    """
    rng = np.random.default_rng(rng_seed)
    y = {k: v[0] for k, v in ACUITY_SUB.items()}
    if tau is None:
        return {k: y[k] + SUB_SE[k] * rng.standard_normal(n) for k in y}
    w = {k: 1 / (SUB_SE[k] ** 2 + tau ** 2) for k in y}
    mu_hat = sum(w[k] * y[k] for k in y) / sum(w.values())
    mu = mu_hat + rng.standard_normal(n) / math.sqrt(sum(w.values()))
    out = {}
    for k in y:
        if tau == 0:
            out[k] = mu
        else:
            b = tau ** 2 / (tau ** 2 + SUB_SE[k] ** 2)
            out[k] = mu + b * (y[k] - mu) + math.sqrt(1 / (1 / tau ** 2 + 1 / SUB_SE[k] ** 2)) * rng.standard_normal(n)
    return out


def pioneer_prior_sub(tau=P2_TAU, haircut=P2_HAIRCUT, placebo_gain=PLACEBO_GAIN, non_ms_placebo_gain=None,
                      ms_scale=1.0):
    """Prior on the overall >=15-letter responder difference from the ACUITY subgroup effects.

    ms_scale: stress test, multiplies the MS-ON effect (2/3 of patients) after the haircut.
    """
    g_non = placebo_gain if non_ms_placebo_gain is None else non_ms_placebo_gain
    # haircut shifts each subgroup's mean down; it does not shrink the uncertainty
    th = {k: v - haircut * float(v.mean()) for k, v in subgroup_effects(tau).items()}
    th["MS"] = th["MS"] * ms_scale
    pc_ms, pc_non = responder_rate(placebo_gain), responder_rate(g_non)
    rd_ms = stats.norm.sf((15 - placebo_gain - th["MS"]) / LCVA_SD) - pc_ms
    rd_non = stats.norm.sf((15 - g_non - th["non-MS"]) / LCVA_SD) - pc_non
    rd = MS_FRAC * rd_ms + (1 - MS_FRAC) * rd_non
    pc = MS_FRAC * pc_ms + (1 - MS_FRAC) * pc_non
    means = {k: float(v.mean()) for k, v in th.items()}
    return pc, EffectPrior(float(rd.mean()), float(rd.std())), means


def pioneer1():
    pc, prior, sub_means = pioneer_prior_sub()
    ep = Binary(p_control=pc)
    d = TrialDesign(ep, P2_N, P2_ALPHA, 2, P2_RATIO, P2_DROPOUT)
    d11 = TrialDesign(ep, P2_N, P2_ALPHA, 2, 1.0, P2_DROPOUT)
    res = simulate_pos(d, prior, None, 1, SIMS, SEED)
    data = {"pc": pc, "sd": LCVA_SD, "se": ACUITY_SE, "mde80": d.mde(0.8), "mde90": d.mde(0.9),
            "power_at_expected": d.power(prior.mean_benefit), "n": P2_N, "ratio": P2_RATIO,
            "mde80_11": d11.mde(0.8), "critical": d.critical_effect(), "pos": res.pos, "pos_quad": res.pos_assurance,
            "p_benefit": res.prob_true_benefit, "ppv": res.ppv_benefit, "prior_mean": prior.mean_benefit,
            "prior_sd": prior.sd_benefit}

    out = ["## PIONEER-1 (privosegtor, acute optic neuritis)", ""]
    out.append(f"N={P2_N}, **2:1** (≈140 privosegtor / 70 placebo), two-sided α={P2_ALPHA}, {pct(P2_DROPOUT)} dropout. "
               f"ACUITY (15 v 14 pts): placebo + steroid gained {PLACEBO_GAIN:g} letters, privosegtor 48.1; difference "
               f"{ACUITY_DIFF:.1f} (p=0.004) → SE ≈ {ACUITY_SE:.1f}, SD of change ≈ {LCVA_SD:.0f} letters. Responder rates "
               f"not disclosed; assuming normal changes, placebo ≥15-letter rate ≈ **{pct(pc)}**.")
    out.append("")
    rows = []
    for pt in (0.86, 0.88, 0.90, 0.92, 0.94, 0.96):
        e = pt - pc
        rows.append([pct(pt), f"{100 * e:+.0f} pts", pct(d.power(e)), pct(d11.power(e)),
                     d.sample_size(e, 0.8)["n_total"]])
    out.append(table(["Drug responder rate", "Difference", "Power 2:1", "Power if 1:1", "N for 80% (2:1)"], rows))
    out.append("")
    out.append(f"* **MDE** (80% / 90%): **{100 * d.mde(0.8):+.1f}** / {100 * d.mde(0.9):+.1f} percentage points "
               f"(1:1 would be {100 * d11.mde(0.8):+.1f}).")
    out.append(f"* **Critical observed difference**: **{100 * d.critical_effect():+.1f}** points.")
    out.append("")
    pts = [0.80, 0.84, 0.88, 0.92, 0.95, 0.98]
    pcs = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    g = power_grid(d, None, ("treat_outcome", pts), ("control_outcome", pcs))
    data["heat"] = {"x": pts, "y": pcs, "z": [r3(row) for row in g]}

    out.append("### Probability of success")
    out.append(f"ACUITY subgroups (Month 3): MS +15.4 (SE {SUB_SE['MS']:.1f}), non-MS +24.2 (SE {SUB_SE['non-MS']:.1f}); "
               f"difference p≈0.54. Base case takes the split as observed (MS smaller), then a "
               f"{pct(P2_HAIRCUT)} haircut → MS {sub_means['MS']:+.1f}, non-MS {sub_means['non-MS']:+.1f} letters → "
               f"expected responder difference **{100 * prior.mean_benefit:+.0f} points** (prior SD "
               f"{100 * prior.sd_benefit:.0f}).")
    out.append("")
    rows, data["sub"] = [], []
    for tau in P2_TAUS:
        pc_, pr, mm = pioneer_prior_sub(tau=tau)
        dd = TrialDesign(Binary(p_control=pc_), P2_N, P2_ALPHA, 2, P2_RATIO, P2_DROPOUT)
        p = assurance(dd, pr)
        lab = ("Equal effects (τ=0)" if tau == 0 else "As observed: MS smaller" if tau is None
               else f"Partial pooling, τ={tau:g}") + (" (base)" if tau == P2_TAU else "")
        rows.append([lab, f"{mm['MS']:+.1f}", f"{mm['non-MS']:+.1f}", f"{100 * pr.mean_benefit:+.0f} pts", pct(p)])
        data["sub"].append({"model": lab, "ms_effect": mm["MS"], "non_ms_effect": mm["non-MS"],
                            "responder_diff": pr.mean_benefit, "pos": p})
    out.append(table(["Subgroup model", "MS effect (letters)", "Non-MS effect", "Expected overall difference", "PoS"],
                     rows))
    out.append("")
    out.append(f"Base case: **PoS {pct(res.pos)}** (quadrature {pct(res.pos_assurance)}); P(true effect favours drug) "
               f"{pct(res.prob_true_benefit)}; P(a win is real) {pct(res.ppv_benefit)}.")
    out.append("")
    hcs, fs = [0.2, 0.4, 0.6], [1.0, 0.75, 0.5, 0.25]
    z = []
    for f in fs:
        row = []
        for h in hcs:
            pc_, pr, _ = pioneer_prior_sub(haircut=h, ms_scale=f)
            row.append(assurance(TrialDesign(Binary(p_control=pc_), P2_N, P2_ALPHA, 2, P2_RATIO, P2_DROPOUT), pr))
        z.append(row)
    data["sens"] = {"haircuts": hcs, "rows": fs, "z": z}
    gains = [20.0, 25.0, 30.0, 35.0]
    zg = []
    for g_ in gains:
        row = []
        for h in hcs:
            pc_, pr, _ = pioneer_prior_sub(haircut=h, placebo_gain=g_)
            row.append(assurance(TrialDesign(Binary(p_control=pc_), P2_N, P2_ALPHA, 2, P2_RATIO, P2_DROPOUT), pr))
        zg.append(row)
    data["placebo_sens"] = {"haircuts": hcs, "rows": gains, "pc": [responder_rate(g_) for g_ in gains], "z": zg}
    out.append("PoS by placebo + steroid mean gain (ACUITY: 30) × haircut — near the ceiling this matters:")
    out.append("")
    out.append(table(["", *[f"haircut {pct(h)}" for h in hcs]],
                     [[f"placebo gain {g_:g} (responders {pct(responder_rate(g_))})"] + [pct(v) for v in row]
                      for g_, row in zip(gains, zg)]))
    out.append("")
    out.append("Stress test (haircut × MS-ON effect as a share of what ACUITY's MS subgroup showed; non-MS as observed):")
    out.append("")
    out.append(table(["", *[f"haircut {pct(h)}" for h in hcs]],
                     [[f"MS effect {pct(f)}"] + [pct(v) for v in row] for f, row in zip(fs, z)]))
    te, ok = res.true_effect, res.success
    bins = np.linspace(-0.1, 0.3, 81)
    hs, _ = np.histogram(te[ok], bins)
    hf, _ = np.histogram(te[~ok], bins)
    data["hist"] = {"edges": r3(bins), "success": r3(hs / len(te)), "failure": r3(hf / len(te)),
                    "null_mass": float((te == 0).mean()), "null_success": float(ok[te == 0].mean()) if (te == 0).any() else None}
    return "\n".join(out), data


# ---- PIONEER-1 enrollment ----------------------------------------------------
FPI = date(2026, 8, 23)                       # first patient treated (public)
YE26 = date(2026, 12, 31)
E_TARGET = P2_N
E_GUIDE = 105                                 # company: ~50% enrolled by YE2026
E_SITES = 60                                  # ASSUMPTION
E_ACTIVATION = (0.0, 4.0)                     # ASSUMPTION: sites open Aug-Dec 2026
E_RAMP = 1.0                                  # ASSUMPTION
E_SITE_CV = 1.0                               # ASSUMPTION
E_RATE_CV = 0.35                              # ASSUMPTION: uncertainty around guidance pace
E_SEASON = 0.35                               # ASSUMPTION: ±35%, peak mid-January, trough mid-July
DEADLINES = {"LPI by 30 Jun 2027": date(2027, 6, 30), "LPI by 31 Aug 2027": date(2027, 8, 31)}


def m_of(d_):
    return (d_ - FPI).days / 30.4375


def d_of(m):
    return (FPI + timedelta(days=float(m) * 30.4375)).isoformat() if np.isfinite(m) else None


def _month_shares(completion):
    months = [d_of(m)[:7] if np.isfinite(m) else "later" for m in completion]
    keys, counts = np.unique(months, return_counts=True)
    return {k: float(c) / len(months) for k, c in zip(keys, counts)}


def pioneer1_enrollment():
    base = EnrollmentPlan(E_TARGET, E_SITES, 1.0, *E_ACTIVATION, E_RAMP, E_SITE_CV, E_RATE_CV,
                          seasonal_amplitude=E_SEASON, seasonal_peak=1.5, calendar_start=8 + 23 / 31)
    t_ye = m_of(YE26)
    guide_rate = E_GUIDE / float(base.site_months(t_ye)[0])  # rate that puts the plan exactly on guidance
    out = ["### PIONEER-1 enrollment forecast", ""]
    out.append(f"Month 0 = first patient treated (23 Aug 2026). {E_SITES} sites opening Aug–Dec 2026, "
               f"{E_RAMP:g}-month ramp-up, seasonality ±{pct(E_SEASON)} (peak mid-Jan, trough mid-Jul), "
               f"site CV {E_SITE_CV}, rate uncertainty CV {E_RATE_CV}. Guidance pace (105 by 31 Dec 2026) implies "
               f"**{guide_rate:.2f} patients/site/month** at full speed (seasonally adjusted).")
    out.append("")
    data = {"guide_rate": guide_rate, "fpi": FPI.isoformat(), "scenarios": [], "deadlines":
            {k: v.isoformat() for k, v in DEADLINES.items()}, "guide": {"date": YE26.isoformat(), "n": E_GUIDE}}
    rows = []
    for lab, mult in (("On guidance", 1.0), ("75% of guidance pace", 0.75), ("50% of guidance pace", 0.5)):
        plan = EnrollmentPlan(**{**base.__dict__, "rate_per_site": guide_rate * mult})
        r = simulate_enrollment(plan, 3000, SEED)
        s = r.summary()
        at_ye = float(np.interp(t_ye, r.grid, r.enroll_q[0.5]))
        row = [lab, f"{at_ye:.0f}", d_of(s["lpi_p50"]), f"{d_of(s['lpi_p10'])} – {d_of(s['lpi_p90'])}"]
        row += [pct(r.prob_complete_by(m_of(v))) for v in DEADLINES.values()]
        rows.append(row)
        keep = r.grid <= min(r.grid[-1], np.quantile(r.completion[np.isfinite(r.completion)], 0.99) * 1.05)
        data["scenarios"].append({
            "label": lab, "rate": guide_rate * mult, "at_ye_p50": at_ye, "lpi": {k: d_of(s[f"lpi_{k}"]) for k in
                                                                                 ("p10", "p50", "p90")},
            "p_deadline": {k: r.prob_complete_by(m_of(v)) for k, v in DEADLINES.items()},
            "dates": [d_of(m) for m in r.grid[keep][::3]],
            **{q: r3(r.enroll_q[v][keep][::3]) for q, v in (("p10", .1), ("p25", .25), ("p50", .5), ("p75", .75),
                                                             ("p90", .9))},
            "lpi_months": _month_shares(r.completion),
        })
    out.append(table(["Scenario", "Enrolled by YE26 (median)", "LPI (median)", "LPI 80% interval",
                      *DEADLINES.keys()], rows))
    out.append("")
    # re-forecast from the YE26 actual
    out.append("**Re-forecast once the YE2026 count is known** (rate updated from the actual count):")
    out.append("")
    rows, data["reforecast"] = [], []
    for n_ye in (105, 85, 65, 45):
        plan = EnrollmentPlan(**{**base.__dict__, "rate_per_site": guide_rate})
        r = simulate_enrollment(plan, 3000, SEED, elapsed=t_ye, enrolled=n_ye)
        s = r.summary()
        p = {k: r.prob_complete_by(m_of(v)) for k, v in DEADLINES.items()}
        rows.append([n_ye, d_of(s["lpi_p50"]), f"{d_of(s['lpi_p10'])} – {d_of(s['lpi_p90'])}", *map(pct, p.values())])
        data["reforecast"].append({"n": n_ye, "lpi": {k: d_of(s[f"lpi_{k}"]) for k in ("p10", "p50", "p90")},
                                   "p_deadline": p})
    out.append(table(["Randomized by 31 Dec 2026", "LPI (median)", "LPI 80% interval", *DEADLINES.keys()], rows))
    return "\n".join(out), data


def dashboard_tables(d1, d2, d3):
    """Flat tables (one list of row objects each) for the visual report."""
    T = {}
    T["p1_summary"] = [{k: d1[k] for k in ("n", "sd", "ph2_sd", "mde80", "mde90", "critical", "pos", "pos_quad", "p_benefit",
                                            "ppv", "prior_mean", "power_at_expected")}
                       | {"null_share": d1["hist"]["null_mass"], "tau": P1_TAU, "cc_diff": CC_D, "cc_se": CC_SE,
                          "data_weight": cc_shrunk(P1_TAU)[2], "implied_haircut": 1 - cc_shrunk(P1_TAU)[0] / CC_D,
                          "n_randomized": P1_N_TOTAL, "ph2_diff": PH2_DIFF, "ph2_se": PH2_SE}]
    T["p1_power"] = [{"effect": e, "power": p} for e, p in zip(d1["power_curve"]["effect"], d1["power_curve"]["power"])]
    T["p1_heat"] = [{"effect": x, "sd": y, "power": d1["heat"]["z"][i][j]}
                    for i, y in enumerate(d1["heat"]["y"]) for j, x in enumerate(d1["heat"]["x"])]
    T["p1_scen"] = [{"scenario": s_["name"], "data_weight": s_["data_weight"], "expected_effect": s_["expected"],
                     "expected_sd": s_["expected_sd"], "implied_haircut": s_["implied_haircut"], "pos": s_["pos"]}
                    for s_ in d1["scenarios"]]
    T["p1_sens"] = [{"tau": h, "sd": n, "pos": d1["sens"]["z"][i][j]}
                    for i, n in enumerate(d1["sens"]["rows"]) for j, h in enumerate(d1["sens"]["haircuts"])]
    for key, d in (("p1_hist", d1), ("p2_hist", d2)):
        e = d["hist"]["edges"]
        T[key] = [{"from": e[i], "to": e[i + 1], "outcome": o, "share": d["hist"][o.lower()][i]}
                  for i in range(len(e) - 1) for o in ("Success", "Failure")]
    T["p2_summary"] = [{k: d2[k] for k in ("n", "ratio", "pc", "sd", "se", "mde80", "mde90", "mde80_11", "critical",
                                            "pos", "pos_quad", "p_benefit", "ppv", "prior_mean", "power_at_expected")}
                       | {"null_share": d2["hist"]["null_mass"], "haircut": P2_HAIRCUT,
                          "placebo_gain": PLACEBO_GAIN}]
    T["p2_heat"] = [{"drug": x, "placebo": y, "power": d2["heat"]["z"][i][j]}
                    for i, y in enumerate(d2["heat"]["y"]) for j, x in enumerate(d2["heat"]["x"])]
    T["p2_sub"] = d2["sub"]
    ps = d2["placebo_sens"]
    T["p2_placebo"] = [{"haircut": h, "placebo_gain": g_, "placebo_rate": ps["pc"][i], "pos": ps["z"][i][j]}
                       for i, g_ in enumerate(ps["rows"]) for j, h in enumerate(ps["haircuts"])]
    T["p2_sens"] = [{"haircut": h, "ms_effect_share": p, "pos": d2["sens"]["z"][i][j]}
                    for i, p in enumerate(d2["sens"]["rows"]) for j, h in enumerate(d2["sens"]["haircuts"])]
    dl = list(DEADLINES)
    T["en_summary"] = [{"scenario": s_["label"], "rate": s_["rate"], "enrolled_ye26_p50": s_["at_ye_p50"],
                        "lpi_p10": s_["lpi"]["p10"], "lpi_p50": s_["lpi"]["p50"], "lpi_p90": s_["lpi"]["p90"],
                        "p_by_jun27": s_["p_deadline"][dl[0]], "p_by_aug27": s_["p_deadline"][dl[1]]}
                       for s_ in d3["scenarios"]]
    T["en_curve"] = [{"scenario": s_["label"], "date": dt, **{q: s_[q][i] for q in ("p10", "p25", "p50", "p75", "p90")}}
                     for s_ in d3["scenarios"] for i, dt in enumerate(s_["dates"])]
    T["en_lpi"] = [{"scenario": s_["label"], "month": m, "share": v}
                   for s_ in d3["scenarios"] for m, v in sorted(s_["lpi_months"].items())]
    T["en_refc"] = [{"enrolled_ye26": r_["n"], "lpi_p10": r_["lpi"]["p10"], "lpi_p50": r_["lpi"]["p50"],
                     "lpi_p90": r_["lpi"]["p90"], "p_by_jun27": r_["p_deadline"][dl[0]],
                     "p_by_aug27": r_["p_deadline"][dl[1]]} for r_ in d3["reforecast"]]
    T["en_settings"] = [{"first_patient": FPI.isoformat(), "target": E_TARGET, "guidance_n": E_GUIDE,
                         "guidance_date": YE26.isoformat(), "guidance_rate": d3["guide_rate"], "sites": E_SITES,
                         "seasonal_swing": E_SEASON, "deadline_jun": DEADLINES[dl[0]].isoformat(),
                         "deadline_aug": DEADLINES[dl[1]].isoformat()}]
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write chart data to this file")
    ap.add_argument("--dash", help="write the visual report's data file ({tables, meta}) here")
    args = ap.parse_args()
    t1, d1 = predict1()
    t2, d2 = pioneer1()
    t3, d3 = pioneer1_enrollment()
    print("# Oculis trial analyses: PREDICT-1 and PIONEER-1\n")
    print("_Generated by `analyses/oculis_trials.py`. Inputs marked ASSUMPTION in the script are not public; "
          "treat outputs as scenario analysis, not predictions._\n")
    print(t1, t2, t3, sep="\n\n")
    if args.json:
        Path(args.json).write_text(json.dumps({"predict1": d1, "pioneer1": d2, "enrollment": d3}))
    if args.dash:
        here = Path(__file__).resolve()
        meta = [{"label": here.name, "value": here.read_text(), "type": "code", "lang": "python"},
                {"label": "Engine", "value": "trialpower package (github.com/maddienewyork/test): power, PoS by "
                                             "Monte Carlo + quadrature, Poisson-gamma enrollment simulation"},
                {"label": "Inputs", "value": "Public Oculis disclosures (Nov 2026), user-supplied Phase 2 table and "
                                             "PIONEER-1 guidance; non-public values are ASSUMPTIONs in the code"},
                {"label": "Run", "value": f"seed {SEED}, {SIMS:,} PoS simulations, 3,000 enrollment simulations"}]
        Path(args.dash).write_text(json.dumps({"tables": dashboard_tables(d1, d2, d3), "meta": meta}))
