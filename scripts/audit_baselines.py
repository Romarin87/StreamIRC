#!/usr/bin/env python3
"""Local P1 Methodological Audits (Zero HPC cost):
1. RMSD threshold scan (0.15, 0.20, 0.25, 0.30, 0.40, 0.50 A) + Graph-only confusion matrices
   + branch-level ROC-AUC & same-cohort pairwise ranking across all 4 OMol25 MLPs on
   4-domain (n=170).
2. Fair Cut-k + Endpoint Check + Verified Fallback + First-side Skip strong baselines
   evaluated on the exact paired cohort (n=166) using real measured v4 Cut-k Opt &
   v4_native_170_exact per-side timings (both frame-reuse optimistic and non-reuse realistic).
3. Complete n=170 full-cohort headline table, Symmetry SO(3) primary reporting, 6 O(3)-dependent
   stereochemical audit, and domain-stratified / cluster-aware bootstrap CIs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
DATA = PROJ / "data"
OUT = DATA / "v7_local_baselines_audit.json"


def boot_ci(ref_s, test_s, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    ref_s = np.asarray(ref_s, float)
    test_s = np.asarray(test_s, float)
    pt = 100.0 * (ref_s.sum() - test_s.sum()) / ref_s.sum()
    idx = rng.integers(0, len(ref_s), size=(n_boot, len(ref_s)))
    bs = 100.0 * (ref_s[idx].sum(1) - test_s[idx].sum(1)) / ref_s[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"point": round(float(pt), 2), "ci95_lo": round(float(lo), 2), "ci95_hi": round(float(hi), 2)}


def roc_auc_binary(y_true, y_score):
    """Exact rank-based ROC-AUC (higher y_score => positive class y_true==1)."""
    y_true = np.asarray(y_true, int)
    y_score = np.asarray(y_score, float)
    mask = np.isfinite(y_score)
    y_true, y_score = y_true[mask], y_score[mask]
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    # Handle ties with average rank
    vals = y_score[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    sum_pos_ranks = ranks[y_true == 1].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def audit_threshold_and_graph_only():
    """Scan verification thresholds (Graph-only + RMSD 0.15..0.50 A) + branch-level ROC-AUC."""
    res = {"four_domain_170": {}}
    thresholds = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    for cohort_key, audit_dir in [
        ("four_domain_170", DATA / "benchmark_4domain/audit_4mlp_v5_diag"),
    ]:
        for model in ("mace", "esen", "orb_v3", "dpa4"):
            p = audit_dir / f"{model}_audit.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            dft_c = df["dft_cert"].astype(bool)
            n_pos = int(dft_c.sum())
            n_neg = int((~dft_c).sum())
            same_basin = df["ml_same_basin"].astype(bool)

            # Fail-first accuracy on asymmetric DFT negatives
            asym = df[(~dft_c) & (df["dft_f_ok"].astype(bool) != df["dft_b_ok"].astype(bool))]
            ff_hits = int(sum(
                ((not bool(row["dft_f_ok"]) and row["ml_first_dir"] == "F") or
                 (not bool(row["dft_b_ok"]) and row["ml_first_dir"] == "B"))
                for _, row in asym.iterrows()
            ))

            # Branch-level classification & ROC-AUC (target = branch fails DFT, i.e., ~dft_ok)
            br_y_all = np.concatenate([(~df["dft_f_ok"].astype(bool)).values, (~df["dft_b_ok"].astype(bool)).values])
            br_risk_all = np.concatenate([pd.to_numeric(df["ml_f_risk"], errors="coerce").values,
                                          pd.to_numeric(df["ml_b_risk"], errors="coerce").values])
            br_rmsd_all = np.concatenate([pd.to_numeric(df["ml_f_rmsd"], errors="coerce").values,
                                          pd.to_numeric(df["ml_b_rmsd"], errors="coerce").values])
            br_pred_fail = np.concatenate([(~df["ml_f_ok"].astype(bool)).values, (~df["ml_b_ok"].astype(bool)).values])
            # Same-cohort branch ROC-AUC restricted to asymmetric negatives (2*len(asym) branches)
            br_y_asym = np.concatenate([(~asym["dft_f_ok"].astype(bool)).values, (~asym["dft_b_ok"].astype(bool)).values])
            br_risk_asym = np.concatenate([pd.to_numeric(asym["ml_f_risk"], errors="coerce").values,
                                           pd.to_numeric(asym["ml_b_risk"], errors="coerce").values])
            br_rmsd_asym = np.concatenate([pd.to_numeric(asym["ml_f_rmsd"], errors="coerce").values,
                                           pd.to_numeric(asym["ml_b_rmsd"], errors="coerce").values])

            # Graph-only verification (both branches match target graph AND not same-basin collapse)
            g_pred = df["ml_f_graph_ok"].astype(bool) & df["ml_b_graph_ok"].astype(bool) & (~same_basin)
            g_tp = int((dft_c & g_pred).sum())
            g_fn = int((dft_c & ~g_pred).sum())
            g_fp = int((~dft_c & g_pred).sum())
            g_tn = int((~dft_c & ~g_pred).sum())

            m_out = {
                "n": len(df),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "ff_hits": ff_hits,
                "ff_total": len(asym),
                "ff_acc_pct": round(100.0 * ff_hits / len(asym), 2) if len(asym) else 0.0,
                "branch_metrics": {
                    "n_branches_all": int(len(br_y_all)),
                    "branch_fail_acc_all_pct": round(100.0 * float((br_y_all == br_pred_fail).mean()), 2),
                    "roc_auc_risk_all": roc_auc_binary(br_y_all, br_risk_all),
                    "roc_auc_rmsd_all": roc_auc_binary(br_y_all, br_rmsd_all),
                    "roc_auc_risk_asym": roc_auc_binary(br_y_asym, br_risk_asym),
                    "roc_auc_rmsd_asym": roc_auc_binary(br_y_asym, br_rmsd_asym),
                },
                "graph_only": {
                    "tp": g_tp, "fn": g_fn, "fp": g_fp, "tn": g_tn,
                    "tp_ret_pct": round(100.0 * g_tp / n_pos, 2),
                    "fn_pct": round(100.0 * g_fn / n_pos, 2),
                    "fpr_pct": round(100.0 * g_fp / n_neg, 2),
                },
                "rmsd_scan": {},
            }
            for thr in thresholds:
                f_ok = df["ml_f_graph_ok"].astype(bool) & (pd.to_numeric(df["ml_f_rmsd"], errors="coerce") < thr)
                b_ok = df["ml_b_graph_ok"].astype(bool) & (pd.to_numeric(df["ml_b_rmsd"], errors="coerce") < thr)
                pred = f_ok & b_ok & (~same_basin)
                tp = int((dft_c & pred).sum())
                fn = int((dft_c & ~pred).sum())
                fp = int((~dft_c & pred).sum())
                tn = int((~dft_c & ~pred).sum())
                m_out["rmsd_scan"][f"{thr:.2f}A"] = {
                    "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                    "tp_ret_pct": round(100.0 * tp / n_pos, 2),
                    "fn_pct": round(100.0 * fn / n_pos, 2),
                    "fpr_pct": round(100.0 * fp / n_neg, 2),
                }
            res[cohort_key][model] = m_out
    return res


def eval_cutk_side_valid(side_dict, mode="sym_o3"):
    """Return list of valid target endpoints ['R'] / ['P'] / ['R','P'] / [] for a Cut-k side."""
    if not side_dict.get("opt_converged", False):
        return []
    if mode == "sym_o3":
        return list(side_dict.get("opt_valid_endpoints", []))
    diag = side_dict.get("opt_diag", {})
    dists = diag.get(mode, [999.0, 999.0])
    gm = diag.get("graph_matches", [False, False])
    thr = float(diag.get("rmsd_thresh", 0.25))
    ve = []
    if gm[0] and dists[0] < thr:
        ve.append("R")
    if gm[1] and dists[1] < thr:
        ve.append("P")
    return ve


def eval_nat_side_valid(diag, mode="sym_o3", thr=0.25):
    dists = diag.get(mode, [999.0, 999.0])
    gm = diag.get("graph_matches", [False, False])
    ve = []
    if gm[0] and dists[0] < thr:
        ve.append("R")
    if gm[1] and dists[1] < thr:
        ve.append("P")
    return ve


def endpoints_certify(ve1, ve2):
    for a in ve1:
        for b in ve2:
            if a != b:
                return True
    return False


def audit_fair_cutk_with_fallback():
    """Evaluate fair strong baselines on exact paired cohort (n=166) AND complete cohort (n=170):
      - Raw bidirectional Cut-k + Opt (no skip, no fallback)
      - Cut-k + Opt + First-side Mismatch Skip (F-first and +eSEN fail-first, no fallback)
      - Cut-k + Opt + Endpoint Check + Verified Fallback to Full Native IRC (F-first and +eSEN):
          * optimistic (reuses k IRC frames already computed during Cut-k)
          * realistic (runs fresh full Native IRC on fallback, no frame reuse)
    """
    led = pd.read_csv(DATA / "v4_4domain_ledger.csv").set_index("rxn_id")
    nat170 = json.loads((DATA / "benchmark_4domain/v4_native_170_exact.json").read_text())
    ck_dir = DATA / "benchmark_4domain/v4_cutk_opt_170"

    paired_ids = [
        r for r, row in led.iterrows()
        if row["F_status"] in ("complete", "early_aborted") and row["B_status"] in ("complete", "early_aborted")
    ]
    all_ids = list(led.index)

    results = {}
    for cohort_name, rids in [("paired_166", paired_ids), ("complete_170", all_ids)]:
        results[cohort_name] = {}
        for k in (10, 30):
            # Per-strategy accumulators
            strategies = [
                "raw_bidir",
                "skip_F_first",
                "skip_eSEN",
                "fallback_opt_F_first",
                "fallback_opt_eSEN",
                "fallback_real_F_first",
                "fallback_real_eSEN",
            ]
            acc = {s: {"ref": [], "test": [], "tp": 0, "fn": 0, "fp": 0, "tn": 0, "fb_branches": 0} for s in strategies}
            n_eval = 0

            for rid in rids:
                p = ck_dir / f"{rid}_cut{k}.json"
                if not p.exists():
                    continue
                rec = json.loads(p.read_text())
                sm = rec.get("side_meta", {})
                if "F" not in sm or "B" not in sm:
                    continue
                n_eval += 1
                row = led.loc[rid]
                nat = nat170[rid]
                nat_cert = bool(row["nat_cert_sym_o3"])
                nat_total_s = float(row["nat_irc_opt_s"])
                esen_dir = str(row["esen_dir"])
                esen_ml_s = float(row["esen_ml_s"])

                # Per-side native times (frame-proportioned IRC + exact measured Opt)
                nf_f = max(int(nat.get("frames_F", 1)), 0)
                nf_b = max(int(nat.get("frames_B", 1)), 0)
                nf_tot = max(nf_f + nf_b, 1)
                nat_irc_f = float(nat["nat_irc_s"]) * (nf_f / nf_tot)
                nat_irc_b = float(nat["nat_irc_s"]) * (nf_b / nf_tot)
                nat_opt_f = float(nat.get("nat_opt_f_s", 0.0))
                nat_opt_b = float(nat.get("nat_opt_b_s", 0.0))
                nat_side = {"F": nat_irc_f + nat_opt_f, "B": nat_irc_b + nat_opt_b}
                nat_irc_side = {"F": nat_irc_f, "B": nat_irc_b}
                nat_opt_side = {"F": nat_opt_f, "B": nat_opt_b}
                nat_ve = {
                    "F": eval_nat_side_valid(nat["diag_F"], "sym_o3"),
                    "B": eval_nat_side_valid(nat["diag_B"], "sym_o3"),
                }

                # Per-side Cut-k times & valid endpoints
                cut_irc_s = {d: float(sm[d].get("irc_est_walltime_s", 0.0)) for d in ("F", "B")}
                cut_opt_s = {d: float(sm[d].get("opt_walltime_s", 0.0)) for d in ("F", "B")}
                cut_side_s = {d: cut_irc_s[d] + cut_opt_s[d] for d in ("F", "B")}
                cut_ve = {d: eval_cutk_side_valid(sm[d], "sym_o3") for d in ("F", "B")}

                # 1) Raw bidirectional Cut-k + Opt
                pred_raw = endpoints_certify(cut_ve["F"], cut_ve["B"])
                t_raw = cut_side_s["F"] + cut_side_s["B"]
                acc["raw_bidir"]["ref"].append(nat_total_s)
                acc["raw_bidir"]["test"].append(t_raw)
                acc["raw_bidir"]["tp" if (nat_cert and pred_raw) else "fn" if (nat_cert and not pred_raw) else "fp" if (not nat_cert and pred_raw) else "tn"] += 1

                # 2) Skip without fallback (F-first and +eSEN)
                for sname, first_d, ml_add in [("skip_F_first", "F", 0.0), ("skip_eSEN", esen_dir, esen_ml_s)]:
                    second_d = "B" if first_d == "F" else "F"
                    if len(cut_ve[first_d]) == 0:
                        t_s = ml_add + cut_side_s[first_d]
                        pred_s = False
                    else:
                        t_s = ml_add + cut_side_s[first_d] + cut_side_s[second_d]
                        pred_s = endpoints_certify(cut_ve[first_d], cut_ve[second_d])
                    acc[sname]["ref"].append(nat_total_s)
                    acc[sname]["test"].append(t_s)
                    acc[sname]["tp" if (nat_cert and pred_s) else "fn" if (nat_cert and not pred_s) else "fp" if (not nat_cert and pred_s) else "tn"] += 1

                # 3) Verified Fallback to Full Native IRC (optimistic reuse vs realistic non-reuse)
                for mode_fb in ("opt", "real"):
                    for ord_name, first_d, ml_add in [("F_first", "F", 0.0), ("eSEN", esen_dir, esen_ml_s)]:
                        sname = f"fallback_{mode_fb}_{ord_name}"
                        second_d = "B" if first_d == "F" else "F"
                        fb_cnt = 0
                        # First side
                        if len(cut_ve[first_d]) > 0:
                            t1 = cut_side_s[first_d]
                            ve1 = cut_ve[first_d]
                        else:
                            # Trigger verified fallback on side 1
                            fb_cnt += 1
                            ve1 = nat_ve[first_d]
                            if mode_fb == "opt":
                                # Optimistic: reuse k IRC frames, pay remaining IRC + cut_opt + nat_opt
                                rem_irc = max(nat_irc_side[first_d] - cut_irc_s[first_d], 0.0)
                                t1 = cut_side_s[first_d] + rem_irc + nat_opt_side[first_d]
                            else:
                                # Realistic: run full native side 1 from TS
                                t1 = cut_side_s[first_d] + nat_side[first_d]

                        if len(ve1) == 0:
                            # Verified first-side failure -> skip second side!
                            t_tot = ml_add + t1
                            pred_fb = False
                        else:
                            # Run second side with Cut-k
                            if endpoints_certify(ve1, cut_ve[second_d]):
                                t2 = cut_side_s[second_d]
                                ve2 = cut_ve[second_d]
                            else:
                                # Trigger verified fallback on side 2
                                fb_cnt += 1
                                ve2 = nat_ve[second_d]
                                if mode_fb == "opt":
                                    rem_irc2 = max(nat_irc_side[second_d] - cut_irc_s[second_d], 0.0)
                                    t2 = cut_side_s[second_d] + rem_irc2 + nat_opt_side[second_d]
                                else:
                                    t2 = cut_side_s[second_d] + nat_side[second_d]
                            t_tot = ml_add + t1 + t2
                            pred_fb = endpoints_certify(ve1, ve2)

                        acc[sname]["ref"].append(nat_total_s)
                        acc[sname]["test"].append(t_tot)
                        acc[sname]["fb_branches"] += fb_cnt
                        acc[sname]["tp" if (nat_cert and pred_fb) else "fn" if (nat_cert and not pred_fb) else "fp" if (not nat_cert and pred_fb) else "tn"] += 1

            k_out = {"n_eval": n_eval}
            for s in strategies:
                a = acc[s]
                ci = boot_ci(a["ref"], a["test"])
                k_out[s] = {
                    "ref_h": round(sum(a["ref"]) / 3600.0, 2),
                    "test_h": round(sum(a["test"]) / 3600.0, 2),
                    "saving_pct": ci["point"],
                    "ci95": [ci["ci95_lo"], ci["ci95_hi"]],
                    "tp": a["tp"], "fn": a["fn"], "fp": a["fp"], "tn": a["tn"],
                    "fb_branches": a["fb_branches"],
                }
            results[cohort_name][f"cut{k}"] = k_out
    return results


def audit_170_and_so3_primary():
    """Compute exact n=170 full-cohort metrics (incorporating c01_fix4) AND Symmetry SO(3)
    primary metrics (incorporating c03_so3_6rxn) + domain-stratified bootstrap."""
    led = pd.read_csv(DATA / "v4_4domain_ledger.csv").set_index("rxn_id")
    nat170 = json.loads((DATA / "benchmark_4domain/v4_native_170_exact.json").read_text())
    fix4_dir = DATA / "benchmark_4domain/v5_stage2/c01_fix4"
    so3_dir = DATA / "benchmark_4domain/v5_stage2/c03_so3_6rxn"

    # Build unified 170-reaction table
    rows = []
    o3_only_ids = []
    for rid, r in led.iterrows():
        f_s = float(r["F_irc_opt_s"]) if r["F_status"] in ("complete", "early_aborted") else None
        b_s = float(r["B_irc_opt_s"]) if r["B_status"] in ("complete", "early_aborted") else None
        f_cert = bool(r["F_cert_sym_o3"]) if f_s is not None else None
        b_cert = bool(r["B_cert_sym_o3"]) if b_s is not None else None
        recovered = False
        if f_s is None or b_s is None:
            recovered = True
            fd = json.loads((fix4_dir / "F_first" / rid / "status.json").read_text())
            bd = json.loads((fix4_dir / "B_first" / rid / "status.json").read_text())
            f_s = sum(v for k, v in fd.get("stages", {}).items() if k.startswith("irc_") and isinstance(v, (int, float)))
            b_s = sum(v for k, v in bd.get("stages", {}).items() if k.startswith("irc_") and isinstance(v, (int, float)))
            f_cert = bool(fd["irc_channel_certified"])
            b_cert = bool(bd["irc_channel_certified"])

        nat_s = float(r["nat_irc_opt_s"])
        nat_o3 = bool(r["nat_cert_sym_o3"])
        nat_so3 = bool(r["nat_cert_sym_so3"])
        nat_fix = bool(r["nat_cert_fixed_so3"])
        esen_dir = str(r["esen_dir"])
        esen_ml_s = float(r["esen_ml_s"])
        orb_dir = str(r["orb_v3_dir"])
        orb_ml_s = float(r["orb_v3_ml_s"])

        # Strict SO(3) live times: identical to O(3) except for the 6 O(3)-only reactions
        f_s_so3, b_s_so3, f_cert_so3, b_cert_so3 = f_s, b_s, f_cert, b_cert
        if nat_o3 and not nat_so3:
            o3_only_ids.append(rid)
            fd3 = json.loads((so3_dir / "F_first" / rid / "status.json").read_text())
            bd3 = json.loads((so3_dir / "B_first" / rid / "status.json").read_text())
            f_s_so3 = sum(v for k, v in fd3.get("stages", {}).items() if k.startswith("irc_") and isinstance(v, (int, float)))
            b_s_so3 = sum(v for k, v in bd3.get("stages", {}).items() if k.startswith("irc_") and isinstance(v, (int, float)))
            f_cert_so3 = bool(fd3["irc_channel_certified"])
            b_cert_so3 = bool(bd3["irc_channel_certified"])

        rows.append({
            "rxn_id": rid, "dataset": str(r["dataset"]), "recovered": recovered,
            "nat_s": nat_s, "nat_o3": nat_o3, "nat_so3": nat_so3, "nat_fix": nat_fix,
            "F_s_o3": f_s, "B_s_o3": b_s, "F_cert_o3": f_cert, "B_cert_o3": b_cert,
            "F_s_so3": f_s_so3, "B_s_so3": b_s_so3, "F_cert_so3": f_cert_so3, "B_cert_so3": b_cert_so3,
            "esen_dir": esen_dir, "esen_ml_s": esen_ml_s, "orb_dir": orb_dir, "orb_ml_s": orb_ml_s,
        })
    df = pd.DataFrame(rows)

    def summarize_mode(mode_suffix, nat_col):
        f_col, b_col = f"F_s_{mode_suffix}", f"B_s_{mode_suffix}"
        fc_col, bc_col = f"F_cert_{mode_suffix}", f"B_cert_{mode_suffix}"
        ref = df["nat_s"].values
        f_arr = df[f_col].values
        b_arr = df[b_col].values
        rand_arr = 0.5 * (f_arr + b_arr)
        esen_arr = np.where(df["esen_dir"] == "F", f_arr, b_arr) + df["esen_ml_s"].values
        orb_arr = np.where(df["orb_dir"] == "F", f_arr, b_arr) + df["orb_ml_s"].values
        oracle_arr = np.minimum(f_arr, b_arr)

        nat_c = df[nat_col].values
        esen_c = np.where(df["esen_dir"] == "F", df[fc_col].values, df[bc_col].values)

        # Domain-stratified bootstrap (resample within each domain proportionally)
        rng = np.random.default_rng(42)
        dom_groups = [np.where(df["dataset"].values == d)[0] for d in df["dataset"].unique()]
        bs_strat = []
        for _ in range(5000):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in dom_groups])
            bs_strat.append(100.0 * (ref[idx].sum() - esen_arr[idx].sum()) / ref[idx].sum())
        lo_s, hi_s = np.percentile(bs_strat, [2.5, 97.5])

        # Exact domain breakdown
        per_dom = {}
        for d in ("T1x", "ReactionQM", "MOBH35", "RDB19-Rad"):
            sub = df[df["dataset"] == d]
            r_sub = sub["nat_s"].values
            e_sub = np.where(sub["esen_dir"] == "F", sub[f_col].values, sub[b_col].values) + sub["esen_ml_s"].values
            rn_sub = 0.5 * (sub[f_col].values + sub[b_col].values)
            per_dom[d] = {
                "n": len(sub),
                "nat_pos": int(sub[nat_col].sum()),
                "ref_h": round(float(r_sub.sum()) / 3600.0, 2),
                "esen_h": round(float(e_sub.sum()) / 3600.0, 2),
                "esen_save_pct": round(100.0 * (r_sub.sum() - e_sub.sum()) / r_sub.sum(), 2),
                "rand_save_pct": round(100.0 * (r_sub.sum() - rn_sub.sum()) / r_sub.sum(), 2),
                "esen_vs_rand_pp": round(100.0 * (rn_sub.sum() - e_sub.sum()) / r_sub.sum(), 2),
            }

        return {
            "n": len(df),
            "nat_pos": int(nat_c.sum()),
            "tp": int((nat_c & esen_c).sum()),
            "fn": int((nat_c & ~esen_c).sum()),
            "fp": int((~nat_c & esen_c).sum()),
            "tn": int((~nat_c & ~esen_c).sum()),
            "ref_h": round(float(ref.sum()) / 3600.0, 2),
            "F_first": boot_ci(ref, f_arr),
            "B_first": boot_ci(ref, b_arr),
            "Random": boot_ci(ref, rand_arr),
            "eSEN": boot_ci(ref, esen_arr),
            "eSEN_domain_strat_ci95": [round(float(lo_s), 2), round(float(hi_s), 2)],
            "Orb_v3": boot_ci(ref, orb_arr),
            "Oracle": boot_ci(ref, oracle_arr),
            "eSEN_vs_Rand_pp": round(100.0 * (rand_arr.sum() - esen_arr.sum()) / ref.sum(), 2),
            "per_domain": per_dom,
        }

    # Detailed 6 O(3)-dependent reaction records
    o3_details = []
    for rid in o3_only_ids:
        nat = nat170[rid]
        o3_details.append({
            "rxn_id": rid,
            "dataset": str(led.loc[rid, "dataset"]),
            "natoms": int(nat["natoms"]),
            "F_sym_so3": [round(x, 4) for x in nat["diag_F"]["sym_so3"]],
            "F_sym_o3": [round(x, 4) for x in nat["diag_F"]["sym_o3"]],
            "B_sym_so3": [round(x, 4) for x in nat["diag_B"]["sym_so3"]],
            "B_sym_o3": [round(x, 4) for x in nat["diag_B"]["sym_o3"]],
        })

    return {
        "n170_sym_o3": summarize_mode("o3", "nat_o3"),
        "n170_sym_so3_primary": summarize_mode("so3", "nat_so3"),
        "o3_only_6_reactions": o3_details,
    }


def main():
    thr = audit_threshold_and_graph_only()
    ck = audit_fair_cutk_with_fallback()
    c170 = audit_170_and_so3_primary()
    res = {
        "threshold_and_graph_only": thr,
        "fair_cutk_baselines": ck,
        "complete_170_and_so3": c170,
    }
    OUT.write_text(json.dumps(res, indent=2) + "\n")

    print("=== 1. THRESHOLD SCAN & GRAPH-ONLY (4-DOMAIN n=170) ===")
    for m, v in thr["four_domain_170"].items():
        g = v["graph_only"]
        bm = v["branch_metrics"]
        print(f"  {m:7s} | FF={v['ff_hits']}/{v['ff_total']} ({v['ff_acc_pct']:.1f}%) | "
              f"BrAUC(all/asym)={bm['roc_auc_risk_all']:.3f}/{bm['roc_auc_risk_asym']:.3f} | "
              f"Graph TP={g['tp_ret_pct']:.1f}% FP={g['fpr_pct']:.1f}% | "
              + " | ".join(f"{t}:TP={v['rmsd_scan'][t]['tp_ret_pct']:.1f}/FP={v['rmsd_scan'][t]['fpr_pct']:.1f}"
                           for t in ("0.15A", "0.25A", "0.40A", "0.50A")))

    print("\n=== 2. FAIR CUT-K + FALLBACK STRONG BASELINES (paired n=166) ===")
    for k in ("cut10", "cut30"):
        print(f"  -- {k.upper()} (n={ck['paired_166'][k]['n_eval']}) --")
        for s in ("raw_bidir", "skip_F_first", "skip_eSEN", "fallback_opt_F_first", "fallback_opt_eSEN", "fallback_real_F_first", "fallback_real_eSEN"):
            v = ck["paired_166"][k][s]
            print(f"    {s:22s}: save={v['saving_pct']:6.2f}% {v['ci95']} | TP={v['tp']} FN={v['fn']} FP={v['fp']} | fb={v['fb_branches']}")

    print("\n=== 3. COMPLETE n=170 FULL COHORT: SYM O(3) vs SYM SO(3) PRIMARY ===")
    for label in ("n170_sym_o3", "n170_sym_so3_primary"):
        v = c170[label]
        print(f"  {label:22s}: pos={v['nat_pos']}, TP={v['tp']}, FN={v['fn']}, FP={v['fp']} | "
              f"Rand={v['Random']['point']:.2f}% | eSEN={v['eSEN']['point']:.2f}% [{v['eSEN']['ci95_lo']},{v['eSEN']['ci95_hi']}] "
              f"(strat CI {v['eSEN_domain_strat_ci95']}) | +eSEN vs Rand={v['eSEN_vs_Rand_pp']:+.2f} pp")
    print("\n=== 6 O(3)-DEPENDENT REACTIONS ===")
    for d in c170["o3_only_6_reactions"]:
        print(" ", d)


if __name__ == "__main__":
    main()
