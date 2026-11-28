"""dyadic analysis on the CLEAN
raw HIN (Class D excluded, A + B1 + B2 retained, integer incidence weights).
Significant dyads are identified with the official `hina` edge-pruning null
models (no degree fix, focal-strength fix, composite-strength fix)."""

import networkx as nx
import pandas as pd
from hina.construction.network_construct import get_tripartite  # noqa: E402
from hina.dyad.significant_edges import prune_edges  # noqa: E402

from srlhina.network.config import CLEANED, RESULTS


def run_dyadic(B, fix_deg, alpha=0.05):
    res = prune_edges(B, fix_deg=fix_deg, alpha=alpha)
    sig_edges = res["significant edges"] if isinstance(res, dict) else (res or [])
    all_edges = set((u, v, d["weight"]) for u, v, d in B.edges(data=True))
    rows = []
    for u, v, w in all_edges:
        u_bip = B.nodes[u].get("bipartite")
        focal, comp = (u, v) if u_bip == "student_session_id" else (v, u)
        is_sig = (u, v, w) in sig_edges or (v, u, w) in sig_edges
        rows.append(
            {
                "focal": focal,
                "composite_node": comp,
                "observed_weight": w,
                "fix_deg": fix_deg,
                "alpha": alpha,
                "significant": is_sig,
            }
        )
    return pd.DataFrame(rows).sort_values(["composite_node", "focal"])


def main():
    events = pd.read_csv(CLEANED / "hina_events_raw_full_final.csv")
    all_sensitivity, default_frames = [], {}

    for cond_label, tag in [("Multi-Agent", "multi"), ("Single-Agent", "single")]:
        sub = events[events["condition"] == cond_label].copy()
        B = get_tripartite(sub, student_col="student_session_id", object1_col="process", object2_col="partner")
        relabel = {
            n: n.replace("**", "__") for n, d in B.nodes(data=True) if d.get("bipartite") != "student_session_id"
        }
        B = nx.relabel_nodes(B, relabel)

        default_df = run_dyadic(B, fix_deg="None")
        default_df["condition"] = cond_label
        default_frames[cond_label] = default_df
        out_path = RESULTS / f"hina_dyadic_{tag}_final.csv"
        default_df.to_csv(out_path, index=False)
        n_multi_target_edges = sub[sub["k_targets_in_message"] > 1]["message_id"].nunique()
        print(
            f"[{cond_label}] {default_df['significant'].sum()} significant of {len(default_df)} dyads "
            f"(null=None, clean raw HIN incl. {n_multi_target_edges} multi-target messages, Class D excluded)"
        )

        for fix_deg, fix_label in [
            ("None", "no_degree_fix"),
            ("student_session_id", "fix_focal_strength"),
            ("composite", "fix_composite_strength"),
        ]:
            actual_fix = (
                "None"
                if fix_deg == "None"
                else (
                    "student_session_id"
                    if fix_deg == "student_session_id"
                    else [
                        d.get("bipartite") for n, d in B.nodes(data=True) if d.get("bipartite") != "student_session_id"
                    ][0]
                )
            )
            df = run_dyadic(B, fix_deg=actual_fix)
            df["condition"] = cond_label
            df["null_model"] = fix_label
            all_sensitivity.append(df)

    sens = pd.concat(all_sensitivity, ignore_index=True)
    sens_path = RESULTS / "hina_dyadic_null_sensitivity_final.csv"
    sens.to_csv(sens_path, index=False)
    print(f"Wrote {sens_path} ({len(sens)} rows)")

    m = default_frames["Multi-Agent"].groupby("composite_node")["significant"].any()
    s = default_frames["Single-Agent"].groupby("composite_node")["significant"].any()
    note = pd.DataFrame({"significant_in_Multi": m, "significant_in_Single": s}).fillna(False)
    note_path = RESULTS / "hina_dyadic_within_condition_note_final.csv"
    note.to_csv(note_path)
    print(note)

    print("NOTE: within-condition structure only; not a between-condition significance test.")


if __name__ == "__main__":
    main()
