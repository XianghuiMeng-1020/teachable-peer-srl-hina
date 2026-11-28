"""CLEAN RAW HINA.

Rebuild the raw-incidence HIN (tripartite student_session x process x
partner, official `hina` package) from the PRIMARY-CLEANED event table
(final/derived/hina_events_raw_full_final.csv; Class D excluded, A + B1 + B2
retained; integer/full incidence weight = 1 per (message, target) edge, NOT
fractional). Writes a provenance table that labels every edge originating
from a B2 message as PLATFORM_RECORDED_AI_PEER_UNCERTAIN_MECHANISM (all
other edges are labeled by their evidence_class from script 24).
"""

import json

import networkx as nx
import pandas as pd
from hina.construction.network_construct import get_tripartite  # noqa: E402

from srlhina.network.config import AUDIT, CLEANED, DERIVED, RESULTS


def edges_to_df(B):
    rows = []
    for u, v, w in B.edges(data="weight"):
        u_bip = B.nodes[u].get("bipartite")
        focal, comp = (u, v) if u_bip == "student_session_id" else (v, u)
        rows.append({"student_session_id": focal, "composite_node": comp, "weight": w})
    return pd.DataFrame(rows).sort_values(["student_session_id", "composite_node"]).reset_index(drop=True)


def main():
    events = pd.read_csv(CLEANED / "hina_events_raw_full_final.csv")
    RESULTS.mkdir(parents=True, exist_ok=True)

    frames = []
    for cond_label, tag in [("Multi-Agent", "multi"), ("Single-Agent", "single")]:
        sub = events[events["condition"] == cond_label].copy()
        B = get_tripartite(sub, student_col="student_session_id", object1_col="process", object2_col="partner")
        relabel = {
            n: n.replace("**", "__") for n, d in B.nodes(data=True) if d.get("bipartite") != "student_session_id"
        }
        B = nx.relabel_nodes(B, relabel)
        edge_df = edges_to_df(B)
        edge_df.insert(0, "condition", cond_label)
        edge_df.to_csv(RESULTS / f"{tag}_hina_edges_raw_final.csv", index=False)
        nx.write_graphml(B, RESULTS / f"{tag}_hina_graph_final.graphml")
        frames.append(edge_df)
        print(
            f"{cond_label}: {len(edge_df)} edges, {sub['student_session_id'].nunique()} focal nodes, "
            f"{edge_df['weight'].sum()} total incidence weight (expect == n incidence rows = {len(sub)})"
        )
        assert edge_df["weight"].sum() == len(sub)

    all_edges = pd.concat(frames, ignore_index=True)
    all_composites = sorted(all_edges["composite_node"].unique())

    pa_full = pd.read_csv(DERIVED / "message_partner_assignment.csv")
    pa_full["student_session_id"] = (
        pa_full["session_id"].astype(str) + "::" + pa_full["student_id_within_session"].astype(str)
    )
    full_universe = pa_full.drop_duplicates("student_session_id")[["student_session_id", "condition"]].set_index(
        "student_session_id"
    )

    matrix = (
        all_edges.pivot_table(
            index="student_session_id", columns="composite_node", values="weight", fill_value=0, aggfunc="sum"
        )
        .reindex(columns=all_composites, fill_value=0)
        .reindex(index=full_universe.index, fill_value=0)
    )
    matrix.insert(0, "condition", full_universe["condition"])
    matrix.to_csv(RESULTS / "student_session_hina_matrix_final.csv")

    # ---- provenance table: one row per (message_id, partner) edge, with evidence_class ----
    prov = events[
        [
            "message_id",
            "session_id",
            "condition",
            "student_session_id",
            "process",
            "partner",
            "k_targets_in_message",
            "partner_assignment_rule",
            "evidence_class",
        ]
    ].copy()
    prov["provenance_label"] = prov["evidence_class"].replace(
        {
            "B2_PLATFORM_RECORDED_AI_PEER_UNCERTAIN_MECHANISM": "PLATFORM_RECORDED_AI_PEER_UNCERTAIN_MECHANISM",
        }
    )
    prov.to_csv(RESULTS / "clean_raw_hina_edge_provenance_final.csv", index=False)

    checks = {
        "n_composite_nodes": len(all_composites),
        "composite_nodes": all_composites,
        "total_incidence_weight": int(matrix.drop(columns="condition").to_numpy().sum()),
        "expected_incidence_rows": int(len(events)),
        "n_student_sessions": int(matrix.shape[0]),
        "condition_counts": matrix["condition"].value_counts().to_dict(),
        "provenance_label_counts": prov["provenance_label"].value_counts().to_dict(),
    }
    print(json.dumps(checks, indent=2))
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "final_clean_raw_hina_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    assert checks["total_incidence_weight"] == checks["expected_incidence_rows"]
    print("Clean raw HINA construction: PASS")


if __name__ == "__main__":
    main()
