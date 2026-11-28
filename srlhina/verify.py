"""Compare reproduced aggregate results with ``expected/headline_results.json``.

The expected file holds aggregate statistics only (counts, test statistics, p-values,
intervals); it contains no message text, identifiers, or labels. The check exits
non-zero on any mismatch, so it doubles as an end-to-end reproduction test.
"""

from __future__ import annotations

import json
import math
import sys

import pandas as pd

from srlhina.paths import FINAL_LABELS_CSV, REPO_ROOT, RESULTS, ROBUSTNESS_DIR, RQ1_DIR

EXPECTED_PATH = REPO_ROOT / "expected" / "headline_results.json"
REL_TOL = 1e-9
ABS_TOL = 1e-12


class Checker:
    def __init__(self) -> None:
        self.rows: list[tuple[str, object, object, bool]] = []

    def eq(self, name: str, got, want) -> None:
        self.rows.append((name, got, want, got == want))

    def close(self, name: str, got: float, want: float) -> None:
        ok = math.isclose(float(got), float(want), rel_tol=REL_TOL, abs_tol=ABS_TOL)
        self.rows.append((name, float(got), want, ok))

    def report(self) -> bool:
        width = max(len(r[0]) for r in self.rows)
        for name, got, want, ok in self.rows:
            print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  got={got!r}  expected={want!r}")
        failed = [r for r in self.rows if not r[3]]
        print(f"\n{len(self.rows) - len(failed)}/{len(self.rows)} checks passed")
        return not failed


def main() -> int:
    expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
    chk = Checker()

    # Final labels
    labels = pd.read_csv(FINAL_LABELS_CSV)
    chk.eq("labels.n", int(len(labels)), expected["labels"]["n"])
    chk.eq(
        "labels.code_counts",
        {k: int(v) for k, v in labels["final_primary_srl_code"].value_counts().items()},
        expected["labels"]["code_counts"],
    )
    for key in (
        "pre_adjudication_raw_agreement",
        "pre_adjudication_cohen_kappa",
        "pre_adjudication_krippendorff_alpha_nominal",
    ):
        chk.close(f"labels.{key}", labels[key].iloc[0], expected["labels"][key])

    # RQ1
    rq1 = json.loads((RQ1_DIR / "rq1_summary.json").read_text(encoding="utf-8"))
    pooled = {r["configuration"]: r for r in rq1["pooled"]}
    for name, want in expected["rq1"]["pooled_any_srl"].items():
        chk.eq(f"rq1.pooled.{name}.n_ANY_SRL", int(pooled[name]["n_ANY_SRL"]), want["n_any_srl"])
        chk.eq(f"rq1.pooled.{name}.n_messages", int(pooled[name]["n_messages"]), want["n_messages"])
    sess = rq1["session_ANY_SRL"]
    for key, want in expected["rq1"]["session_any_srl"].items():
        chk.close(f"rq1.session_ANY_SRL.{key}", sess[key], want)

    # Robustness summary (event layer, permutations)
    rob = json.loads((ROBUSTNESS_DIR / "robustness_summary.json").read_text(encoding="utf-8"))
    for key, want in expected["event_layer"].items():
        chk.eq(f"event_layer.{key}", rob["event_audit"][key], want)
    got_perm = {r["analysis"]: r for r in rob["permutations"]}
    for name, want in expected["permutations"].items():
        got = got_perm[name]
        chk.eq(f"perm.{name}.n_allocations", int(got["n_allocations"]), want["n_allocations"])
        chk.eq(f"perm.{name}.exceedance_count", int(got["exceedance_count"]), want["exceedance_count"])
        chk.close(f"perm.{name}.T", got["T"], want["T"])
        chk.close(f"perm.{name}.p", got["p"], want["p"])
    b10 = rob["bootstrap"]["B10000"]
    chk.close("bootstrap.B10000.ci_lo", b10["diff_ci95"][0], expected["rq1"]["session_any_srl"]["ci95_lo"])
    chk.close("bootstrap.B10000.ci_hi", b10["diff_ci95"][1], expected["rq1"]["session_any_srl"]["ci95_hi"])

    # HINA primary and routing-sensitivity tests (written by the network steps)
    for tag, key in (("primary_cleaned", "primary_test"), ("conservative_b2", "routing_sensitivity_test")):
        res = json.loads((RESULTS / f"{tag}_global_test.json").read_text(encoding="utf-8"))
        chk.close(f"{key}.T_obs", res["T_obs"], expected[key]["T_obs"])
        chk.close(f"{key}.exact_p", res["exact_p"], expected[key]["exact_p"])

    return 0 if chk.report() else 1


if __name__ == "__main__":
    sys.exit(main())
