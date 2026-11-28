"""Constants and path aliases shared by the HINA analysis steps."""

from srlhina.paths import (  # noqa: F401
    AIACALLS_CSV,
    CLEANED,
    DERIVED,
    FINAL_LABELS_CSV,
    HINA_DIR,
    MANIFEST_CSV,
    MESSAGES_CSV,
    OUTPUT_ROOT,
    RESULTS,
)

AUDIT = OUTPUT_ROOT / "checks"

# SRL process codes retained for HINA (excludes NO_SRL_EVIDENCE)
HINA_PROCESSES = ["ORIENT_TASK", "PLAN", "MONITOR", "EVALUATE", "ADAPT", "TASK_WORK"]

# Interaction partners
PARTNERS_ALL = ["HUMAN_PEER", "AI_ASSISTANT", "AI_PEER"]
PARTNERS_COMMON = ["HUMAN_PEER", "AI_ASSISTANT"]  # available in both conditions

# Condition labels
COND_MULTI = "c2"  # Multi-Agent  (16 sessions, 574 human messages)
COND_SINGLE = "c3"  # Single-Agent (14 sessions, 634 human messages)
COND_LABEL = {COND_MULTI: "Multi-Agent", COND_SINGLE: "Single-Agent"}

# Expected sample sizes (audit targets, not values to force)
EXPECTED_N_MESSAGES = 1208
EXPECTED_SESSIONS = {COND_MULTI: 16, COND_SINGLE: 14}
EXPECTED_STREAMS = {COND_MULTI: 32, COND_SINGLE: 28}

# 12 common-partner dimensions in the exact required order
COMMON_DIMS = [f"{p}__{pt}" for p in HINA_PROCESSES for pt in PARTNERS_COMMON]

SEED = 20260923

for _directory in (DERIVED, CLEANED, RESULTS, AUDIT):
    _directory.mkdir(parents=True, exist_ok=True)
