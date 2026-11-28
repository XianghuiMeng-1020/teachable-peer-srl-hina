import pandas as pd

from srlhina.coding.packet_rules import (
    PRIMARY7,
    REQUIRED_COLS,
    REQUIRED_N,
    validate_pair,
    validate_single_packet,
)
from srlhina.coding.reliability_metrics import cohen_kappa, krippendorff_alpha_nominal
from srlhina.coding.workspace import anonymize_text, display_actor, speaker_map_for_session


def _packet(label="PLAN"):
    df = pd.DataFrame({c: [""] * REQUIRED_N for c in REQUIRED_COLS})
    df["coding_id"] = [f"SRL{i:04d}" for i in range(1, REQUIRED_N + 1)]
    df["primary_srl_code"] = label
    df["coder_confidence"] = "HIGH"
    return df


def test_valid_pair_passes():
    assert validate_pair(_packet(), _packet("TASK_WORK")) == []


def test_blank_and_illegal_labels_are_rejected():
    df = _packet()
    df.loc[0, "primary_srl_code"] = ""
    df.loc[1, "primary_srl_code"] = "SOMETHING_ELSE"
    errs = validate_single_packet(df, "A")
    assert any("blank" in e for e in errs)
    assert any("illegal" in e for e in errs)


def test_condition_tokens_are_rejected():
    df = _packet()
    df.loc[0, "stage"] = "c2"
    assert any("forbidden token" in e for e in validate_single_packet(df, "A"))


def test_codes():
    assert len(PRIMARY7) == 7 and "NO_SRL_EVIDENCE" in PRIMARY7


def test_reliability_metrics_on_known_case():
    a = ["x", "x", "y", "y"]
    assert cohen_kappa(a, a) == 1.0
    assert krippendorff_alpha_nominal(a, a) == 1.0
    b = ["x", "y", "x", "y"]
    assert abs(cohen_kappa(a, b)) < 1e-12


def test_anonymisation_masks_speakers_and_agent_mentions():
    session = pd.DataFrame(
        {
            "actor_type": ["human", "human", "TA"],
            "source_actor_id": ["P01", "P02", "ta"],
            "sequence_index": [0, 1, 2],
            "timestamp_utc": ["2026-01-01T00:00:00Z"] * 3,
            "message_content": ["hello", "hi @P01", "ok"],
        }
    )
    id_map = speaker_map_for_session(session)
    assert id_map == {"P01": "HUMAN_A", "P02": "HUMAN_B"}
    assert anonymize_text("@P01 please check", id_map) == "@HUMAN_A please check"
    assert anonymize_text("@AI \u540c\u4f34 hi", id_map) == "@AGENT_PEER hi"
    assert anonymize_text("@AI \u52a9\u624b hi", id_map) == "@AGENT_ASSIST hi"
    assert display_actor("AIA") == "AGENT_ASSIST" and display_actor("TA") == "AGENT_PEER"
