from pathlib import Path

from srlhina import agent_config


def test_source_is_ascii_only():
    path = Path(agent_config.__file__)
    assert path.read_text(encoding="utf-8").isascii()


def test_prompts_and_tone_packs():
    assert agent_config.ta_system_prompt("c1") != agent_config.ta_system_prompt("c2")
    assert agent_config.ta_system_prompt("c2") == agent_config.ta_system_prompt("c3")
    assert "c1_singular" in agent_config.ta_system_prompt("c1")
    assert "c2c3_plural" in agent_config.ta_system_prompt("c3")
    assert agent_config.aia_system_prompt() == agent_config.AIA_RESTRICTED_SYSTEM
    assert agent_config.tone_pack_text("ta") and agent_config.tone_pack_text("aia")
    assert agent_config.tone_pack_text("other") == ""
