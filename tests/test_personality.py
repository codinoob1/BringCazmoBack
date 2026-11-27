"""Tests for the character strings."""

import random

from core import personality


def test_every_line_group_is_usable():
    for key, lines in personality.LINES.items():
        assert lines, f"{key} has no lines"
        for line in lines:
            assert line.strip(), f"{key} has an empty line"
            assert "\n" not in line, f"{key} has a multi-line line (it is spoken)"


def test_random_line_returns_a_member():
    rng = random.Random(1)
    for key, lines in personality.LINES.items():
        for _ in range(5):
            assert personality.random_line(key, rng) in lines


def test_random_line_is_not_always_the_same():
    rng = random.Random(0)
    seen = {personality.random_line("wake", rng) for _ in range(30)}
    assert len(seen) > 1


def test_unknown_key_fails_loudly():
    try:
        personality.random_line("does_not_exist")
    except KeyError:
        return
    raise AssertionError("unknown key should raise KeyError")


def test_system_prompt_is_spoken_friendly():
    prompt = personality.system_prompt()
    assert "Cazmo" in prompt
    assert "markdown" in prompt.lower()
    assert personality.system_prompt("sarcastic") == prompt  # Phase 1 ignores mood
