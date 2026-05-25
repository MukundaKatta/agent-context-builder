"""Tests for agent-context-builder."""

import pytest

from agent_context_builder import ContextBuilder, ContextBuilderError, Section


# ---------------------------------------------------------------------------
# Basic add + build
# ---------------------------------------------------------------------------

def test_single_section():
    b = ContextBuilder()
    b.add("role", "You are a research assistant.")
    assert b.build() == "You are a research assistant."

def test_two_sections_joined_by_separator():
    b = ContextBuilder()
    b.add("role", "You are an assistant.")
    b.add("format", "Be concise.")
    result = b.build()
    assert result == "You are an assistant.\n\nBe concise."

def test_custom_separator():
    b = ContextBuilder(separator="\n---\n")
    b.add("a", "Section A")
    b.add("b", "Section B")
    assert b.build() == "Section A\n---\nSection B"

def test_empty_build():
    b = ContextBuilder()
    assert b.build() == ""

def test_all_disabled_build_empty():
    b = ContextBuilder()
    b.add("a", "Some text", enabled=False)
    assert b.build() == ""

# ---------------------------------------------------------------------------
# enable / disable / toggle
# ---------------------------------------------------------------------------

def test_disable_section():
    b = ContextBuilder()
    b.add("role", "Assistant")
    b.add("extra", "Extra text")
    b.disable("extra")
    assert b.build() == "Assistant"

def test_enable_section():
    b = ContextBuilder()
    b.add("role", "Role text", enabled=False)
    b.enable("role")
    assert b.build() == "Role text"

def test_toggle_on_to_off():
    b = ContextBuilder()
    b.add("x", "X content")
    b.toggle("x")
    assert b.build() == ""

def test_toggle_off_to_on():
    b = ContextBuilder()
    b.add("x", "X content", enabled=False)
    b.toggle("x")
    assert b.build() == "X content"

def test_disable_multiple():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("b", "B")
    b.add("c", "C")
    b.disable("a", "c")
    assert b.build() == "B"

def test_enable_multiple():
    b = ContextBuilder()
    b.add("a", "A", enabled=False)
    b.add("b", "B", enabled=False)
    b.enable("a", "b")
    assert b.build() == "A\n\nB"

def test_is_enabled():
    b = ContextBuilder()
    b.add("a", "A")
    assert b.is_enabled("a") is True
    b.disable("a")
    assert b.is_enabled("a") is False

def test_is_enabled_missing_raises():
    b = ContextBuilder()
    with pytest.raises(ContextBuilderError):
        b.is_enabled("missing")

# ---------------------------------------------------------------------------
# Variable substitution
# ---------------------------------------------------------------------------

def test_variable_substitution():
    b = ContextBuilder()
    b.add("ctx", "Topic: {{topic}}")
    assert b.build(topic="quantum computing") == "Topic: quantum computing"

def test_missing_variable_kept_as_is():
    b = ContextBuilder()
    b.add("ctx", "Hello {{name}}!")
    assert b.build() == "Hello {{name}}!"

def test_multiple_variables():
    b = ContextBuilder()
    b.add("role", "You are a {{role}} for {{company}}.")
    result = b.build(role="researcher", company="ACME")
    assert result == "You are a researcher for ACME."

def test_variable_in_disabled_section_not_rendered():
    b = ContextBuilder()
    b.add("a", "Hi {{name}}", enabled=False)
    b.add("b", "Bye")
    result = b.build(name="Alice")
    assert result == "Bye"

# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------

def test_priority_ordering():
    b = ContextBuilder()
    b.add("c", "C", priority=10)
    b.add("a", "A", priority=1)
    b.add("b", "B", priority=5)
    assert b.build() == "A\n\nB\n\nC"

def test_same_priority_insertion_order():
    b = ContextBuilder()
    b.add("first", "First")
    b.add("second", "Second")
    b.add("third", "Third")
    # All priority=0 (default), should use insertion order
    assert b.build() == "First\n\nSecond\n\nThird"

def test_negative_priority():
    b = ContextBuilder()
    b.add("normal", "Normal", priority=0)
    b.add("early", "Early", priority=-1)
    assert b.build() == "Early\n\nNormal"

# ---------------------------------------------------------------------------
# remove + set_content
# ---------------------------------------------------------------------------

def test_remove_section():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("b", "B")
    b.remove("a")
    assert b.build() == "B"

def test_remove_missing_raises():
    b = ContextBuilder()
    with pytest.raises(ContextBuilderError):
        b.remove("missing")

def test_set_content():
    b = ContextBuilder()
    b.add("role", "Original")
    b.set_content("role", "Updated")
    assert b.build() == "Updated"

def test_set_content_missing_raises():
    b = ContextBuilder()
    with pytest.raises(ContextBuilderError):
        b.set_content("missing", "x")

# ---------------------------------------------------------------------------
# replace flag
# ---------------------------------------------------------------------------

def test_add_duplicate_raises():
    b = ContextBuilder()
    b.add("a", "Original")
    with pytest.raises(ContextBuilderError):
        b.add("a", "Duplicate")

def test_add_with_replace():
    b = ContextBuilder()
    b.add("a", "Original")
    b.add("a", "Replaced", replace=True)
    assert b.build() == "Replaced"

# ---------------------------------------------------------------------------
# to_system_message
# ---------------------------------------------------------------------------

def test_to_system_message_structure():
    b = ContextBuilder()
    b.add("role", "You are an assistant.")
    msg = b.to_system_message()
    assert msg["role"] == "system"
    assert msg["content"] == "You are an assistant."

def test_to_system_message_with_vars():
    b = ContextBuilder()
    b.add("ctx", "Topic: {{topic}}")
    msg = b.to_system_message(topic="AI")
    assert msg["content"] == "Topic: AI"

# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def test_has_true():
    b = ContextBuilder()
    b.add("a", "A")
    assert b.has("a") is True

def test_has_false():
    b = ContextBuilder()
    assert b.has("missing") is False

def test_names_insertion_order():
    b = ContextBuilder()
    b.add("z", "Z")
    b.add("a", "A")
    b.add("m", "M")
    assert b.names() == ["z", "a", "m"]

def test_names_enabled_only():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("b", "B", enabled=False)
    b.add("c", "C")
    assert b.names(enabled_only=True) == ["a", "c"]

def test_count():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("b", "B", enabled=False)
    assert b.count() == 2
    assert b.count(enabled_only=True) == 1

def test_len():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("b", "B")
    assert len(b) == 2

def test_preview_structure():
    b = ContextBuilder()
    b.add("role", "You are an assistant.", enabled=True)
    b.add("extra", "Extra", enabled=False)
    preview = b.preview()
    assert len(preview) == 2
    assert preview[0]["name"] == "role"
    assert preview[0]["enabled"] is True
    assert preview[1]["name"] == "extra"
    assert preview[1]["enabled"] is False

def test_preview_content_truncated():
    b = ContextBuilder()
    b.add("long", "x" * 100)
    preview = b.preview()
    assert preview[0]["content_preview"].endswith("...")

# ---------------------------------------------------------------------------
# copy + reset
# ---------------------------------------------------------------------------

def test_copy_independent():
    b = ContextBuilder()
    b.add("a", "A")
    c = b.copy()
    c.add("b", "B")
    assert b.count() == 1
    assert c.count() == 2

def test_copy_preserves_content():
    b = ContextBuilder()
    b.add("a", "A content")
    c = b.copy()
    assert c.build() == "A content"

def test_reset_clears_all():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("b", "B")
    b.reset()
    assert len(b) == 0
    assert b.build() == ""

def test_reset_returns_self():
    b = ContextBuilder()
    b.add("a", "A")
    result = b.reset()
    assert result is b

# ---------------------------------------------------------------------------
# Blank sections are skipped
# ---------------------------------------------------------------------------

def test_blank_section_skipped():
    b = ContextBuilder()
    b.add("a", "A")
    b.add("blank", "   ")  # whitespace only
    b.add("c", "C")
    assert b.build() == "A\n\nC"

# ---------------------------------------------------------------------------
# Error cases — missing section
# ---------------------------------------------------------------------------

def test_enable_missing_raises():
    b = ContextBuilder()
    with pytest.raises(ContextBuilderError):
        b.enable("missing")

def test_disable_missing_raises():
    b = ContextBuilder()
    with pytest.raises(ContextBuilderError):
        b.disable("missing")

def test_toggle_missing_raises():
    b = ContextBuilder()
    with pytest.raises(ContextBuilderError):
        b.toggle("missing")

# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------

def test_repr():
    b = ContextBuilder()
    b.add("role", "R")
    assert "ContextBuilder" in repr(b)
    assert "role" in repr(b)

# ---------------------------------------------------------------------------
# Section dataclass
# ---------------------------------------------------------------------------

def test_section_render_with_vars():
    s = Section(name="ctx", content="Hello {{name}}")
    assert s.render(name="World") == "Hello World"

def test_section_render_no_vars():
    s = Section(name="role", content="You are an assistant.")
    assert s.render() == "You are an assistant."
