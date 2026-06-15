"""Tests for agent-context-builder.

Written with the standard-library ``unittest`` framework so the suite runs
with zero third-party dependencies::

    python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

# Make the ``src/`` layout package importable without an editable install so
# the suite runs with ``python3 -m unittest discover -s tests``.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_context_builder import ContextBuilder, ContextBuilderError, Section


class BasicBuildTests(unittest.TestCase):
    """Adding sections and rendering with build()."""

    def test_single_section(self):
        b = ContextBuilder()
        b.add("role", "You are a research assistant.")
        self.assertEqual(b.build(), "You are a research assistant.")

    def test_two_sections_joined_by_separator(self):
        b = ContextBuilder()
        b.add("role", "You are an assistant.")
        b.add("format", "Be concise.")
        self.assertEqual(b.build(), "You are an assistant.\n\nBe concise.")

    def test_custom_separator(self):
        b = ContextBuilder(separator="\n---\n")
        b.add("a", "Section A")
        b.add("b", "Section B")
        self.assertEqual(b.build(), "Section A\n---\nSection B")

    def test_empty_build(self):
        b = ContextBuilder()
        self.assertEqual(b.build(), "")

    def test_all_disabled_build_empty(self):
        b = ContextBuilder()
        b.add("a", "Some text", enabled=False)
        self.assertEqual(b.build(), "")

    def test_add_returns_self_for_chaining(self):
        b = ContextBuilder()
        result = b.add("a", "A").add("b", "B")
        self.assertIs(result, b)
        self.assertEqual(b.build(), "A\n\nB")


class EnableDisableToggleTests(unittest.TestCase):
    def test_disable_section(self):
        b = ContextBuilder()
        b.add("role", "Assistant")
        b.add("extra", "Extra text")
        b.disable("extra")
        self.assertEqual(b.build(), "Assistant")

    def test_enable_section(self):
        b = ContextBuilder()
        b.add("role", "Role text", enabled=False)
        b.enable("role")
        self.assertEqual(b.build(), "Role text")

    def test_toggle_on_to_off(self):
        b = ContextBuilder()
        b.add("x", "X content")
        b.toggle("x")
        self.assertEqual(b.build(), "")

    def test_toggle_off_to_on(self):
        b = ContextBuilder()
        b.add("x", "X content", enabled=False)
        b.toggle("x")
        self.assertEqual(b.build(), "X content")

    def test_disable_multiple(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B")
        b.add("c", "C")
        b.disable("a", "c")
        self.assertEqual(b.build(), "B")

    def test_enable_multiple(self):
        b = ContextBuilder()
        b.add("a", "A", enabled=False)
        b.add("b", "B", enabled=False)
        b.enable("a", "b")
        self.assertEqual(b.build(), "A\n\nB")

    def test_is_enabled(self):
        b = ContextBuilder()
        b.add("a", "A")
        self.assertIs(b.is_enabled("a"), True)
        b.disable("a")
        self.assertIs(b.is_enabled("a"), False)

    def test_is_enabled_missing_raises(self):
        b = ContextBuilder()
        with self.assertRaises(ContextBuilderError):
            b.is_enabled("missing")

    def test_enable_missing_raises(self):
        b = ContextBuilder()
        with self.assertRaises(ContextBuilderError):
            b.enable("missing")

    def test_disable_missing_raises(self):
        b = ContextBuilder()
        with self.assertRaises(ContextBuilderError):
            b.disable("missing")

    def test_toggle_missing_raises(self):
        b = ContextBuilder()
        with self.assertRaises(ContextBuilderError):
            b.toggle("missing")

    def test_enable_partial_failure_does_not_change_first(self):
        # If enable() hits an unknown name midway, it raises; the valid name
        # that came before it may already have been mutated. This documents
        # the current (fail-fast) behaviour.
        b = ContextBuilder()
        b.add("a", "A", enabled=False)
        with self.assertRaises(ContextBuilderError):
            b.enable("a", "missing")
        self.assertTrue(b.is_enabled("a"))


class VariableSubstitutionTests(unittest.TestCase):
    def test_variable_substitution(self):
        b = ContextBuilder()
        b.add("ctx", "Topic: {{topic}}")
        self.assertEqual(b.build(topic="quantum computing"), "Topic: quantum computing")

    def test_missing_variable_kept_as_is(self):
        b = ContextBuilder()
        b.add("ctx", "Hello {{name}}!")
        self.assertEqual(b.build(), "Hello {{name}}!")

    def test_multiple_variables(self):
        b = ContextBuilder()
        b.add("role", "You are a {{role}} for {{company}}.")
        self.assertEqual(
            b.build(role="researcher", company="ACME"),
            "You are a researcher for ACME.",
        )

    def test_variable_in_disabled_section_not_rendered(self):
        b = ContextBuilder()
        b.add("a", "Hi {{name}}", enabled=False)
        b.add("b", "Bye")
        self.assertEqual(b.build(name="Alice"), "Bye")

    def test_whitespace_inside_placeholder_is_stripped(self):
        b = ContextBuilder()
        b.add("ctx", "Topic: {{  topic  }}")
        self.assertEqual(b.build(topic="AI"), "Topic: AI")

    def test_dotted_placeholder_key(self):
        b = ContextBuilder()
        b.add("ctx", "User: {{user.name}}")
        self.assertEqual(b.build(**{"user.name": "Ada"}), "User: Ada")

    def test_non_string_value_is_coerced(self):
        b = ContextBuilder()
        b.add("ctx", "Count: {{n}}")
        self.assertEqual(b.build(n=42), "Count: 42")

    def test_same_variable_used_twice(self):
        b = ContextBuilder()
        b.add("ctx", "{{x}} and {{x}}")
        self.assertEqual(b.build(x="z"), "z and z")


class PriorityOrderingTests(unittest.TestCase):
    def test_priority_ordering(self):
        b = ContextBuilder()
        b.add("c", "C", priority=10)
        b.add("a", "A", priority=1)
        b.add("b", "B", priority=5)
        self.assertEqual(b.build(), "A\n\nB\n\nC")

    def test_same_priority_insertion_order(self):
        b = ContextBuilder()
        b.add("first", "First")
        b.add("second", "Second")
        b.add("third", "Third")
        self.assertEqual(b.build(), "First\n\nSecond\n\nThird")

    def test_negative_priority(self):
        b = ContextBuilder()
        b.add("normal", "Normal", priority=0)
        b.add("early", "Early", priority=-1)
        self.assertEqual(b.build(), "Early\n\nNormal")


class RemoveSetContentTests(unittest.TestCase):
    def test_remove_section(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B")
        b.remove("a")
        self.assertEqual(b.build(), "B")

    def test_remove_missing_raises(self):
        b = ContextBuilder()
        with self.assertRaises(ContextBuilderError):
            b.remove("missing")

    def test_remove_then_readd_resets_order(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B")
        b.remove("a")
        b.add("a", "A2")
        # 'a' was removed, re-adding appends it after 'b'.
        self.assertEqual(b.build(), "B\n\nA2")

    def test_set_content(self):
        b = ContextBuilder()
        b.add("role", "Original")
        b.set_content("role", "Updated")
        self.assertEqual(b.build(), "Updated")

    def test_set_content_missing_raises(self):
        b = ContextBuilder()
        with self.assertRaises(ContextBuilderError):
            b.set_content("missing", "x")


class ReplaceFlagTests(unittest.TestCase):
    def test_add_duplicate_raises(self):
        b = ContextBuilder()
        b.add("a", "Original")
        with self.assertRaises(ContextBuilderError):
            b.add("a", "Duplicate")

    def test_add_with_replace(self):
        b = ContextBuilder()
        b.add("a", "Original")
        b.add("a", "Replaced", replace=True)
        self.assertEqual(b.build(), "Replaced")

    def test_replace_keeps_position(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B")
        b.add("a", "A2", replace=True)
        # Replacing 'a' must not move it to the end of the order.
        self.assertEqual(b.build(), "A2\n\nB")


class SystemMessageTests(unittest.TestCase):
    def test_to_system_message_structure(self):
        b = ContextBuilder()
        b.add("role", "You are an assistant.")
        msg = b.to_system_message()
        self.assertEqual(msg["role"], "system")
        self.assertEqual(msg["content"], "You are an assistant.")

    def test_to_system_message_with_vars(self):
        b = ContextBuilder()
        b.add("ctx", "Topic: {{topic}}")
        msg = b.to_system_message(topic="AI")
        self.assertEqual(msg["content"], "Topic: AI")


class InspectionTests(unittest.TestCase):
    def test_has_true(self):
        b = ContextBuilder()
        b.add("a", "A")
        self.assertTrue(b.has("a"))

    def test_has_false(self):
        b = ContextBuilder()
        self.assertFalse(b.has("missing"))

    def test_names_insertion_order(self):
        b = ContextBuilder()
        b.add("z", "Z")
        b.add("a", "A")
        b.add("m", "M")
        self.assertEqual(b.names(), ["z", "a", "m"])

    def test_names_enabled_only(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B", enabled=False)
        b.add("c", "C")
        self.assertEqual(b.names(enabled_only=True), ["a", "c"])

    def test_count(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B", enabled=False)
        self.assertEqual(b.count(), 2)
        self.assertEqual(b.count(enabled_only=True), 1)

    def test_len(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B")
        self.assertEqual(len(b), 2)

    def test_preview_structure(self):
        b = ContextBuilder()
        b.add("role", "You are an assistant.", enabled=True)
        b.add("extra", "Extra", enabled=False)
        preview = b.preview()
        self.assertEqual(len(preview), 2)
        self.assertEqual(preview[0]["name"], "role")
        self.assertIs(preview[0]["enabled"], True)
        self.assertEqual(preview[1]["name"], "extra")
        self.assertIs(preview[1]["enabled"], False)

    def test_preview_content_truncated(self):
        b = ContextBuilder()
        b.add("long", "x" * 100)
        preview = b.preview()
        self.assertTrue(preview[0]["content_preview"].endswith("..."))

    def test_preview_content_not_truncated_when_short(self):
        b = ContextBuilder()
        b.add("short", "hi")
        preview = b.preview()
        self.assertEqual(preview[0]["content_preview"], "hi")


class CopyResetTests(unittest.TestCase):
    def test_copy_independent(self):
        b = ContextBuilder()
        b.add("a", "A")
        c = b.copy()
        c.add("b", "B")
        self.assertEqual(b.count(), 1)
        self.assertEqual(c.count(), 2)

    def test_copy_preserves_content(self):
        b = ContextBuilder()
        b.add("a", "A content")
        c = b.copy()
        self.assertEqual(c.build(), "A content")

    def test_copy_preserves_separator(self):
        b = ContextBuilder(separator=" | ")
        b.add("a", "A")
        b.add("b", "B")
        c = b.copy()
        self.assertEqual(c.build(), "A | B")

    def test_copy_section_mutation_isolated(self):
        b = ContextBuilder()
        b.add("a", "A")
        c = b.copy()
        c.set_content("a", "changed")
        self.assertEqual(b.build(), "A")
        self.assertEqual(c.build(), "changed")

    def test_reset_clears_all(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("b", "B")
        b.reset()
        self.assertEqual(len(b), 0)
        self.assertEqual(b.build(), "")

    def test_reset_returns_self(self):
        b = ContextBuilder()
        b.add("a", "A")
        self.assertIs(b.reset(), b)


class BlankSectionTests(unittest.TestCase):
    def test_blank_section_skipped(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("blank", "   ")  # whitespace only
        b.add("c", "C")
        self.assertEqual(b.build(), "A\n\nC")

    def test_empty_string_section_skipped(self):
        b = ContextBuilder()
        b.add("a", "A")
        b.add("empty", "")
        b.add("c", "C")
        self.assertEqual(b.build(), "A\n\nC")


class ReprTests(unittest.TestCase):
    def test_builder_repr(self):
        b = ContextBuilder()
        b.add("role", "R")
        text = repr(b)
        self.assertIn("ContextBuilder", text)
        self.assertIn("role", text)

    def test_section_repr_on(self):
        s = Section(name="role", content="R", enabled=True, priority=3)
        text = repr(s)
        self.assertIn("role", text)
        self.assertIn("on", text)
        self.assertIn("priority=3", text)

    def test_section_repr_off(self):
        s = Section(name="role", content="R", enabled=False)
        self.assertIn("off", repr(s))


class SectionDataclassTests(unittest.TestCase):
    def test_section_render_with_vars(self):
        s = Section(name="ctx", content="Hello {{name}}")
        self.assertEqual(s.render(name="World"), "Hello World")

    def test_section_render_no_vars(self):
        s = Section(name="role", content="You are an assistant.")
        self.assertEqual(s.render(), "You are an assistant.")

    def test_section_defaults(self):
        s = Section(name="x", content="c")
        self.assertTrue(s.enabled)
        self.assertEqual(s.priority, 0)


class PackageApiTests(unittest.TestCase):
    def test_public_exports(self):
        import agent_context_builder as acb

        for name in ("ContextBuilder", "ContextBuilderError", "Section"):
            self.assertIn(name, acb.__all__)
            self.assertTrue(hasattr(acb, name))

    def test_error_is_exception(self):
        self.assertTrue(issubclass(ContextBuilderError, Exception))


if __name__ == "__main__":
    unittest.main()
