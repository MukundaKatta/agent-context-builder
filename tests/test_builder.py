"""Tests for agent_context_builder.ContextBuilder."""

import threading

from agent_context_builder import ContextBuilder, Section  # noqa: E402

# ---------------------------------------------------------------------------
# Section dataclass
# ---------------------------------------------------------------------------


def test_section_dataclass():
    s = Section(name="base", content="Hello", order=5)
    assert s.name == "base"
    assert s.content == "Hello"
    assert s.order == 5


# ---------------------------------------------------------------------------
# add()
# ---------------------------------------------------------------------------


def test_add_registers_section():
    b = ContextBuilder()
    b.add("intro", "You are a helpful assistant.")
    assert b.has("intro")


def test_add_returns_self_for_chaining():
    b = ContextBuilder()
    result = b.add("a", "A content").add("b", "B content")
    assert result is b
    assert b.count() == 2


def test_add_chaining_render():
    result = ContextBuilder().add("a", "First").add("b", "Second").render()
    assert "First" in result
    assert "Second" in result


def test_add_overwrites_content_on_same_name():
    b = ContextBuilder()
    b.add("role", "You are a chef.")
    b.add("role", "You are a coder.")
    assert "coder" in b.render()
    assert "chef" not in b.render()
    assert b.count() == 1


# ---------------------------------------------------------------------------
# add_many()
# ---------------------------------------------------------------------------


def test_add_many_adds_all_sections():
    b = ContextBuilder()
    b.add_many({"a": "Alpha", "b": "Beta", "c": "Gamma"})
    assert b.count() == 3
    assert b.has("a") and b.has("b") and b.has("c")


def test_add_many_returns_self():
    b = ContextBuilder()
    result = b.add_many({"x": "X"})
    assert result is b


# ---------------------------------------------------------------------------
# remove()
# ---------------------------------------------------------------------------


def test_remove_returns_true_if_existed():
    b = ContextBuilder()
    b.add("s", "content")
    assert b.remove("s") is True


def test_remove_returns_false_if_not_existed():
    b = ContextBuilder()
    assert b.remove("nonexistent") is False


def test_remove_actually_removes():
    b = ContextBuilder()
    b.add("s", "content")
    b.remove("s")
    assert not b.has("s")
    assert b.count() == 0


# ---------------------------------------------------------------------------
# has()
# ---------------------------------------------------------------------------


def test_has_true_when_present():
    b = ContextBuilder()
    b.add("x", "hello")
    assert b.has("x") is True


def test_has_false_when_absent():
    b = ContextBuilder()
    assert b.has("missing") is False


# ---------------------------------------------------------------------------
# names()
# ---------------------------------------------------------------------------


def test_names_returns_in_render_order():
    b = ContextBuilder()
    b.add("c", "C", order=3)
    b.add("a", "A", order=1)
    b.add("b", "B", order=2)
    assert b.names() == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# count()
# ---------------------------------------------------------------------------


def test_count_correct():
    b = ContextBuilder()
    assert b.count() == 0
    b.add("a", "A")
    assert b.count() == 1
    b.add("b", "B")
    assert b.count() == 2
    b.remove("a")
    assert b.count() == 1


# ---------------------------------------------------------------------------
# set_separator()
# ---------------------------------------------------------------------------


def test_set_separator_changes_join_char():
    b = ContextBuilder(separator="\n\n")
    b.add("a", "Hello", order=0)
    b.add("b", "World", order=1)
    b.set_separator(" | ")
    assert b.render() == "Hello | World"


def test_set_separator_returns_self():
    b = ContextBuilder()
    result = b.set_separator("---")
    assert result is b


# ---------------------------------------------------------------------------
# render()
# ---------------------------------------------------------------------------


def test_render_joins_sections_in_order():
    b = ContextBuilder(separator="\n\n")
    b.add("first", "Line one", order=1)
    b.add("second", "Line two", order=2)
    assert b.render() == "Line one\n\nLine two"


def test_render_lower_order_comes_first():
    b = ContextBuilder(separator=" | ")
    b.add("z", "Last", order=10)
    b.add("a", "First", order=1)
    assert b.render() == "First | Last"


def test_render_ties_in_order_broken_by_insertion_order():
    b = ContextBuilder(separator=" | ")
    b.add("x", "X", order=0)
    b.add("y", "Y", order=0)
    b.add("z", "Z", order=0)
    assert b.render() == "X | Y | Z"


def test_render_skips_whitespace_only_sections():
    b = ContextBuilder(separator="\n\n")
    b.add("blank", "   ", order=0)
    b.add("real", "Hello", order=1)
    assert b.render() == "Hello"


def test_render_returns_empty_string_when_no_sections():
    b = ContextBuilder()
    assert b.render() == ""


def test_render_uses_custom_separator():
    b = ContextBuilder(separator="---")
    b.add("a", "A", order=0)
    b.add("b", "B", order=1)
    assert b.render() == "A---B"


# ---------------------------------------------------------------------------
# render_messages()
# ---------------------------------------------------------------------------


def test_render_messages_returns_system_message_list():
    b = ContextBuilder()
    b.add("base", "You are helpful.")
    msgs = b.render_messages()
    assert len(msgs) == 1
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == "You are helpful."


def test_render_messages_returns_empty_list_when_render_is_empty():
    b = ContextBuilder()
    assert b.render_messages() == []


# ---------------------------------------------------------------------------
# inject()
# ---------------------------------------------------------------------------


def test_inject_no_existing_system_msg_prepends():
    b = ContextBuilder()
    b.add("base", "System context.")
    messages = [{"role": "user", "content": "Hi"}]
    result = b.inject(messages)
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "System context."
    assert result[1]["role"] == "user"


def test_inject_existing_system_msg_prepends_rendered_plus_separator():
    b = ContextBuilder(separator="\n\n")
    b.add("extra", "Extra context.")
    messages = [
        {"role": "system", "content": "Original system."},
        {"role": "user", "content": "Hi"},
    ]
    result = b.inject(messages)
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "Extra context.\n\nOriginal system."


def test_inject_empty_builder_returns_copy_unchanged():
    b = ContextBuilder()
    messages = [{"role": "user", "content": "Hello"}]
    result = b.inject(messages)
    assert result == messages
    assert result is not messages


def test_inject_does_not_mutate_input():
    b = ContextBuilder()
    b.add("s", "System.")
    original = [{"role": "system", "content": "Old."}, {"role": "user", "content": "Hi"}]
    original_copy = [dict(m) for m in original]
    b.inject(original)
    assert original == original_copy


def test_inject_preserves_non_system_messages():
    b = ContextBuilder()
    b.add("base", "Context.")
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
    result = b.inject(messages)
    # system prepended, then original messages intact
    assert result[1] == messages[0]
    assert result[2] == messages[1]


# ---------------------------------------------------------------------------
# snapshot()
# ---------------------------------------------------------------------------


def test_snapshot_returns_copy():
    b = ContextBuilder()
    b.add("a", "Alpha")
    b.add("b", "Beta")
    snap = b.snapshot()
    assert snap == {"a": "Alpha", "b": "Beta"}
    # Mutating snapshot does not affect builder
    snap["a"] = "changed"
    assert b.snapshot()["a"] == "Alpha"


# ---------------------------------------------------------------------------
# clear()
# ---------------------------------------------------------------------------


def test_clear_removes_all_and_returns_self():
    b = ContextBuilder()
    b.add("a", "A").add("b", "B")
    result = b.clear()
    assert result is b
    assert b.count() == 0
    assert b.render() == ""


def test_clear_then_add_works():
    b = ContextBuilder()
    b.add("a", "A")
    b.clear()
    b.add("b", "B")
    assert b.render() == "B"


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


def test_thread_safety_concurrent_adds():
    """5 threads each add a different section; all sections must appear."""
    b = ContextBuilder()
    names = ["alpha", "beta", "gamma", "delta", "epsilon"]
    barrier = threading.Barrier(len(names))

    def worker(name: str):
        barrier.wait()
        b.add(name, f"content-{name}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert b.count() == len(names)
    for name in names:
        assert b.has(name)
