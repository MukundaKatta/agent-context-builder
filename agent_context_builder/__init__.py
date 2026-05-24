"""
agent_context_builder: Compose a system prompt from named partial sections.

Register sections with names and ordering, then render them into a single
system prompt string or inject them into a messages list. Useful for building
modular system prompts (base + role + date + tools + constraints).
"""

import threading
from dataclasses import dataclass


@dataclass
class Section:
    name: str
    content: str
    order: int  # lower = rendered first; ties broken by registration order (insertion order)


class ContextBuilder:
    """Thread-safe builder for composing system prompts from named sections."""

    def __init__(self, separator: str = "\n\n") -> None:
        self._separator = separator
        self._lock = threading.RLock()
        # Maps name -> Section; preserves insertion order (Python 3.7+)
        self._sections: dict[str, Section] = {}
        # Track insertion sequence for tie-breaking within the same order value
        self._insert_seq: dict[str, int] = {}
        self._seq_counter = 0

    def add(self, name: str, content: str, order: int = 0) -> "ContextBuilder":
        """Register or update a named section. Returns self for chaining.

        If name already exists, overwrites content (and order if explicitly
        changed). Preserves original insertion order for tie-breaking purposes
        when the section already exists.
        """
        with self._lock:
            if name not in self._insert_seq:
                # New section: assign a fresh sequence number
                self._insert_seq[name] = self._seq_counter
                self._seq_counter += 1
            self._sections[name] = Section(name=name, content=content, order=order)
        return self

    def add_many(self, partials: dict[str, str], base_order: int = 0) -> "ContextBuilder":
        """Bulk add sections. All get the same base_order.

        Insertion order within the dict determines tie-breaking.
        Returns self for chaining.
        """
        with self._lock:
            for name, content in partials.items():
                self.add(name, content, order=base_order)
        return self

    def remove(self, name: str) -> bool:
        """Remove section by name. Returns True if it existed, False otherwise."""
        with self._lock:
            if name in self._sections:
                del self._sections[name]
                del self._insert_seq[name]
                return True
            return False

    def has(self, name: str) -> bool:
        """Return True if a section with the given name exists."""
        with self._lock:
            return name in self._sections

    def names(self) -> list[str]:
        """Return section names in render order (by order, then insertion order)."""
        with self._lock:
            sorted_sections = sorted(
                self._sections.values(),
                key=lambda s: (s.order, self._insert_seq[s.name]),
            )
            return [s.name for s in sorted_sections]

    def count(self) -> int:
        """Return number of registered sections."""
        with self._lock:
            return len(self._sections)

    def set_separator(self, sep: str) -> "ContextBuilder":
        """Change the join separator. Returns self for chaining."""
        with self._lock:
            self._separator = sep
        return self

    def render(self) -> str:
        """Join all non-empty sections in order with separator.

        Sections where content.strip() == "" are skipped.
        Returns empty string if no non-empty sections exist.
        """
        with self._lock:
            sep = self._separator
            sorted_sections = sorted(
                self._sections.values(),
                key=lambda s: (s.order, self._insert_seq[s.name]),
            )
            parts = [s.content for s in sorted_sections if s.content.strip() != ""]
            return sep.join(parts)

    def render_messages(self) -> list[dict]:
        """Return [{"role": "system", "content": render()}].

        Returns [] if render() is empty.
        """
        rendered = self.render()
        if not rendered:
            return []
        return [{"role": "system", "content": rendered}]

    def inject(self, messages: list[dict]) -> list[dict]:
        """Inject rendered system prompt into a messages list.

        Returns a NEW list (never mutates input).
        - If render() is empty: return a copy of messages unchanged.
        - If messages has role="system" at index 0: replace its content with
          render() + separator + existing_content.
        - If no system message at index 0: prepend {"role": "system", "content": render()}.
        """
        with self._lock:
            rendered = self.render()
            sep = self._separator

        if not rendered:
            return list(messages)

        result = list(messages)
        if result and result[0].get("role") == "system":
            existing = result[0].get("content", "")
            # Prepend our rendered content before existing system content
            merged = rendered + sep + existing if existing else rendered
            result[0] = {**result[0], "content": merged}
        else:
            result.insert(0, {"role": "system", "content": rendered})
        return result

    def snapshot(self) -> dict[str, str]:
        """Return a {name: content} copy of all current sections."""
        with self._lock:
            return {name: section.content for name, section in self._sections.items()}

    def clear(self) -> "ContextBuilder":
        """Remove all sections. Returns self for chaining."""
        with self._lock:
            self._sections.clear()
            self._insert_seq.clear()
            self._seq_counter = 0
        return self
