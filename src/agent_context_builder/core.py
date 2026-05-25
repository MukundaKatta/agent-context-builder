"""Compose LLM system prompts from named, togglable sections.

Zero dependencies — standard library only.
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


class ContextBuilderError(Exception):
    """Raised on invalid builder operations."""


_PLACEHOLDER = re.compile(r"\{\{(\s*[\w.]+\s*)\}\}")


def _fill(template: str, kwargs: dict[str, Any]) -> str:
    """Fill {{variable}} placeholders; leaves unknown placeholders intact."""
    def replace(m: re.Match) -> str:
        key = m.group(1).strip()
        return str(kwargs[key]) if key in kwargs else m.group(0)
    return _PLACEHOLDER.sub(replace, template)


@dataclass
class Section:
    """A single named section of a context/system prompt."""

    name: str
    content: str
    enabled: bool = True
    priority: int = 0  # lower = earlier in output

    def render(self, **kwargs: Any) -> str:
        return _fill(self.content, kwargs)

    def __repr__(self) -> str:
        status = "on" if self.enabled else "off"
        return f"Section({self.name!r}, [{status}], priority={self.priority})"


class ContextBuilder:
    """Build a system prompt from named, orderable, togglable sections.

    Example::

        builder = ContextBuilder()
        builder.add("role", "You are a research assistant.")
        builder.add("format", "Always start with 'Summary:'.")

        prompt = builder.build()
        # "You are a research assistant.\\n\\nAlways start with 'Summary:'."

        # Variable substitution
        builder.add("context", "Topic: {{topic}}")
        prompt = builder.build(topic="quantum computing")
    """

    def __init__(self, *, separator: str = "\n\n") -> None:
        self._sections: dict[str, Section] = {}
        self._order: list[str] = []  # insertion order
        self.separator = separator

    # ------------------------------------------------------------------
    # Adding / removing sections
    # ------------------------------------------------------------------

    def add(
        self,
        name: str,
        content: str,
        *,
        enabled: bool = True,
        priority: int = 0,
        replace: bool = False,
    ) -> "ContextBuilder":
        """Add a named section.

        Args:
            name: unique section name.
            content: section text; may contain {{variable}} placeholders.
            enabled: whether this section is included in build().
            priority: sections are sorted by priority (ascending), then insertion order.
            replace: if True, replace existing section; otherwise raise on duplicate.
        """
        if name in self._sections and not replace:
            raise ContextBuilderError(f"section {name!r} already exists; use replace=True to overwrite")
        if name not in self._order:
            self._order.append(name)
        self._sections[name] = Section(name=name, content=content, enabled=enabled, priority=priority)
        return self

    def remove(self, name: str) -> "ContextBuilder":
        """Remove a section by name."""
        if name not in self._sections:
            raise ContextBuilderError(f"section {name!r} not found")
        del self._sections[name]
        self._order.remove(name)
        return self

    def set_content(self, name: str, content: str) -> "ContextBuilder":
        """Update the content of an existing section."""
        if name not in self._sections:
            raise ContextBuilderError(f"section {name!r} not found")
        self._sections[name].content = content
        return self

    # ------------------------------------------------------------------
    # Enable / disable
    # ------------------------------------------------------------------

    def enable(self, *names: str) -> "ContextBuilder":
        for name in names:
            if name not in self._sections:
                raise ContextBuilderError(f"section {name!r} not found")
            self._sections[name].enabled = True
        return self

    def disable(self, *names: str) -> "ContextBuilder":
        for name in names:
            if name not in self._sections:
                raise ContextBuilderError(f"section {name!r} not found")
            self._sections[name].enabled = False
        return self

    def toggle(self, name: str) -> "ContextBuilder":
        if name not in self._sections:
            raise ContextBuilderError(f"section {name!r} not found")
        self._sections[name].enabled = not self._sections[name].enabled
        return self

    def is_enabled(self, name: str) -> bool:
        if name not in self._sections:
            raise ContextBuilderError(f"section {name!r} not found")
        return self._sections[name].enabled

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def _sorted_sections(self) -> list[Section]:
        """Return sections sorted by (priority, insertion order)."""
        indexed = {name: i for i, name in enumerate(self._order)}
        return sorted(
            self._sections.values(),
            key=lambda s: (s.priority, indexed.get(s.name, 0)),
        )

    def build(self, **kwargs: Any) -> str:
        """Render the system prompt.

        Args:
            **kwargs: variable values for {{placeholder}} substitution.

        Returns:
            Rendered prompt string with enabled sections joined by separator.
        """
        parts = []
        for section in self._sorted_sections():
            if section.enabled:
                rendered = section.render(**kwargs)
                if rendered.strip():
                    parts.append(rendered)
        return self.separator.join(parts)

    def to_system_message(self, **kwargs: Any) -> dict[str, str]:
        """Return an Anthropic/OpenAI-compatible system message dict."""
        return {"role": "system", "content": self.build(**kwargs)}

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def has(self, name: str) -> bool:
        return name in self._sections

    def names(self, *, enabled_only: bool = False) -> list[str]:
        """Return section names in render order."""
        sections = self._sorted_sections()
        if enabled_only:
            return [s.name for s in sections if s.enabled]
        return [s.name for s in sections]

    def preview(self) -> list[dict[str, Any]]:
        """Return list of section info dicts for inspection."""
        return [
            {
                "name": s.name,
                "enabled": s.enabled,
                "priority": s.priority,
                "content_preview": s.content[:80] + ("..." if len(s.content) > 80 else ""),
            }
            for s in self._sorted_sections()
        ]

    def count(self, *, enabled_only: bool = False) -> int:
        if enabled_only:
            return sum(1 for s in self._sections.values() if s.enabled)
        return len(self._sections)

    def copy(self) -> "ContextBuilder":
        """Return a deep copy of this builder."""
        new = ContextBuilder(separator=self.separator)
        new._sections = deepcopy(self._sections)
        new._order = list(self._order)
        return new

    def reset(self) -> "ContextBuilder":
        """Remove all sections."""
        self._sections.clear()
        self._order.clear()
        return self

    def __len__(self) -> int:
        return len(self._sections)

    def __repr__(self) -> str:
        return f"ContextBuilder(sections={self.names()})"
