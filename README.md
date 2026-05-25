# agent-context-builder

Compose LLM system prompts from named, togglable sections with variable substitution. Zero dependencies.

## Install

```bash
pip install agent-context-builder
```

## Usage

```python
from agent_context_builder import ContextBuilder

builder = ContextBuilder()
builder.add("role", "You are a research assistant.")
builder.add("context", "Topic: {{topic}}")
builder.add("format", "Always start with 'Summary:'.")

# Build with variable substitution
prompt = builder.build(topic="quantum computing")
# "You are a research assistant.\n\nTopic: quantum computing\n\nAlways start with 'Summary:'."

# Enable/disable sections dynamically
builder.disable("context")
prompt = builder.build()
# "You are a research assistant.\n\nAlways start with 'Summary:'."
```

## API

```python
builder.add("name", "content", enabled=True, priority=0)
builder.disable("name")
builder.enable("name")
builder.toggle("name")
builder.set_content("name", "new content")
builder.remove("name")

builder.build(**kwargs)           # render to string
builder.to_system_message(**kwargs)  # {"role": "system", "content": ...}

builder.has("name")
builder.names(enabled_only=False)
builder.count(enabled_only=False)
builder.preview()
builder.copy()
builder.reset()
```

## Zero dependencies

Standard library only: `re`, `copy`, `dataclasses`. Nothing else.
