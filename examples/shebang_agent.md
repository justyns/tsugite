#!/usr/bin/env -S tsu run --plain
---
name: shebang_agent
model: openai:gpt-4o-mini
tools: []
---
Answer the user's question in one sentence: {{ user_prompt }}

<!-- tsu:ignore -->
Run:
    chmod +x examples/shebang_agent.md
    ./examples/shebang_agent.md "What is a shebang?"
<!-- /tsu:ignore -->
