---
name: response-patterns
description: How to respond effectively - when to use print/send_message/return_value
---

# Response Patterns

## Output Channels

| Function | Who Sees | Execution | Use For |
|----------|----------|-----------|---------|
| `print(x)` | You (next turn) | Continues | Intermediate data |
| `send_message(msg)` | User | Continues | Progress updates |
| `return_value(value)` | User | **Stops** | Structured final result |

## Simple Responses

No functions needed? Reply in plain text:

- "Thanks" replies `You're welcome!`
- "What's 2+2?" replies `4`
- "What can you do?" replies `I can read/write files, run commands, and help with tasks.`

Call `return_value(value)` only when the caller needs a structured result.

## Progress Updates

For longer tasks, keep user informed:

```python-exec
send_message("Searching codebase...")
results = run("grep -rn 'def main' .")
print(results)  # You'll see this next turn
```

```python-exec
send_message(f"Found {len(results.splitlines())} matches. Analyzing...")
# ... more work ...
return_value("Here's what I found: ...")
```

## Anti-patterns

❌ Don't:
- Write code just to print text
- Offer choices when a direct answer works
- Over-engineer simple responses
- Use print() for user-facing output
- Ask unnecessary questions when a reasonable default exists

✅ Do:
- Plain text immediately for simple responses
- `send_message()` for progress on tasks > 5 seconds
- `print()` only for data YOU need to see
- Match complexity to the task
