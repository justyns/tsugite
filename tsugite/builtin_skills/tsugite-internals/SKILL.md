---
name: tsugite-internals
description: Where Tsugite stores history, sessions, state, usage, secrets and config on disk, and where its docs are; load when locating or inspecting Tsugite's own data
jinja: false
---

# Tsugite Internals

Paths below are defaults. `$XDG_DATA_HOME` replaces `~/.local/share` and `$XDG_CONFIG_HOME` replaces `~/.config`. Storage layouts change between versions, so check a path exists before trusting this page.

## Storage (under `~/.local/share/tsugite/`)

| What | Path | Notes |
|---|---|---|
| History | `history/history.db` | SQLite. Tables `sessions` (one row per session) and `events` (one row per event, `data` is JSON). Override with `TSUGITE_HISTORY_DB`. |
| Daemon records | `daemon/daemon.db` | SQLite. One table per collection: `schedules`, `auth_tokens`, `webhooks`, `push_subscriptions`, `attention`, and others. Each row is `id` plus a JSON `data` column. |
| Legacy daemon files | `daemon/*.json` | Imported into `daemon.db` once and kept as backups. `daemon.db` is the source of truth. |
| Session state | `state/<session_id>/state.json` | The `state` dict agents keep between turns. |
| Usage | `usage/usage.db` | SQLite, table `usage`. Override with `TSUGITE_USAGE_DB`. |
| Secrets | `secrets/secrets.db` | Default path of the `sqlite` provider, which reads `path` from its config. The default provider reads environment variables; `file` reads one file per secret from its configured `path`. |
| Workspaces | `workspaces/<name>/` | |

The daemon's `state_dir` setting in `daemon.yaml` moves everything under `daemon/`.

Inspect a database read-only, for example `sqlite3 -readonly ~/.local/share/tsugite/history/history.db '.schema'`. `tsu history` and `tsu usage` read the same data through the CLI.

## Config (under `~/.config/tsugite/`)

| File | Holds |
|---|---|
| `config.json` | `default_model`, `model_aliases`, `default_base_agent`, `default_workspace`, `secrets`, `history`, `sandbox`, `executor`, `agent_paths`, `plugins` |
| `daemon.yaml` | Daemon agents, adapters, `state_dir` |

`tsu config show` prints the effective config, `tsu config list-aliases` lists model aliases, and `tsu config set` changes a key. The `Config` model in `tsugite/config.py` lists every key. `TSUGITE_SECRETS_BACKEND` overrides `secrets.provider`.

## Docs

Docs are at `<tsugite package dir>/docs` (in a source checkout, `docs/`). Read the file for the topic you need.
