# Obsidian Memory Backend — Design Spec

**Status:** Proposal — 2026-03-07
**Scope:** `src/memory/`, `src/config/schema.rs`, `src/memory/backend.rs`, `src/memory/mod.rs`
**Risk tier:** Medium (new backend behind config key, no existing behavior changed)

---

## 1. Problem

ZeroClaw's existing memory backends store entries in opaque formats:
- SQLite (`brain.db`) — fast, hybrid search, but binary and not human-browsable
- Markdown (`MEMORY.md` + `memory/*.md`) — human-readable, but append-only and unsearchable at scale
- Snapshot (`MEMORY_SNAPSHOT.md`) — read-only soul backup, not a live store

None of these expose the agent's memory as a navigable, editable knowledge graph.
Obsidian vaults are already used for this purpose in the wider ecosystem.
The Obsidian 1.12 CLI makes the vault queryable without filesystem scanning,
giving ~70,000x token reduction for graph queries over raw file reads.

---

## 2. Goal

Add `ObsidianMemory` as a first-class `Memory` backend (`backend = "obsidian"`) that:

- Stores each `MemoryEntry` as a Markdown note in an Obsidian vault
- Uses `[[wiki-links]]` in note bodies to encode relationships between entries
- Routes all reads and searches through the Obsidian CLI (`obsidian search:context`, `obsidian read`)
- Routes writes through `obsidian create` (with filesystem fallback for delete — CLI has no delete)
- Fails fast when Obsidian is not running rather than silently degrading
- Requires no changes to the `Memory` trait or the agent orchestration layer

### Non-goals

- Obsidian plugin development
- MCP-based integration (this spec uses the CLI only)
- Replacing SQLite as the default backend
- Headless/server deployment (Obsidian 1.12 CLI requires a running app instance)
- Embedding/vector search (Obsidian's own index is keyword-based; add later if needed)
- The `Productivity / Obsidian` gateway integration (`IntegrationStatus::ComingSoon` in
  `src/integrations/registry.rs:522`) — that is a separate channel/tool surface for
  reading and writing the user's notes on their behalf. This spec covers only the
  agent-internal memory backend. Both can coexist; neither blocks the other.

---

## 3. Architecture Fit

### 3.1 Precedents in codebase

| Pattern | Where | What it teaches |
|---|---|---|
| External CLI backend | `src/memory/lucid.rs` | CLI invocation, timeout, failure cooldown, local fallback |
| Nested config subsection | `QdrantConfig` in `schema.rs:2032` | `[memory.qdrant]` sub-table pattern to follow |
| `MemoryBackendKind` enum | `src/memory/backend.rs:1` | Add `Obsidian` variant here |
| Factory wiring | `src/memory/mod.rs:55` | Add `MemoryBackendKind::Obsidian` match arm |
| Profile metadata | `src/memory/backend.rs:87` | Add `OBSIDIAN_PROFILE` constant |

### 3.2 Key constraint

The Obsidian CLI requires the Obsidian desktop app to be running.
There is no headless mode in 1.12. `health_check()` must verify this via
`obsidian version`. If the app is not running, all operations fail with an
explicit error — no silent fallback to filesystem scanning.

This is different from `LucidMemory`, which falls back to SQLite.
`ObsidianMemory` is a standalone backend; users who need fallback should
configure `lucid` or `sqlite` separately and switch via config.

---

## 4. Config Schema Changes

### 4.1 New subsection: `ObsidianConfig`

Add to `src/config/schema.rs` alongside `QdrantConfig` (line ~2032):

```rust
/// Configuration for Obsidian vault memory backend (`[memory.obsidian]`).
/// Used when `[memory].backend = "obsidian"`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ObsidianConfig {
    /// Vault name as it appears in Obsidian (required).
    /// Used as the `vault="..."` parameter in all CLI calls.
    /// Falls back to `ZEROCLAW_OBSIDIAN_VAULT` env var if not set.
    #[serde(default)]
    pub vault: Option<String>,

    /// Absolute path to the vault directory on disk (required).
    /// Used only for `forget()` (filesystem delete) and directory creation.
    /// Falls back to `ZEROCLAW_OBSIDIAN_VAULT_PATH` env var if not set.
    #[serde(default)]
    pub vault_path: Option<String>,

    /// Path to the `obsidian` binary. Default: `"obsidian"` (assumes PATH).
    #[serde(default = "default_obsidian_cmd")]
    pub cmd: String,

    /// Timeout in ms for CLI read/search operations. Default: 2000.
    #[serde(default = "default_obsidian_timeout_ms")]
    pub timeout_ms: u64,
}

fn default_obsidian_cmd() -> String { "obsidian".into() }
fn default_obsidian_timeout_ms() -> u64 { 2_000 }

impl Default for ObsidianConfig {
    fn default() -> Self {
        Self {
            vault: None,
            vault_path: None,
            cmd: default_obsidian_cmd(),
            timeout_ms: default_obsidian_timeout_ms(),
        }
    }
}
```

### 4.2 Add `obsidian` field to `MemoryConfig`

In `MemoryConfig` (line ~2143), after the `qdrant` field:

```rust
/// Configuration for Obsidian vault memory backend.
/// Only used when `backend = "obsidian"`.
#[serde(default)]
pub obsidian: ObsidianConfig,
```

### 4.3 User-facing config example

```toml
[memory]
backend = "obsidian"

[memory.obsidian]
vault = "ZeroClaw"
vault_path = "/Users/you/vaults/ZeroClaw"
# cmd = "obsidian"          # default, assumes PATH
# timeout_ms = 2000         # default
```

Both `vault` and `vault_path` are required at runtime (not at parse time).
Resolution order: config field → env var → explicit error at first use.

---

## 5. Backend Registration

### 5.1 `src/memory/backend.rs`

Add variant to `MemoryBackendKind`:
```rust
Obsidian,
```

Add profile constant:
```rust
const OBSIDIAN_PROFILE: MemoryBackendProfile = MemoryBackendProfile {
    key: "obsidian",
    label: "Obsidian Vault — wiki-linked knowledge graph via Obsidian 1.12+ CLI",
    auto_save_default: true,
    uses_sqlite_hygiene: false,
    sqlite_based: false,
    optional_dependency: true,  // requires Obsidian app to be running
};
```

Add to `classify_memory_backend` match arm:
```rust
"obsidian" => MemoryBackendKind::Obsidian,
```

Add to `memory_backend_profile` match arm:
```rust
MemoryBackendKind::Obsidian => OBSIDIAN_PROFILE,
```

`SELECTABLE_MEMORY_BACKENDS` is intentionally not updated — Obsidian is
opt-in via explicit config, not surfaced in onboarding selection.

### 5.2 `src/memory/mod.rs`

In `create_memory_with_storage_and_routes`, add before the Qdrant block:

```rust
if matches!(backend_kind, MemoryBackendKind::Obsidian) {
    let vault = config.obsidian.vault.clone()
        .or_else(|| std::env::var("ZEROCLAW_OBSIDIAN_VAULT").ok())
        .filter(|s| !s.trim().is_empty())
        .context("Obsidian memory backend requires vault name in [memory.obsidian].vault or ZEROCLAW_OBSIDIAN_VAULT")?;
    let vault_path = config.obsidian.vault_path.clone()
        .or_else(|| std::env::var("ZEROCLAW_OBSIDIAN_VAULT_PATH").ok())
        .filter(|s| !s.trim().is_empty())
        .context("Obsidian memory backend requires vault path in [memory.obsidian].vault_path or ZEROCLAW_OBSIDIAN_VAULT_PATH")?;
    tracing::info!("📓 Obsidian memory backend configured (vault: {vault})");
    return Ok(Box::new(ObsidianMemory::new(
        vault,
        vault_path,
        &config.obsidian.cmd,
        config.obsidian.timeout_ms,
    )));
}
```

Add to `pub use` block:
```rust
pub use obsidian::ObsidianMemory;
```

Also add `pub mod obsidian;` to the module list.

---

## 6. `ObsidianMemory` Implementation

**File:** `src/memory/obsidian.rs`

### 6.1 Struct

```rust
pub struct ObsidianMemory {
    vault_name: String,
    vault_path: PathBuf,
    cmd: String,
    timeout: Duration,
}
```

No `Mutex` needed — all state lives in the vault files.

### 6.2 CLI invocation contract

All CLI calls follow the pattern:

```
obsidian vault="<name>" <command> <param>="<value>" ...
```

Timeout is applied to every call via `tokio::time::timeout`.
On timeout or non-zero exit: return `Err`, do not swallow.

### 6.3 Vault note format

Each note lives at `<vault_path>/<category>/<sanitized_key>.md`.
Sanitization: replace any character that is not `[a-zA-Z0-9_-]` with `_`.

Note structure:

```markdown
---
id: <uuid-v4>
key: <original_key>
category: core | daily | conversation | <custom>
timestamp: <rfc3339>
session_id: "<sid>" | ~
---

<content body>

## Links
- [[related_key_a]]
- [[related_key_b]]
```

The `## Links` section is derived from `[[...]]` patterns found anywhere in
the content body. It is mirrored, not de-duplicated with inline mentions.

### 6.4 Method contracts

#### `store(key, content, category, session_id)`

**Write path is filesystem-direct, not `obsidian create`.**

The CLI `create` command silently fails on multiline content passed via shell
arguments (confirmed bug as of 1.12 — file left unchanged with exit 0).
All notes contain multiline frontmatter, so `create` is unreliable for this
use case. See: [CLI create --overwrite: Support stdin / file source for multiline content](https://forum.obsidian.md/t/cli-create-overwrite-support-stdin-input-and-file-source-for-multiline-content/111071)

Correct approach:
1. Resolve note path: `<vault_path>/<category>/<key>.md`
2. Ensure category subdirectory exists (`tokio::fs::create_dir_all`)
3. Extract `[[wiki-links]]` from content
4. Render full note (frontmatter + body + Links section)
5. Write via `tokio::fs::write` (atomic overwrite — no pre-delete needed)
6. Obsidian's file watcher picks up the change and re-indexes within seconds

The `obsidian create` command is not used. Obsidian's internal index stays
consistent because the file watcher monitors the vault directory continuously.

#### `recall(query, limit, session_id)`

**Use `format=json` for reliable output parsing.**

`search:context` default (text) output is grep-style `path:line_number: text`
(confirmed format: e.g. `Start here.md:1: Hi, welcome to Obsidian! TODO`).
This is parseable but fragile against filenames containing colons.
Use `format=json` which is stable and structured.
See: [Show search query results in terminal with CLI](https://forum.obsidian.md/t/show-search-query-results-in-terminal-with-cli/111935)

1. Call `obsidian vault="..." search:context query="<query>" limit=<limit> format=json`
2. Deserialize JSON array; each element contains `path` and matched `lines`
3. For each hit: call `obsidian vault="..." read file="<path>"` to get full note
4. Parse frontmatter → `MemoryEntry`
5. Filter by `session_id` if provided
6. Score by match frequency across matched lines
7. Sort descending by score, return up to `limit`

#### `get(key)`

Iterate `[Core, Daily, Conversation]` category subdirs in order:
1. Call `obsidian vault="..." read file="<category/key>"`
2. Parse and return on first hit
3. Return `Ok(None)` if no category matches

Custom category keys are not probed — callers that stored with a custom
category must use `list()` to locate them.

#### `list(category, session_id)`

1. Call `obsidian vault="..." search:context query="category: <cat>" limit=1000`
   (or `query="id:"` for all categories)
2. For each path hit: call `obsidian read` and parse
3. Filter by session if provided
4. Return all matching entries

#### `forget(key)`

CLI has no delete command. Iterate category subdirs, remove via
`tokio::fs::remove_file`. Return `Ok(true)` on first removal, `Ok(false)` if
not found.

Note: `store()` also writes via filesystem (see Q2 resolution above), so
`forget()` is not the only method that bypasses the CLI. The CLI is used
exclusively for reads (`search:context`, `read`) and health checks.

#### `count()`

Call `obsidian vault="..." search query="id:" limit=100000 format=paths`.
Parse output (one `.md` path per line). Return line count.

`search` with `format=paths` is cheapest — no content or line numbers loaded.

#### `health_check()`

Call `obsidian vault="..." version` with a short timeout (500ms).
Return `true` if exit 0, `false` otherwise.

A failing health check does NOT trigger an automatic fallback.
The agent runtime surfaces this as a backend-unavailable error.

---

## 7. Graph-Aware Recall

BFS over `[[wiki-links]]` is not part of the `Memory` trait.
It is exposed as a standalone function in `src/memory/obsidian.rs`:

```rust
pub async fn recall_graph(
    mem: &ObsidianMemory,
    seed_query: &str,
    depth: usize,
    limit_per_hop: usize,
) -> anyhow::Result<Vec<MemoryEntry>>
```

This function:
1. Calls `mem.recall(seed_query, limit_per_hop, None)` for seed entries
2. Extracts `[[links]]` from each entry's content
3. Calls `mem.get(link_key)` for each linked key
4. BFS-traverses up to `depth` hops, deduplicating by key
5. Returns all visited entries in BFS order

This is a ZeroClaw-level utility; tool implementations or the agent
orchestration layer can call it when graph traversal is explicitly requested.

---

## 8. Error Handling

| Condition | Behavior |
|---|---|
| Obsidian not running | `health_check()` returns false; `cli()` returns `Err` immediately |
| CLI timeout | `Err("obsidian CLI timed out after Nms")` |
| CLI non-zero exit | `Err("obsidian CLI error: <stderr>")` |
| `vault` not configured | `bail!` at factory construction (not at call site) |
| `vault_path` not configured | `bail!` at factory construction |
| `forget()` on unknown key | `Ok(false)` — not an error |
| `get()` on unknown key | `Ok(None)` — not an error |
| Output parse failure | Log warning, skip entry, continue |

No silent fallback to filesystem scanning. If the CLI is unavailable,
operations fail with an actionable error message.

---

## 9. Rollback

This is an additive change behind a new config key. Rollback is:

1. Change `[memory] backend = "obsidian"` back to `"sqlite"` or `"markdown"`
2. No data migration needed — vault files remain on disk unchanged
3. Remove `src/memory/obsidian.rs` and revert the four touch points:
   - `src/memory/mod.rs` (module declaration + factory arm + use)
   - `src/memory/backend.rs` (enum variant + profile + classify/profile match arms)
   - `src/config/schema.rs` (`ObsidianConfig` struct + `obsidian` field in `MemoryConfig`)

No existing backends are modified.

---

## 10. Testing Plan

Tests live in `src/memory/obsidian.rs` under `#[cfg(all(test, unix))]`,
following the `LucidMemory` test pattern of writing fake CLI scripts.

| Test | Method |
|---|---|
| `obsidian_name_returns_backend_key` | unit |
| `store_creates_note_with_frontmatter` | fake `obsidian` script that echoes input |
| `recall_parses_search_context_output` | unit (parse function only, no subprocess) |
| `get_returns_none_for_unknown_key` | fake script that exits 1 |
| `forget_removes_file_from_disk` | temp dir + real fs |
| `count_parses_path_list` | unit (parse function) |
| `health_check_true_when_cli_succeeds` | fake script exits 0 |
| `health_check_false_when_cli_fails` | fake script exits 1 |
| `factory_rejects_missing_vault_name` | unit |
| `factory_rejects_missing_vault_path` | unit |
| `recall_filters_by_session_id` | fake script + parse |
| `wiki_link_extraction_handles_edge_cases` | unit (empty, nested, malformed) |

No integration tests against a live Obsidian instance are required to merge.
Live vault tests are opt-in via `OBSIDIAN_VAULT` and `OBSIDIAN_VAULT_PATH`
env vars in a separate test binary or example.

---

## 11. Migration

### Existing `markdown` or `sqlite` → `obsidian`

No automated migration tool is scoped here.
The recommended path:

1. Set `backend = "obsidian"` with vault config
2. Run `zeroclaw memory migrate --from markdown --to obsidian` (future work)
   or manually export existing entries and `store` them via the new backend
3. The vault can be opened in Obsidian immediately after first `store` call

### `obsidian` → `sqlite` (downgrade)

1. Change `backend = "sqlite"` (or any other backend)
2. Vault files remain intact; no data loss
3. Re-import if desired via a future migration tool

---

## 12. Open Questions

### Resolved

1. **`create` behavior on existing note** ✓
   `obsidian create` without flags silently leaves the file unchanged (does not
   overwrite). An `overwrite` flag exists but is moot: see Q2. Write path is
   filesystem-direct for all notes.
   Source: [WenHaoFree CLI guide](https://blog.wenhaofree.com/en/posts/articles/obsidian-1-12-cli-ultimate-guide/)

2. **Multiline content in CLI params** ✓ — confirmed bug, design changed
   `obsidian create content="..."` silently fails on multiline content passed
   via shell arguments (exit 0, file unchanged). This affects all notes since
   frontmatter requires newlines. Resolution: write all notes via
   `tokio::fs::write`; rely on Obsidian's file watcher for indexing. The CLI
   is not used for writes at all.
   Source: [CLI create --overwrite: Support stdin / file source for multiline content](https://forum.obsidian.md/t/cli-create-overwrite-support-stdin-input-and-file-source-for-multiline-content/111071)

3. **`search:context` output format** ✓
   Confirmed grep-style: `path:line_number: text` (e.g.
   `Start here.md:1: Hi, welcome to Obsidian! TODO`). Fragile for filenames
   with colons. Resolution: use `format=json` for all `search:context` calls.
   Available output formats: `json`, `csv`, `md`, `paths`, `yaml`, `tree`, `tsv`.
   Source: [Show search query results in terminal with CLI](https://forum.obsidian.md/t/show-search-query-results-in-terminal-with-cli/111935)

### Still open

4. **Sanitization collision**: Two keys that sanitize to the same filename
   (e.g. `user-tz` and `user_tz`) silently overwrite each other on disk.
   Decision needed: reject at `store()` time with an explicit error, or use
   a collision-resistant scheme (e.g. suffix with a short hash when collision
   detected). Recommend: explicit error — consistent with fail-fast principle.

5. **Custom categories and `get()`**: `get(key)` probes only `Core`, `Daily`,
   `Conversation`. A key stored under `Custom("projects")` is invisible to
   `get()` and requires `list()`. This is intentional (avoid unbounded dir
   scans) but diverges from other backends where `get()` is universal.
   Decision needed: document as known limitation, or add a configurable
   category scan list to `ObsidianConfig`.

---

## 13. Sources

- [Obsidian CLI — Official Help](https://help.obsidian.md/cli)
- [Obsidian 1.12 CLI Ultimate Guide — WenHaoFree](https://blog.wenhaofree.com/en/posts/articles/obsidian-1-12-cli-ultimate-guide/)
- [The Obsidian CLI: Complete Guide — Frank Anaya PKM](https://frankanaya.com/obsidian-cli/)
- [CLI create --overwrite: Support stdin / file source for multiline content — Obsidian Forum](https://forum.obsidian.md/t/cli-create-overwrite-support-stdin-input-and-file-source-for-multiline-content/111071)
- [Show search query results in terminal with CLI — Obsidian Forum](https://forum.obsidian.md/t/show-search-query-results-in-terminal-with-cli/111935)
- [Obsidian CLI: Why Your AI Agent Just Got 70,000× Cheaper to Run — Prokopov](https://prokopov.me/posts/obsidian-cli-changes-everything-for-ai-agents/)
- [Obsidian 1.12.2 Desktop Changelog — Obsidian](https://obsidian.md/changelog/2026-02-18-desktop-v1.12.2/)
- [GitHub: basicmachines-co/basic-memory](https://github.com/basicmachines-co/basic-memory)
- [GitHub: azuma520/obsidian-graph-query](https://github.com/azuma520/obsidian-graph-query)

---

## 14. Touch Points Summary

| File | Change |
|---|---|
| `src/memory/obsidian.rs` | New file — `ObsidianMemory` impl + `recall_graph` |
| `src/memory/mod.rs` | Add `pub mod obsidian`, `pub use obsidian::ObsidianMemory`, factory arm |
| `src/memory/backend.rs` | `MemoryBackendKind::Obsidian`, `OBSIDIAN_PROFILE`, `classify`, `profile` |
| `src/config/schema.rs` | `ObsidianConfig` struct, `obsidian` field in `MemoryConfig` |
| `docs/config-reference.md` | Document `[memory.obsidian]` keys |
| `examples/obsidian_memory.rs` | Already drafted — update imports to use `zeroclaw::memory::obsidian` |
