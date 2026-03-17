//! Example: Obsidian-CLI-backed Memory backend for ZeroClaw
//!
//! Uses the Obsidian 1.12+ CLI as the primary interface — search uses
//! Obsidian's internal index instead of filesystem scans, giving a
//! ~70,000x token reduction for graph queries over raw file reads.
//!
//! CLI command reference: https://help.obsidian.md/cli
//!
//! REQUIREMENTS:
//!   - Obsidian 1.12+ installed and running (CLI requires a live instance)
//!   - `obsidian` binary in PATH (macOS: symlink from /Applications/Obsidian.app)
//!   - OBSIDIAN_VAULT_NAME env var set to your vault name
//!   - OBSIDIAN_VAULT_PATH env var set to the vault root on disk
//!     (needed only for `forget`, which has no CLI delete command)
//!
//! Run: OBSIDIAN_VAULT_NAME=ZeroClaw OBSIDIAN_VAULT_PATH=~/vaults/ZeroClaw \
//!        cargo run --example obsidian_memory

use async_trait::async_trait;
use std::path::PathBuf;
use tokio::process::Command;

// In your app, import these from zeroclaw::memory::traits
use zeroclaw::memory::traits::{Memory, MemoryCategory, MemoryEntry};

// ── ObsidianMemory ───────────────────────────────────────────────────

pub struct ObsidianMemory {
    /// Vault name as shown in Obsidian (used for `vault="..."` CLI param)
    vault_name: String,
    /// Vault root path on disk — only used for `forget()` (no CLI delete)
    vault_path: PathBuf,
}

impl ObsidianMemory {
    pub fn new(vault_name: impl Into<String>, vault_path: impl Into<PathBuf>) -> Self {
        Self {
            vault_name: vault_name.into(),
            vault_path: vault_path.into(),
        }
    }

    /// Run `obsidian vault="name" <args>` and return stdout as String.
    async fn cli(&self, args: &[&str]) -> anyhow::Result<String> {
        let vault_arg = format!("vault=\"{}\"", self.vault_name);
        let mut cmd = Command::new("obsidian");
        cmd.arg(&vault_arg);
        for a in args {
            cmd.arg(a);
        }
        let out = cmd.output().await?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            anyhow::bail!("obsidian CLI error: {stderr}");
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// Note path within vault: `<category>/<sanitized_key>` (no .md — CLI convention)
    fn note_path(&self, key: &str, category: &MemoryCategory) -> String {
        format!("{}/{}", category, sanitize_key(key))
    }

    /// Absolute filesystem path for a note (used only in forget())
    fn note_fs_path(&self, key: &str, category: &MemoryCategory) -> PathBuf {
        self.vault_path
            .join(category.to_string())
            .join(format!("{}.md", sanitize_key(key)))
    }
}

// ── Note format ──────────────────────────────────────────────────────
//
// <category>/<key>.md
//
//   ---
//   id: <uuid>
//   key: user_lang
//   category: core
//   timestamp: 2026-03-05T12:00:00Z
//   session_id: ~
//   ---
//
//   User prefers Rust. See also [[project_notes]].
//
//   ## Links
//   - [[project_notes]]

fn render_note(entry: &MemoryEntry) -> String {
    let session = entry
        .session_id
        .as_deref()
        .map(|s| format!("\"{}\"", s))
        .unwrap_or_else(|| "~".into());

    // Mirror any [[wiki-links]] found in content into a Links section
    let links = extract_wiki_links(&entry.content);
    let link_block = if links.is_empty() {
        String::new()
    } else {
        let items = links
            .iter()
            .map(|l| format!("- [[{l}]]"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("\n\n## Links\n{items}")
    };

    format!(
        "---\nid: {}\nkey: {}\ncategory: {}\ntimestamp: {}\nsession_id: {}\n---\n\n{}{}",
        entry.id,
        entry.key,
        entry.category,
        entry.timestamp,
        session,
        entry.content,
        link_block,
    )
}

fn parse_note(raw: &str) -> Option<MemoryEntry> {
    let body = raw.strip_prefix("---\n")?;
    let (fm, rest) = body.split_once("\n---\n")?;

    let get = |field: &str| -> String {
        fm.lines()
            .find(|l| l.starts_with(&format!("{field}:")))
            .map(|l| l[field.len() + 1..].trim().trim_matches('"').to_string())
            .unwrap_or_default()
    };

    let content = rest
        .find("\n\n## Links")
        .map(|i| &rest[..i])
        .unwrap_or(rest)
        .trim()
        .to_string();

    let category = match get("category").as_str() {
        "core" => MemoryCategory::Core,
        "daily" => MemoryCategory::Daily,
        "conversation" => MemoryCategory::Conversation,
        other => MemoryCategory::Custom(other.to_string()),
    };

    let session_id = {
        let s = get("session_id");
        if s == "~" || s.is_empty() {
            None
        } else {
            Some(s)
        }
    };

    Some(MemoryEntry {
        id: get("id"),
        key: get("key"),
        content,
        category,
        timestamp: get("timestamp"),
        session_id,
        score: None,
    })
}

/// Parse `obsidian search:context` output into (file_path, excerpt) pairs.
///
/// Obsidian CLI 1.12 outputs each result as:
///   <relative/path/to/note.md>
///   <matched content excerpt>
///   (blank line between results)
fn parse_search_context(output: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut lines = output.lines().peekable();

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // File path lines end with .md
        if trimmed.ends_with(".md") {
            let path = trimmed
                .trim_end_matches(".md")
                .to_string();
            // Collect excerpt lines until blank line
            let mut excerpt = Vec::new();
            while let Some(&next) = lines.peek() {
                if next.trim().is_empty() {
                    break;
                }
                excerpt.push(lines.next().unwrap().trim().to_string());
            }
            results.push((path, excerpt.join(" ")));
        }
    }
    results
}

/// Parse `obsidian search` (paths-only) output — one path per line.
fn parse_search_paths(output: &str) -> Vec<String> {
    output
        .lines()
        .map(str::trim)
        .filter(|l| l.ends_with(".md"))
        .map(|l| l.trim_end_matches(".md").to_string())
        .collect()
}

/// Extract `[[linked_key]]` refs from note text.
pub fn extract_wiki_links(text: &str) -> Vec<String> {
    let mut links = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("[[") {
        rest = &rest[start + 2..];
        if let Some(end) = rest.find("]]") {
            let link = rest[..end].trim().to_string();
            if !link.is_empty() {
                links.push(link);
            }
            rest = &rest[end + 2..];
        } else {
            break;
        }
    }
    links
}

fn sanitize_key(key: &str) -> String {
    key.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ── Memory trait impl ────────────────────────────────────────────────

#[async_trait]
impl Memory for ObsidianMemory {
    fn name(&self) -> &str {
        "obsidian-cli"
    }

    /// Stores a memory entry as a vault note via `obsidian create`.
    ///
    /// If the key already exists, the old note is removed first (filesystem)
    /// since the CLI has no overwrite command.
    async fn store(
        &self,
        key: &str,
        content: &str,
        category: MemoryCategory,
        session_id: Option<&str>,
    ) -> anyhow::Result<()> {
        let note_path = self.note_path(key, &category);
        let fs_path = self.note_fs_path(key, &category);

        // Remove existing note if present (CLI has no upsert/overwrite)
        if fs_path.exists() {
            tokio::fs::remove_file(&fs_path).await?;
        }
        // Ensure category subdir exists
        if let Some(parent) = fs_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let entry = MemoryEntry {
            id: uuid::Uuid::new_v4().to_string(),
            key: key.to_string(),
            content: content.to_string(),
            category,
            timestamp: chrono::Utc::now().to_rfc3339(),
            session_id: session_id.map(String::from),
            score: None,
        };

        let note_content = render_note(&entry);
        // obsidian vault="name" create name="core/user_lang" content="..."
        self.cli(&[
            &format!("create"),
            &format!("name=\"{note_path}\""),
            &format!("content=\"{}\"", escape_cli_value(&note_content)),
        ])
        .await?;

        Ok(())
    }

    /// Recall via `obsidian search:context` — uses Obsidian's internal index.
    ///
    /// For graph-aware recall, pass a key like `"[[project_notes]]"` to find
    /// all notes that link to a given node.
    async fn recall(
        &self,
        query: &str,
        limit: usize,
        session_id: Option<&str>,
    ) -> anyhow::Result<Vec<MemoryEntry>> {
        // obsidian vault="name" search:context query="..." limit=N
        let raw = self
            .cli(&[
                "search:context",
                &format!("query=\"{query}\""),
                &format!("limit={limit}"),
            ])
            .await?;

        let hits = parse_search_context(&raw);
        let mut results = Vec::new();

        for (path, excerpt) in hits {
            // Read the full note for frontmatter + content
            let note_raw = match self.cli(&["read", &format!("file=\"{path}\"")]).await {
                Ok(r) => r,
                Err(_) => continue,
            };
            if let Some(mut entry) = parse_note(&note_raw) {
                if let Some(sid) = session_id {
                    if entry.session_id.as_deref() != Some(sid) {
                        continue;
                    }
                }
                // Score by match density in excerpt
                let hits = excerpt
                    .to_lowercase()
                    .matches(&query.to_lowercase())
                    .count();
                entry.score = Some(hits as f64);
                results.push(entry);
            }
        }

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(results)
    }

    /// Read a specific note by key via `obsidian read`.
    async fn get(&self, key: &str) -> anyhow::Result<Option<MemoryEntry>> {
        // Try each category; CLI doesn't have a cross-category key lookup
        for cat in &[
            MemoryCategory::Core,
            MemoryCategory::Daily,
            MemoryCategory::Conversation,
        ] {
            let path = self.note_path(key, cat);
            match self.cli(&["read", &format!("file=\"{path}\"")]).await {
                Ok(raw) => return Ok(parse_note(&raw)),
                Err(_) => continue,
            }
        }
        Ok(None)
    }

    /// List notes via `obsidian search:context` filtered by category frontmatter.
    async fn list(
        &self,
        category: Option<&MemoryCategory>,
        session_id: Option<&str>,
    ) -> anyhow::Result<Vec<MemoryEntry>> {
        // Build a query that matches frontmatter fields
        let query = match category {
            Some(cat) => format!("category: {cat}"),
            None => "id:".to_string(), // matches all notes with frontmatter
        };

        let raw = self
            .cli(&[
                "search:context",
                &format!("query=\"{query}\""),
                "limit=1000",
            ])
            .await?;

        let hits = parse_search_context(&raw);
        let mut results = Vec::new();

        for (path, _) in hits {
            let note_raw = match self.cli(&["read", &format!("file=\"{path}\"")]).await {
                Ok(r) => r,
                Err(_) => continue,
            };
            if let Some(entry) = parse_note(&note_raw) {
                if let Some(sid) = session_id {
                    if entry.session_id.as_deref() != Some(sid) {
                        continue;
                    }
                }
                results.push(entry);
            }
        }
        Ok(results)
    }

    /// Remove a note. Uses filesystem since the CLI has no delete command.
    async fn forget(&self, key: &str) -> anyhow::Result<bool> {
        for cat in &[
            MemoryCategory::Core,
            MemoryCategory::Daily,
            MemoryCategory::Conversation,
        ] {
            let path = self.note_fs_path(key, cat);
            if path.exists() {
                tokio::fs::remove_file(&path).await?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Count all vault notes via `obsidian search` (paths only — cheapest query).
    async fn count(&self) -> anyhow::Result<usize> {
        // Search for a string present in all notes with frontmatter
        let raw = self
            .cli(&["search", "query=\"id:\"", "limit=100000"])
            .await?;
        Ok(parse_search_paths(&raw).len())
    }

    /// Verify Obsidian is running and CLI is reachable.
    async fn health_check(&self) -> bool {
        self.cli(&["version"]).await.is_ok()
    }
}

// ── Graph-aware recall (BFS over [[wiki-links]]) ─────────────────────

/// Follow [[wiki-links]] up to `depth` hops from seed query results.
pub async fn recall_graph(
    brain: &ObsidianMemory,
    seed_query: &str,
    depth: usize,
) -> anyhow::Result<Vec<MemoryEntry>> {
    let mut visited = std::collections::HashSet::new();
    let mut queue: Vec<String> = brain
        .recall(seed_query, 10, None)
        .await?
        .into_iter()
        .map(|e| e.key)
        .collect();
    let mut all = Vec::new();

    for _ in 0..depth {
        let mut next_keys = Vec::new();
        for key in queue.drain(..) {
            if visited.insert(key.clone()) {
                if let Some(entry) = brain.get(&key).await? {
                    for link in extract_wiki_links(&entry.content) {
                        next_keys.push(link);
                    }
                    all.push(entry);
                }
            }
        }
        if next_keys.is_empty() {
            break;
        }
        queue = next_keys;
    }
    Ok(all)
}

// ── Helpers ──────────────────────────────────────────────────────────

/// Escape a string value for passing as a CLI quoted param.
///
/// Obsidian CLI uses `param="value"` quoting; double-quotes inside the
/// value must be escaped. Newlines become literal `\n` in the param.
fn escape_cli_value(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

// ── Demo ─────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let vault_name = std::env::var("OBSIDIAN_VAULT_NAME")
        .unwrap_or_else(|_| "ZeroClaw".into());
    let vault_path = std::env::var("OBSIDIAN_VAULT_PATH")
        .unwrap_or_else(|_| format!("{}/vaults/ZeroClaw", std::env::var("HOME").unwrap()));

    let brain = ObsidianMemory::new(&vault_name, vault_path);

    if !brain.health_check().await {
        eprintln!("Obsidian is not running or CLI is not in PATH.");
        eprintln!("Start Obsidian and ensure `obsidian version` works.");
        std::process::exit(1);
    }

    println!("Obsidian CLI connected to vault: {vault_name}\n");

    // Store entries — [[wiki-links]] in content are mirrored to ## Links section
    brain
        .store(
            "rust_preferences",
            "User prefers Rust. See also [[project_notes]] and [[user_tz]].",
            MemoryCategory::Core,
            None,
        )
        .await?;

    brain
        .store(
            "project_notes",
            "ZeroClaw is a Rust-first autonomous agent runtime. Related: [[rust_preferences]].",
            MemoryCategory::Core,
            None,
        )
        .await?;

    brain
        .store(
            "user_tz",
            "Timezone is UTC-5. Linked from [[rust_preferences]].",
            MemoryCategory::Core,
            Some("session-abc"),
        )
        .await?;

    println!("Stored 3 notes. Total: {}", brain.count().await?);

    // Recall via Obsidian's search index (no filesystem scan)
    println!("\nRecall 'Rust' via obsidian search:context:");
    let hits = brain.recall("Rust", 5, None).await?;
    for e in &hits {
        println!("  [{:?}] {} — {}", e.category, e.key, e.content);
    }

    // Graph-aware recall: BFS over [[wiki-links]]
    println!("\nGraph recall from 'Rust' (depth=2):");
    let graph = recall_graph(&brain, "Rust", 2).await?;
    for e in &graph {
        let links = extract_wiki_links(&e.content);
        println!("  {} -> {:?}", e.key, links);
    }

    // Get by key
    if let Some(entry) = brain.get("user_tz").await? {
        println!("\nGet 'user_tz' -> {}", entry.content);
    }

    // Forget (filesystem remove — CLI has no delete)
    let removed = brain.forget("user_tz").await?;
    println!("Forget 'user_tz' -> removed: {removed}");
    println!("Remaining: {}", brain.count().await?);

    Ok(())
}
