# Epilog

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [Español](README.es.md) | [Русский](README.ru.md)

**A single-file SQLite memory engine for AI agents with zero LLM calls on write, append-only auditability, and fail-closed multi-scope isolation.**

> **Naming:** Repository: `epilog` · Distribution package: `epilog-mem` · Python import: `import epilog` · CLI: `epilog` (`python3 -m epilog`)
>
> **Version:** `v1.3.0` · **Core dependencies:** None (Python 3.11+ stdlib + SQLite FTS5)

---

## 20-Line Quickstart (Zero API Keys)

Run from a local checkout (`pip install -e .` or directly from the repo root; PyPI distribution name: `epilog-mem`). This snippet exercises `v1.3.0`'s core primitives in-memory: `allowed_scopes` fail-closed isolation, `kinds` filtering, `approved`-only supersession with auditability by ID, and injectable `reference_mean` centering.

```python
from epilog import Stance, Store, center_corpus, hybrid_recall

store = Store(":memory:")
stance = Stance(store, actor="owner")
v1 = stance.remember(title="Deploy v1", body="Canary at 5%", kind="episode", chat="group:eng", anchor="deploy", anchors=("deploy", "canary"))
stance.review_episode(v1.id, "approved", reviewer="owner")
card = stance.remember(title="Deploy card", body="Profile card", kind="entity_card", chat="group:eng", anchors=("deploy", "canary"))
stance.review_episode(card.id, "approved", reviewer="owner")

# Unapproved draft & out-of-scope override never blind group:eng's v1
stance.remember(title="Deploy draft", body="Unreviewed", kind="episode", chat="group:eng", anchor="deploy", supersedes=v1.id, anchors=("deploy", "canary"))
priv = stance.remember(title="Deploy DM", body="Private override", kind="episode", chat="dm:owner", anchor="deploy", supersedes=v1.id, anchors=("deploy", "canary"))
stance.review_episode(priv.id, "approved", reviewer="owner")

print("group:eng:", [h.title for h in hybrid_recall(store, "deploy canary", allowed_scopes=["group:eng"], kinds=["episode"], auto_embed=False)])
print("both scopes:", [h.title for h in hybrid_recall(store, "deploy canary", allowed_scopes=["group:eng", "dm:owner"], kinds=["episode"], auto_embed=False)])
print("empty scope:", [h.title for h in hybrid_recall(store, "deploy canary", allowed_scopes=[], auto_embed=False)])
print("audit v1:", store.get_episode(v1.id)["title"])
centered, mean = center_corpus({"a": [1.0, 0.2], "b": [0.8, 0.4]}, reference_mean=[0.5, 0.5])
print("ref_mean:", mean, "a_centered:", [round(x, 3) for x in centered["a"]])
```

Output:

```text
group:eng: ['Deploy v1']
both scopes: ['Deploy DM']
empty scope: []
audit v1: Deploy v1
ref_mean: [0.5, 0.5] a_centered: [0.857, -0.514]
```

---

## Architecture Comparison

Comparison by architectural paradigm (structural properties only — no vendor-specific benchmarks):

| Metric | Epilog (`v1.3.0`) | External Graph/Vector + LLM-on-write stack | Plain Vector DB |
| --- | --- | --- | --- |
| **External services required** | **0** (stdlib + SQLite FTS5) | Typically 1+ external DB/graph services + LLM API | Typically 1+ vector DB/index services |
| **LLM call required on write** | **No** (deterministic write path) | Yes (extraction / consolidation on ingest) | No (embedding only) |
| **Offline / single-file portability** | **Yes** (single `.db` file, copy/backup as-is) | No (distributed state across services) | Depends on engine (often client-server or multi-file) |
| **Multi-scope isolation (incl. 1-hop graph)** | **Fail-closed** `allowed_scopes` + `kinds` across SQL, vectors, supersession, and 1-hop links (empty whitelist returns `[]`) | Application-dependent; graph hops require explicit edge/node scope enforcement | Metadata pre-filter only (no built-in link graph or supersession scoping) |
| **Append-only audit & retraction** | **Built-in** (`BEFORE UPDATE/DELETE` triggers, `approved` supersession, ID-auditable retractions) | Application-dependent (often mutates or overwrites nodes in place) | Typically mutable upsert/delete |

---

## Core Design Principles

1. **Append-Only Auditability & Non-Destructive Lifecycle**
   - SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers enforce immutability on `episodes`, `claims`, `episode_reviews`, `episode_links`, and `episode_retractions`.
   - Corrections use **`supersedes`** links and **`episode_retractions`**—excluded from recall and FTS5 while remaining readable by ID for audit.
   - Only **approved**, active, **in-scope** superseding Episodes hide an older row. Unapproved drafts or out-of-scope overrides never blind visible memories (zero existence oracle).
   - Rejected memories enter review-driven quarantine (`rejected` → 7-day grace window → `episode_tombstones` content-hash audit record).
2. **Fail-Closed Scoping, Kind Isolation & Mutable Anchor Snapshots (`v1.3.0`)**
   - `allowed_scopes=[...]` enforces strict `chat IN (...)` filtering across SQL recall, FTS5, vector candidates, supersession closure, and 1-hop graph expansion with **no** implicit `OR chat = ''` fallback. An empty whitelist returns `[]`. Omitting both `allowed_scopes` and `chat` searches all scopes.
   - `kinds=[...]` isolates event logs, cards, policies, and principles across SQL, vectors, pinned kinds, and 1-hop link expansion (empty `kinds=[]` returns `[]`).
   - `anchor` + `store.get_latest_by_anchor(...)` resolve the latest active approved snapshot for a mutable entity under the same scope/kind rules.
3. **Parallel Hybrid Recall, Injectable Centering & Bounded Read-Time Decay (`epilog/minimal/`)**
   - **Parallel Lanes**: Lexical matching (`situation_class` + CJK bigram / ASCII + synonym expansion) ∥ SQLite FTS5 BM25 ∥ Mean-centered cosine vectors ∥ 1-hop typed link expansion (`semantic`, `shared_tag`, `entity`, `supersedes`), fused via Reciprocal Rank Fusion (RRF).
   - **Zero-Drift Reference Means**: `center_corpus`, `load_centered_corpus`, and `hybrid_recall` accept external `reference_mean` (and optional asymmetric `query_reference_mean`) so vector scores stay invariant as the corpus grows.
   - **Bounded Salience & Link Degree Caps**: Positive finite `salience` acts as a clamped tie-breaker (cannot bypass the relevance cutoff gate), orthogonal to decay. `link_semantic_neighbors(..., min_sim=..., max_links=...)` defaults to `same_kind_only=True` and `same_scope_only=True` (failing closed on empty scope).
   - **Read-Time Decay**: Unprotected Episodes decay purely at read time without mutating stored rows:
     $$w = \text{floor} + (1 - \text{floor}) \cdot 0.5^{\text{age\_days} / \text{half\_life\_days}}$$
     Default `half_life_days = 45.0`, `floor = 0.35`. `protected` Episodes (`tags` containing `protected` or `kind` in `soul` / `decision` / `owner_profile` / `policy`) stay at `1.0`.
4. **Opt-In Dual-Axis Critic Gate & Speaker Attribution**
   - `epilog/critic.py` (`decide(...)`) lets host pipelines gate drafts before recording `episode_reviews`:
     - **Axis 1 — Risk / Safety (`human` / `needs_revision`)**: `fact_conflict`, `attribution_conflict`, failed `attribution`/`safety` gates, protected kinds/topics, and `decision_flip` always require human review regardless of confidence.
     - **Axis 2 — Value / Confidence (`drop` / `park` / `provisional` / `auto_approve`)**: Pure greetings/noise drop; uncertain routines remain recallable as `provisional` (`× 0.85`); verified low-risk routines auto-approve (`auto:1`).
   - `epilog/attribution.py` (`attribution_gate` / `speaker_tags`) lets multi-speaker pipelines verify speaker claims before approving group summaries.

---

## System Architecture

```mermaid
flowchart TD
    In["Inbound Messages / Events"] --> Block["Open Block (Gap / Topic-Shift Detection)"]
    Block --> Draft["Episode Draft (Optional 4-Part Format Gate)"]
    Draft --> Critic{"Opt-In Dual-Axis Critic Gate"}

    Critic -->|"Axis 1: Conflict / Protected / Attribution Risk"| Human["Human Review (needs_revision)"]
    Critic -->|"Axis 2: Greeting / Noise"| Drop["Drop / Park (No Episode)"]
    Critic -->|"Axis 2: Uncertain Routine"| Prov["Provisional (gov_weight = 0.85)"]
    Critic -->|"Axis 2: Safe Routine >= 0.78"| Auto["Auto-Approve (auto:1)"]

    Human -->|"Approved"| Ledger[("Append-Only SQLite Ledger\nepisodes + episodes_fts")]
    Prov --> Ledger
    Auto --> Ledger

    Human -->|"Rejected"| Quarantine["Quarantine -> 7d Grace -> Tombstone"]
    Ledger -->|"Corrected"| Supersede["Approved Supersede / Retract (Auditable by ID)"]

    Query["Recall Query\n(allowed_scopes + kinds)"] --> Lanes["Parallel Lanes:\nLexical || FTS5 || Centered Vector || 1-Hop Links"]
    Ledger -->|"Read Gate (NOT_RETRACTED & NOT_FORGOTTEN)"| Lanes
    Lanes --> RRF["RRF Fusion * Governance Weight"]
    RRF --> Decay{"Read-Time Decay\nprotected -> 1.0\nnormal -> [0.35, 1.0]"}
    Decay --> Evidence["Ranked Evidence"]
```

---

## More Ways to Run

**Prerequisites**: Python 3.11+ (zero external core dependencies; optional `pip install ".[embeddings]"` for `fastembed`).

### 1. Offline Examples (Zero API Key)

See [`examples/`](examples/README.md):

```bash
python3 examples/01_governed_retraction.py
python3 examples/02_decay_and_protection.py
python3 examples/03_group_vera_chuck_dave.py
python3 examples/04_minimal_companion.py
```

### 2. CLI Workspace

```bash
python3 -m epilog init \
  --dir .epilog \
  --lang en \
  --persona-rules "Be direct and factual; avoid sycophancy." \
  --json

python3 -m epilog status --dir .epilog
python3 -m epilog recall "language rules" --dir .epilog
```

### 3. Coding-Agent Skill (`AGENTS.md`)

[`AGENTS.md`](AGENTS.md) and [`skills/epilog-setup/SKILL.md`](skills/epilog-setup/SKILL.md) (mirrored in [`.opencode/skills/epilog-setup/SKILL.md`](.opencode/skills/epilog-setup/SKILL.md)) let coding agents such as OpenCode or Claude Code initialize `.epilog/memory.db`, store communication boundaries as a `protected` Episode (`decay = 1.0`), and verify recall readback.

---

## Repository Layout

| Path | Description |
| --- | --- |
| `epilog/` | Core engine (`store.py`, `stance.py`, `critic.py`, `attribution.py`, `episode_format.py`, `links.py`, `vectors.py`, `scoring.py`, `workspace.py`, `cli.py`) |
| `epilog/minimal/` | Pure recall & bounded read-time decay (`recall.py`, `hybrid.py`, `gate.py`, `loop.py`, `express.py`) |
| `examples/` | 4 zero-key offline demonstrations ([`examples/README.md`](examples/README.md)) |
| `skills/epilog-setup/` | Standard coding-agent configuration skill (`SKILL.md`) |
| `.opencode/skills/epilog-setup/` | OpenCode-compatible skill mirror |
| `scripts/check_no_pii.py` | Repository PII and private-identifier scanner |
| `tests/` | Unit tests and example subprocess smoke suite |

## Running Tests & PII Scan

```bash
python3 -m pytest -q
python3 scripts/check_no_pii.py
```

## License

MIT — see [LICENSE](LICENSE).
