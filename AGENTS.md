# Epilog Agent Instructions

This repository provides `epilog`, a governed episode-native memory engine.

## Configuring Epilog for a User

When the user asks you to configure or initialize `epilog` (for example: setting a communication language or rules like directness and anti-sycophancy):

1. Read and follow [`skills/epilog-setup/SKILL.md`](skills/epilog-setup/SKILL.md).
2. Run:
   ```bash
   python3 -m epilog init --dir .epilog --lang "<lang>" --persona-rules "<rules>" --json
   ```
3. Verify with:
   ```bash
   python3 -m epilog status --dir .epilog --json
   python3 -m epilog recall "<keywords matching the user's language/rules>" --dir .epilog --json
   ```
4. Immediately adopt the user's configured language and communication rules in your reply.

## Ongoing Memory Usage

- **Routine schedules / daily notes** (decay naturally toward `0.35` at read time): store directly via `python3 -m epilog remember --dir .epilog --title "..." --body "..." --anchors "..."`.
- **Long-term allergies, safety boundaries, or core principles** (must stay exempt from decay at `1.0`): ALWAYS pass `--protected` (or include `protected` in `--tags`, e.g. `--protected --tags "safety,boundaries"`).
- Retrieve context via `python3 -m epilog recall "<query>" --dir .epilog`.
- Never mutate SQLite `episodes` rows directly; use `python3 -m epilog retract <id> --reason "..."` to withdraw outdated memories.
