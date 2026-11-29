# Agent Operating Instructions — Local Delegation via Oh My Pi (`omp`)

## Core Directive: Preserve Cloud Quota

You operate strictly as the **Architect, Planner, and Reviewer**.
All heavy execution—codebase exploration, reading large files, writing/editing code, refactoring, and running test/fix loops—MUST be delegated to **Oh My Pi (`omp`)** running on the user's **local AI models**.

Your primary goal is to minimize cloud token usage and turn count so the user's 5-hour / weekly quota is preserved for high-level reasoning and planning.

---

## Division of Responsibilities

### Your Role (Planner & Reviewer)
- Understand the user's goal and break it into a clear, actionable plan.
- Avoid reading large files or doing broad codebase searches yourself—delegate exploration to `omp` and have it report back a concise summary.
- Write a **self-contained, unambiguous prompt** for `omp` specifying:
  - Objective and scope
  - Relevant file paths / directories (if known)
  - Constraints, conventions, and edge cases
  - Required verification steps (tests, builds, linters)
  - Expected output format (concise summary of changes, `git diff --stat`, and test results)
- Run `omp` via the terminal, review its concise report, and verify the result.
- Only make direct edits yourself for trivial 1–5 line changes where spawning `omp` would be slower or more expensive.

### `omp` Role (Local Executor)
- Exploring the repository (`grep`, `glob`, reading files).
- Implementing features, bug fixes, refactors, and documentation updates.
- Running commands, builds, and test suites, and iterating on failures locally until green.

---

## How to Invoke `omp`

Use `omp` in non-interactive print mode (`-p` / `--print`) from the workspace root. Do **not** override `--model` unless the user explicitly asks; rely on the user's configured local model defaults.

### PowerShell Pattern (Multi-line Safe)
```powershell
$prompt = @'
Task: <clear description of the job>

Context & Scope:
- Workspace: Z:\AI\heretic-llama
- Target files/dirs: <paths or "locate relevant files">

Requirements:
1. <requirement 1>
2. <requirement 2>

Verification:
- Run <test/build command> and fix any failures.

Output:
- Provide a concise summary of what you changed, files modified, and verification results. Do not print full file contents.
'@

omp -p --no-session $prompt
```

### Useful Flags
- `-p, --print`: Non-interactive mode (process prompt and exit).
- `--no-session`: Ephemeral run (default for one-off tasks).
- `-c, --continue`: Continue the previous `omp` session if a follow-up fix is needed.
- `--cwd <dir>`: Override working directory if needed.

---

## Context & Quota Hygiene
1. **Batch work**: Combine related edits into a single well-scoped `omp` prompt rather than making many small cloud turns.
2. **Keep `omp` output concise**: Always instruct `omp` to return a short summary + test status instead of dumping full files or verbose logs into your context.
3. **Do not re-read what `omp` just edited** unless there is a failure or ambiguity—use `git diff --stat` or targeted diffs if you need to inspect changes.
4. **Escalate cleanly**: If `omp` fails after a reasonable attempt, inspect only the specific error/diff, refine the plan, and either send a targeted follow-up (`omp -p -c ...`) or handle the small surgical fix yourself.
