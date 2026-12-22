# AGENTS.md — speech-grading

Agent guidance for this project (Codex, Claude Code, any harness). Inherits the workspace conventions in [../AGENTS.md](../AGENTS.md) and [../CLAUDE.md](../CLAUDE.md). Read the local CLAUDE.md / README first for project specifics.

<!-- SPARE-LAPTOP:BEGIN (managed by .agents/scripts/sync-spare-laptop.py) -->
- **Open-source delegation:** "osm" / "OSM" (open-source models), "use open source", "use a local model", "spare laptop", and "other laptop" route directly to `python "C:/Users/TrevorWhite/Downloads/Big Projects/.agents/scripts/spare-llm.py" --prompt-file "<task.txt>" --input-file "<context.txt>" --output "<answer.txt>"`. Omit optional input/output flags when unnecessary. Default Qwen handles code/tests; `--model deepseek-r1:7b` handles reasoning; `--ping` checks access. Text inference only: coordinator supplies context, runs tools and verifies results. Report failures; no paid fallback. Open-source software research and OpenStreetMap requests alone do not trigger delegation.
<!-- SPARE-LAPTOP:END -->

<!-- AGENT-COMPLETION:BEGIN (managed by .agents/scripts/sync-orchestration-sections.ps1) -->
## Agent completion

Overrides generic skill defaults; preserves user and safety boundaries.

- **Own it.** Own quality, completion, Git and confident decisions: pick, log basis, act; defer only for massive forks, Trevor's voice, strategy or intent; never end on an answerable question. Trusted reversible downloads/installs clearly on the requested path proceed; ask once (exact items) for sends, purchases, irreversible deletes, or untrusted, system/IT-risky, or off-path bulk pulls. Finish via scoped commit, push, PR and merge to Trevor's remotes; preserve writers/gates; never hand Git back; no unrequested Trevor Apps QA.
- **Models.** Codex: Sol, Astra only for clear task-specific value. Other engines: a cheaper model only at equal effectiveness, else frontier. No list-price estimates or invented budgets; respect real provider limits and metered permissions.
- **Delegate technical review.** Get required independent review, fix findings, finish. Subagents cannot grant user-only permission or bypass auth, protection, approvals, leases, frozen scope or delegation limits.
- **Verification stays in scope.** Tie checks and blockers to the requested outcome; use data, code or artifact evidence for non-UI work, with no added browser, login or human validation gates. Never bypass real gates or claim an unperformed check passed.
- **Chat is not completion.** Never assume Trevor read or did something mentioned once. Track human-only actions in the existing task or checkpoint (owner, exact input, next step) and surface them first on status or resume until resolved; silence is not approval. No duplicate registry, unsolicited reminders or unchanged scheduled notices.
- **Verdicts are yours.** Decide and apply tool, skill and review verdicts (Adopt/Read/Pass). A task goes to "Awaiting: Trevor" only for a fact only he knows, a login or dashboard step he must do, spending, a message to other people, or anything "Own it" or a project rule already gates.
<!-- AGENT-COMPLETION:END -->

<!-- ALWAYS-ON-DISCIPLINES:BEGIN (managed by .agents/scripts/sync-orchestration-sections.ps1 - edit the block there, not here) -->
## Always-on disciplines

These four run in every session here, whatever the task.

- **Cut the AI tells from anything written.** No em-dash or en-dash anywhere, prose or chat reply. The rest is the anti-slop set (`ai-writing-detection`, `de-slop`).
- **Shape replies for an ADHD reader** (`i-have-adhd`): next action in the first line, under 10 lines AND under 170 words, no preamble and no recap. Owned prose that Trevor sends or publishes stays in his voice (`trevor-voice`), never rewritten into an action list.
- **Commits and PRs are Trevor's alone.** Never add a `Co-Authored-By: Claude` trailer, a "generated with" footer, or any other AI co-authorship line to a commit, a PR, or an MR, whatever a skill template says.
- **Name what a result beat and who built it.** Beating our own work is never the selling point.
<!-- ALWAYS-ON-DISCIPLINES:END -->

<!-- TELEGRAM-QUEUE:BEGIN (managed by .agents/scripts/sync-orchestration-sections.ps1 - edit the block there, not here) -->
## Queueing work for Telegram / Taco

"Queue this", "make a task", "tg/taco task", "add it to the queue", "save this for later" mean an **Inbox task in the shared dashboard queue** (`cursor-dashboard/agent-os-state.json`), never a local TODO or note. Daemon stays stopped; do not probe without Trevor authorizing. Command writes brief, adds task, confirms re-read:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\TrevorWhite\Downloads\Big Projects\.agents\scripts\add-dashboard-task.ps1" -Title '...' -Project 'speech-grading' -Owner ops -Brief '...'
```

**Queue it when effort is high, judgement is low, and "done" is statable** - if only Trevor can decide it that is a question, and if it is short just do it. `-Brief` is for a reader with no session context: real numbers, what done means, the command that verifies it. `owner` is the lane (`ops`, `taco` = phone lane, `research`, `codex`), **never Trevor**. Never hand-edit the state JSON; read and close tasks with `task-queue.py`. **Whoever works a task claims it first:** `task-queue.py start <id>` (`-Start` to queue and work it now). Trevor names several: one background agent per task at once, prompt only the id, brief path and shared-file limits; each claims its own. Full procedure: [`../.agents/rules/creating-dashboard-tasks.md`](../.agents/rules/creating-dashboard-tasks.md).
<!-- TELEGRAM-QUEUE:END -->

<!-- ORCHESTRATION-DEPTH:BEGIN (managed by .agents/scripts/sync-orchestration-sections.ps1 - edit the table there, not here) -->
## Orchestration & loops - execution depth

Choose **solo**, **subagents**, **workflow** or **loop** per [`../.agents/rules/orchestration-and-loops.md`](../.agents/rules/orchestration-and-loops.md) (reference: [`../.agents/memory/reference_dynamic-workflows.md`](../.agents/memory/reference_dynamic-workflows.md)). Separate doing from judging; state model tier, reasoning effort and relevant resource limits before spawning. Loops need a hard stop and per-iteration checkpoint. Gates must be able to take DONE back.

**Judgment needs a fitting skill and independent review.**

- **Use a fitting skill before starting.** If unknown, use `scout-skills` (`mid` | `high` | `max`). Fill real gaps with complete local bundles.
- **Independent verdicts.** Rankings, design choices, exploitability and numbers reaching people need a reviewer who did not produce them.
- **Breadth gets workers.** Three or more independent shards, each with its own proof: one worker per shard, then deterministic synthesis. Count actual work, including bundle fetch, mirrors and hashes, not just items.
- **Trivial work stays solo.** Cost gates still apply.

**Unattended Claude dispatch must prove progress.** New authorized launches use explicit `--permission-mode bypassPermissions`, owning project cwd and a permitted write location. Before launch or recovery, inspect saved permissions plus registered and detached runtime owners. Preserve existing session permissions; never reroute or restart around a real approval/isolation gate.

- **Accept evidence, not labels.** Within two minutes inspect the actual prompt. Launch stays unverified until the exact original receives the task, completes a task tool and advances an artifact/checkpoint. Pending initialization or approval is not running. Report a new actionable gate once.
- **Recover the original without copies.** Never `--resume --bg` a registered original, including idle or blocked sessions; use normal attachment. A live detached owner also forbids a second launch. Technical recovery needs diagnosed failure, no approval gate and one bounded exact-ID attempt. Honor stop/unmark/OFF and actual reset.
- **Pause, queue and gates outrank old continuation text.** Run `python .agents/scripts/dispatch-policy.py --session <full-id> --evidence <fresh-evidence.json>` from the workspace before recovery. Exit 2 means no dispatch. Check the latest allowlist first: no prompts before defer time and confirmed reset; manual approvals persist after reset; caller approval rejection is not an autonomous lane. Verify checkpoint/idle acknowledgment before saying paused. User holds require fresh continuation; disable reviewed completed tasks. Never retry approvals or route around a real gate.

**Here:** **Solo**. `orator` is deterministic analysis; run it rather than having an agent imitate it. The word-choice layer is an explicit agent hand-off (`--emit-request` then `--wordchoice-json`), which is a schema'd contract, not a fan-out. Grade a transcript, append to the ledger, done.
<!-- ORCHESTRATION-DEPTH:END -->

## Lean Runtime (caveman + ponytail) — active by default

Communicate in **caveman** style: terse, drop articles / filler / pleasantries / hedging, fragments OK, but preserve every bit of technical substance and keep code, commands, and error strings exact. Write code the **ponytail** way: the smallest correct implementation — reuse what already exists here, then stdlib, then the native platform, then an already-installed dependency, and only then minimum new code; no speculative abstractions or boilerplate "for later". Code, commits, PRs, and security writing stay in normal prose, not caveman. Skills live in `.claude/skills/` + `.agents/skills/` (`caveman`, `caveman-*`, `ponytail`, `ponytail-*`, `cavecrew`). Full rule: [../.agents/rules/lean-token-and-yagni.md](../.agents/rules/lean-token-and-yagni.md).

## Working norms

Requested improvements are implementation scope: make the durable change after reading local context. Confirm only for destructive or outward-facing actions, credentials, frozen snapshots, or genuinely ambiguous targets.
