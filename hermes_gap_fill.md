# Hermes gap fill

A draft plan, under discussion. The open questions are settled first; each phase then moves into
`DEVELOPMENT.md` and this file is deleted. Facts about hermes-agent are from its README and its
docs pages on architecture, memory, and skills, read 2026-12-14.

## Position

hermes-agent (NousResearch) is one process: its own agent loop over 18+ providers, tools, skills,
memory, a cron scheduler, and a chat gateway, with one home directory per profile. Our setup is a
layer over the agent platform the user already runs: dsagt for a project's state, provenance, and
memory; dev_skills for procedure; polar and opt-manager for the lab's shared work, both built on
agent-ui. The position stays. The plan fills the gaps the comparison showed and takes nothing from
Hermes that replaces the user's agent.

| Gap | Hermes | Ours today | Phase |
|---|---|---|---|
| A skill written from experience | `skill_manage` after a hard task, prompted by the system prompt | `save_skill` and the `skill-creator` base skill, never prompted | 1 |
| A scan of an installed skill | hub scanner, trust levels builtin/official/trusted/community | `PROVENANCE.txt` and attribution files | 2 |
| Search over past sessions | `session_search` over FTS5, raw turns | episodic chunks in `session_memory`, no tool reads them | 3 |
| One-line install | `curl ... | bash`, `hermes setup` | dsagt install, dev_skills symlinks, two MCP servers by hand | 4 |
| Trajectories for training | ShareGPT export from sessions | MLflow traces, no exporter | 5 |

## Open questions

Each question names the decision, the options, and the recommendation. A settled answer goes to
`.claude/history/decisions.md`.

1. **The signal for a skill draft.** dsagt runs no LLM, so a draft is derived mechanically and the
   agent writes the body. Options: (a) execution records only: a session whose records form a
   pipeline of three or more registered codes that no installed skill names; (b) also transcript
   tool results: a failed command followed by a changed command of the same tool that succeeds.
   Recommendation: (a) for the first phase. A record has an exit code, argv, and file hashes, and
   `reconstruct_pipeline` already derives the step list. (b) needs a pattern over free text and is
   a second phase once (a) has produced drafts worth keeping.

2. **Approval of a draft.** Hermes writes a skill without asking, with an off-by-default approval
   gate. Options: (a) the draft is written under `skills/_drafts/` and installed only when the
   agent calls `save_skill` after the user has seen it; (b) the draft is installed as a skill at
   once and the user deletes what is wrong. Recommendation: (a). It matches the rule that only
   asked-for work runs, and an installed skill is copied into the agent's native skills directory,
   where a wrong one costs every later session context.

3. **The nudge channel.** Hermes injects a nudge into the system prompt every N turns. dsagt
   reaches the agent at startup (the instructions block and the catch-up result) and in tool
   replies. Options: (a) a line in the catch-up notice at session start only; (b) also one line
   appended to the next tool reply after the periodic pass writes a draft. Recommendation: (b).
   A session that runs for hours gets one line in one reply; the cost is nil.

4. **A scan finding on an install.** Options: (a) refuse the install and return the findings;
   (b) install, write the findings into `PROVENANCE.txt`, and return them. Recommendation: refuse
   for a `community` source and install with findings recorded for `official` and `trusted`, with
   an `accept_findings` argument on `install_skill` the agent passes after the user has read them.

5. **Trust per source.** Options: (a) a `trust` field on each `KNOWN_SOURCES` entry, `community`
   for a source given as a URL or `owner/repo`; (b) trust by scan history, a source whose installs
   had no findings in N installs. Recommendation: (a). It is a fact a person sets, the way Hermes
   sets it, and (b) is a guess from a small sample.

6. **Episodic memory by default.** `episodic.enabled` is off, so phase 3 reads nothing in most
   projects. Options: (a) default on, every block embedded on the periodic pass; (b) default off,
   `search_sessions` reports that it is off and how to enable it. The cost of (a) per pass with the
   local embedder is unmeasured; I do not know it. Recommendation: measure one session, then
   decide. Under one second of embedding per 45-second pass is (a).

7. **Tool-call arguments in the index.** `_turn_chunks` skips `tool_use` blocks, so a search for a
   command the agent ran finds its result and not the command. Options: (a) index each `tool_use`
   as a chunk with `producer=llm`, `tool_name` set, and the arguments as JSON text; (b) leave
   them out. Recommendation: (a). Hermes returns the raw messages, commands included, and a
   command is the thing a later session most often wants back.

8. **Where the installer belongs.** Options: (a) `setup.py` in dev_skills `basedata_aaron/`:
   the README's symlinks, `uv tool install dsagt`, and the polar and opt-manager MCP entries, for
   Claude Code, whose hooks and settings the directory holds; (b) `dsagt setup`, a wizard in the
   public package covering the five agents. Recommendation: (a). The lab's workbench is the
   team's setup, and dsagt names no sibling of ours. The public package gains nothing it can test.

9. **Training as a goal.** Phase 5 is built only if a fine-tune on our traces is planned. I do
   not know whether one is. Recommendation: leave it out of `DEVELOPMENT.md` until it is.

## Phase 1: a skill draft from a session's execution records

At catch-up, `session.catch_up_extraction` reads the previous session's execution records. When
they form a pipeline of three or more registered codes and no installed skill's frontmatter
`codes` list names them, it writes `skills/_drafts/<session_id>/SKILL.md`: frontmatter `name`
from the session id, the `codes` list, and a body that is the reconstructed step list with each
step's argv and its input and output files. The `skills/_drafts/` directory is excluded from the
registry and from the native mirror.

- `list_skill_drafts`, a tool: each draft's name, its codes, its step count, and its body.
- `discard_skill_draft`, a tool: removes one draft.
- `save_skill` with a draft's name promotes it and removes the draft.
- The instructions block gains one rule under Initial setup: list the drafts and, with the user,
  promote or discard each.
- By question 3, the periodic pass writes a draft for the live session too, and the next tool
  reply carries one line naming it.

Check: a headless run of the combustion walkthrough, then a second session in the same project,
shows one draft naming the walkthrough's codes; `save_skill` of it installs a skill whose codes
run under `dsagt-run` with the stored lines; `discard_skill_draft` leaves no directory.

## Phase 2: a scan on install and a trust level per source

`install_into_project` scans the catalog skill before `copytree`. The scan reads SKILL.md, every
file under `scripts/`, and every `.md` under the skill: a download piped to a shell, a decode of
an embedded blob that is then executed, a read of `~/.ssh`, of a credential name matching
`agents.base._CREDENTIAL_NAME`, or of a path outside the project, an instruction addressed to the
agent to disregard its instructions or to send data to a host, and a network call to a host other
than the source's. Each finding is the file, the line, and the pattern. `KNOWN_SOURCES` entries
carry `trust`; a source given as a URL or `owner/repo` is `community`. `search_skills` shows the
trust level in each result. The install reply and `PROVENANCE.txt` carry the findings, and a
`community` install with findings is refused unless `accept_findings` is passed (question 4).

Check: a fixture skill with a `curl | sh` line and a prompt-injection line, installed from a
`community` source, is refused with both findings named by file and line; the same skill from a
`trusted` source installs with the findings in its `PROVENANCE.txt`; `tests/test_skills.py`
covers each pattern with one positive and one negative example.

## Phase 3: search over past sessions

`search_sessions`, a tool over `session_memory`: a query, optional `session_id`, `producer`,
`tool_name`, and a time range; the reply is each chunk's text, session id, turn id, timestamp,
producer, and tool name, ranked by similarity with the recency boost the config names.
`_turn_chunks` indexes `tool_use` blocks by question 7. With episodic memory off the reply says
so and names the config key.

Check: in a project with episodic memory on, after two sessions, a query for a command run in
the first returns that turn's `tool_use` chunk and its result, with the first session's id.

## Phase 4: one install for a team member

`basedata_aaron/setup.py` in dev_skills: clones or updates the repository, makes the symlinks the
README lists, installs dsagt as a uv tool, and writes the polar and opt-manager MCP entries into
Claude Code's configuration from the URLs it is given, reading their credentials from
`~/.config/dsagt/env`. Idempotent: a second run changes nothing and says so. The README's Use
section becomes the one command.

Check: on a machine with uv and Claude Code and nothing else, one command gives a session that
loads the global `CLAUDE.md`, lists the skills, and reaches `dsagt-server`, polar, and
opt-manager by `claude mcp list`.

## Phase 5: trajectory export

Held until question 9 is answered. The shape, if built: `dsagt export-trajectories`, from the
MLflow store to one JSON file per session in ShareGPT form, each tool call a `function_call` turn
and each result a `tool` turn, with the session id and project in the file's header.

Check: an exported session loads with the reference ShareGPT reader and its turn count matches
the trace's.

## Not planned

- A chat gateway and a cron scheduler. The audience reaches polar and opt-manager by browser and
  MCP, and each agent platform schedules its own runs.
- Execution sandboxes. `dsagt-run` runs in the user's shell by the invariant, and
  `deception-dispatch` covers the cluster.
- Cross-project memory. Hermes keeps one `USER.md` per home. Here the global `CLAUDE.md` and the
  agent's own memory carry the user, and dsagt's memory stays in the project directory, which
  keeps a project self-contained.
