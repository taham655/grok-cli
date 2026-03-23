# GROK CLI

A small coding CLI built with [PydanticAI](https://ai.pydantic.dev/) and OpenRouter.

It includes the core tools most code agents rely on:

- targeted file reads
- exact-match inline edits
- full-file writes
- file globbing
- regex code search
- DuckDuckGo-powered web search
- shell execution inside the workspace
- streaming terminal output for assistant responses
- a cleaner interactive CLI with slash commands

## Requirements

- Python 3.10 or newer
- an `OPENROUTER_API_KEY`

## Install

```bash
uv sync
```

## Configure

Set these environment variables:

```bash
export OPENROUTER_API_KEY=your_key_here
export CODING_AGENT_MODEL=anthropic/claude-sonnet-4-5
export OPENROUTER_APP_TITLE="GROK CLI"
export OPENROUTER_APP_URL="https://example.com"
```

`CODING_AGENT_MODEL` is optional. If omitted, the CLI defaults to `anthropic/claude-sonnet-4-5`.

## Run

```bash
uv run grok-cli
```

To target a different workspace:

```bash
uv run grok-cli --workspace /path/to/repo
```

To run a single prompt with streamed output:

```bash
uv run grok-cli --prompt "summarize this repository"
```

## Notes

- `edit_file` performs exact string replacement and is intended for inline edits.
- `grep_code` prefers `rg` and falls back to `grep`.
- `web_search` uses DuckDuckGo HTML search and returns compact result lists.
- `run_shell` executes commands from the selected workspace and truncates long output.
- research-style prompts can automatically fan out into parallel read-only subagents when the planner finds independent tasks
- `edit_file` and `run_shell` now require human approval with `yes`, `yes for this folder`, or `no`
- choosing `yes for this folder` stores an exact-call approval in a workspace `.grok` file
- the interactive CLI supports `/`, `/help`, `/checkpoint`, `/checkpoints`, `/revert`, `/compact`, `/reset`, and `/exit`
- after `/compact`, the CLI keeps a summary plus the last 4 messages and drops older history from the live context
- the CLI now creates in-memory checkpoints before each user turn, plus before `/compact` and `/reset`
- `/revert` restores the most recent checkpoint, including file changes made through `write_file` and `edit_file`
- shell commands are marked as non-fully-reversible, so `/revert` warns if `run_shell` may have left extra side effects behind
- with `prompt_toolkit` installed, typing `/` shows a live slash-command dropdown in the terminal
- tool calls show truncated params inline, and `Ctrl+O` reveals the latest tool's full params inline under that tool call
- this first version does not yet implement LSP or patch application
