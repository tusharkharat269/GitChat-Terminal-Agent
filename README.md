# gitChat

A terminal assistant that performs git and GitHub operations from natural language, confined to
one project folder at a time.

```
gitChat> stage the src folder and commit it with a sensible message

  -> gitStatus()
  -> gitDiff(staged=false, statOnly=true)
  -> gitAdd(paths=["src"])
  -> gitCommit(message=Add retry handling to the upload client)

  Committed 3 files as a1b2c3d on branch main. The diff was all in src/upload/,
  so the message covers the retry logic you added to the client.
```

## How it works

You pick a project, then talk to it. The agent inspects the repository with real commands before
acting, chains multiple tools to satisfy one request, and summarises what actually happened.

- **LangGraph agent loop** - plan, act, observe, recover. Failed commands are fed back to the model
  with their error codes so it can correct itself, with a hard iteration cap that forces a real
  answer rather than an infinite retry loop.
- **Strict isolation** - every command runs with `cwd` locked to the selected project. Paths are
  resolved and re-validated against the project root, so traversal, absolute paths and
  `.git/config` access are all rejected.
- **No shell** - commands execute as argument lists with `shell=False`, so nothing the model
  produces can be interpreted as shell syntax. Values that look like flags are rejected before
  they reach git.
- **Confirmation gate** - force pushes, hard resets, branch deletion, merges and `clean` require an
  explicit `y`. The gate defaults to *deny*, so a non-interactive run can never destroy work.
- **Per-project memory** - a local vector store keeps chat history and sessions on disk, scoped to
  each project, so context survives restarts without a database server.

## Install

Requires Python 3.11 or newer and `git` on your PATH.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cp .env.example .env          # then add your API key
```

Set at least one of `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in `.env`.

GitHub features use the [`gh` CLI](https://cli.github.com/) when it is installed and authenticated
(`gh auth login`). If it is not, gitChat falls back to the REST API using `GITHUB_TOKEN`. Plain git
operations work with neither.

## Run

```bash
python main.py
```

Put the repositories you want to work on inside `projects/`, or clone one from the picker with `c`.
The picker also accepts an arbitrary path with `p`; whatever you choose becomes the only directory
the agent can touch for that session.

### Commands

| Command | Description |
| --- | --- |
| `/help` | Show available commands |
| `/status` | Project, model, memory and GitHub backend summary |
| `/sessions` | List previous sessions for this project |
| `/resume <id>` | Continue a previous session |
| `/new` | Start a fresh session |
| `/model openai\|anthropic` | Switch LLM provider at runtime |
| `/exit` | Quit |

## Layout

```
main.py               Entry point and REPL
config/settings.py    Environment-driven configuration
core/
  sandbox.py          Path confinement - the security boundary
  executor.py         Subprocess execution, timeouts, output truncation
  confirm.py          Destructive-command classification and the y/N gate
  context.py          Binds the active project to tool calls out-of-band
  logger.py           Rotating file logs
tools/
  gitTools.py         21 git tools exposed to the model
  githubTools.py      11 GitHub tools (gh CLI, REST fallback)
  githubClient.py     Minimal REST client
  registry.py         Tool assembly
memory/
  vectorStore.py      Local numpy-backed vector store
  sessionManager.py   Sessions, turns and context assembly
  embeddings.py       OpenAI embeddings with an offline hashing fallback
agent/
  graph.py            The LangGraph state machine
  prompts.py          System prompt construction
  llmFactory.py       Provider selection
cli/
  console.py          Rich output and the confirmation prompt
  projectPicker.py    Project selection and cloning
```

## Adding a capability

Write one function, add it to the module's list, and the agent picks it up. The graph, prompt and
schemas update themselves.

```python
@tool
def gitCherryPick(commit: str) -> str:
    """Apply the changes from an existing commit onto the current branch.

    Args:
        commit: The commit hash to apply.
    """
    return _runGit(["cherry-pick", _assertNotFlag(commit, "commit")])

GIT_TOOLS = [..., gitCherryPick]
```

If the operation can destroy work, add a rule to `classifyGit` in `core/confirm.py` and it is
automatically gated on both the CLI and REST paths.

## Tests

Neither suite needs an API key.

```bash
python tests/smokeTest.py       # sandbox, executor, tools, gate, memory
python tests/agentLoopTest.py   # graph routing, iteration cap, error recovery
```

`smokeTest.py` builds a throwaway repository at `projects/demo-repo` and asserts, among other
things, that path traversal is blocked, that a denied hard reset leaves commits intact, and that
memories survive a restart.

## Notes

- Chat history, sessions and vectors live in `data/`; logs rotate in `logs/`. Both are gitignored.
- Memory is namespaced by a hash of the project path, so two folders with the same name never
  share history.
- Each query starts from a fresh message list, with continuity supplied by the memory block. Token
  usage stays flat across long sessions instead of growing unbounded.


## OUTPUT

![alt text](output/Screenshot%202026-08-20%20204418.png)

![alt text](output/Screenshot%202026-08-20%20204439.png)
