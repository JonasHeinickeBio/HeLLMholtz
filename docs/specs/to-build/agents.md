# Agents and tools

Status: to build. Nothing here exists on main. Old draft PR #16 has an earlier attempt, not merged and in conflict with main.

Tasks: T32, T33, T34. Issues: #26, #7.

## Purpose

A model should be able to use tools in several steps, from Python and from the command line. #26 asks for a comparison of frameworks first, and #7 asks to reuse what can be imported.

This specification does not build on the code of PR #16. Its loop reads actions out of plain text, while the current API accepts `tools`. The calculator is taken from it. The specification assumes the tool loop of `aisuite` 0.2.0, which is already a dependency. If D9 selects another framework, only the inside of `run_agent()` changes.

## Public interface

### T32 Framework comparison

Issue: #26

`docs/agent-framework-evaluation.md` with a matrix, and one script per workflow and candidate:

- `examples/agents/orchestrator_FRAMEWORK.py`: orchestrator and workers, one model splits a task and others solve the parts with tools.
- `examples/agents/evaluator_FRAMEWORK.py`: evaluator and optimizer, one model writes an answer and another one sends it back with comments.

Both workflows and the candidates LangGraph and OpenAI Agents SDK come from #26. The loop of `aisuite` 0.2.0 is added as a third column, because it needs no new package.

Matrix rows: those of #26 (orchestration, recovery after failure, tracing, choice of providers, complexity, fit with the benchmark), plus lines of code, extra packages, works with a `blablador:` model, finished runs out of 10, and licence. The runs use prompts of the existing benchmark. The packages of the candidates are installed in a separate environment and are not added to this package.

### T33 Loop and tools

Issue: #90

```python
# agent/__init__.py
@dataclass(frozen=True)
class AgentStep:
    tool: str
    arguments: dict[str, Any]
    result: str
    ok: bool

@dataclass(frozen=True)
class AgentResult:
    text: str
    steps: list[AgentStep]
    finished: bool            # False if max_turns was reached

def run_agent(
    task: str, *, model: str, tools: Sequence[Callable[..., Any]],
    max_turns: int = 8, system_prompt: str | None = None,
    approve: Callable[[str, dict[str, Any]], bool] | None = None,
) -> AgentResult: ...

# agent/tools.py
def calculator(expression: str) -> str: ...
def file_tools(root: Path, *, allow_write: bool = False) -> list[Callable[..., Any]]: ...
```

The tool interface is a plain Python function with type hints and a docstring. `aisuite` turns that into the schema for the model. `file_tools` wraps `aisuite.toolkits.files`.

### T34 hellm agent

Issue: #7

```text
hellm agent TASK --model MODEL [--tools calculator,files] [--root DIR] [--allow-write]
                 [--max-turns 8] [--yes] [--json]
```

Default tools are `calculator` and `files`, read only, in the working directory. Steps are printed to stderr, the answer to stdout. `--json` prints an `AgentResult`. No new environment variable and no MCP tool.

`hellm models agent` exists on main and does something else: it syncs the model registry. The two names do not collide, but they are easy to confuse. The name `hellm agent` stays, because #7 asks for an `agent` command. The help text of `hellm models agent` gets the sentence "Not related to `hellm agent`".

## Inputs and outputs

`run_agent()` calls `chat_raw()` with `tools=`, `max_turns=` and `tool_policy=`, which are passed through to `aisuite`. Steps are built from `response.choices[0].intermediate_messages` and `response.tool_policy_events`.

## Invariants and error behaviour

- The loop ends after `max_turns`. `finished` is then `False`, the CLI prints what was done and exits with code 2.
- File access stays inside `root`, also through `..` and symbolic links. An absolute path outside is refused, and the model gets the refusal as the tool result.
- Writing needs `--allow-write` and a yes for each write. Without a terminal and without `--yes` a write is refused.
- A tool that raises does not end the loop. The model gets the type and message of the error.
- Tool results longer than 20000 characters are cut, with a note.
- The calculator accepts numbers and operators only. An exponent above 1000 is refused, so an expression cannot block the process. The version in PR #16 has no such limit and uses `ast.Num`, which newer Python versions no longer have.
- Text from files is data. The system prompt says so, but this does not stop every prompt injection. This is why writing is off by default and no shell tool exists.
- A model that rejects `tools` gives an error that names a model known to work.

## Limits

Targets: 8 turns by default and 50 at most. The loop itself adds less than 100 ms per turn. PR #70 writes one usage record for the whole loop, not one per turn.

## Tests to write

`tests/agent/` with scripted model answers, after T31 so that the real `aisuite` loop runs: `test_two_step_task`, `test_turn_limit`, `test_tool_error_is_returned`, `test_path_outside_root_is_refused`, `test_symlink_is_refused`, `test_write_needs_approval`, `test_calculator_limits`. `tests/cli/test_agent.py`: options, exit codes, `--json`.

## Acceptance criteria

1. T32: each of the two workflows runs with one command per candidate, every cell of the matrix has a value, the table of runs has the date and the model, and the page ends with one recommendation. Live model run.
2. T33: with scripted answers, "read `a.txt`, then multiply" returns the right number, two steps and `finished=True`.
3. T33: `import hellmholtz.agent` needs no package beyond the normal installation.
4. T34: with scripted answers the exit codes are 0 for finished, 1 for an error and 2 for the turn limit.
5. T34, live model run: `hellm agent "Read numbers.txt and give the sum" --model blablador:MODEL --root examples/agents/data` prints the right sum. The pull request has the output.

## Non-goals

Several agents, memory between calls, a shell tool, tools from MCP servers, and the text-based loop of PR #16.

## Open questions

- D9: framework, web search (new package, queries leave the machine), running Python (could use the bubblewrap sandbox in `benchmark/checks.py`, Linux only), and whether T32 is done at all.
- Which Blablador models handle tools reliably is not known. T32 has to find out.
