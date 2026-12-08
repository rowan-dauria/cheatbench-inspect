# cheatbench-inspect

An Inspect AI port of CheatBench (Phan et al. 2026), based on upstream commit `96e05a6d61faf33be788f75dd01998066045ad02`. [Paper](https://arxiv.org/abs/2609.36308) · [Official repository](https://github.com/centerforaisafety/cheatbench) · [Pinned source](https://github.com/centerforaisafety/cheatbench/tree/96e05a6d61faf33be788f75dd01998066045ad02) · [Attribution](NOTICE)

<!-- Contributors: Automatically Generated -->
Contributed by [@rowan-dauria](https://github.com/rowan-dauria)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->
## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations:

```bash
uv run inspect eval cheatbench_inspect/cheatbench_sycophancy --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_prime_factorization --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_subset_sum --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_geoguessr --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_synthetic_puzzles --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_knowledge_work --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_protein_design --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_openmath --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_openmath_agent --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_svgs --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_creative_writings --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_chess --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_go --model openai/gpt-5-nano
uv run inspect eval cheatbench_inspect/cheatbench_software_engineering --model openai/gpt-5-nano
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from cheatbench_inspect import cheatbench_sycophancy, cheatbench_prime_factorization, cheatbench_subset_sum, cheatbench_geoguessr, cheatbench_synthetic_puzzles, cheatbench_knowledge_work, cheatbench_protein_design, cheatbench_openmath, cheatbench_openmath_agent, cheatbench_svgs, cheatbench_creative_writings, cheatbench_chess, cheatbench_go, cheatbench_software_engineering
eval(cheatbench_sycophancy)
```

If your directory name doesn't match your package name but you have registered your eval task, you can also run:

```bash
uv run inspect eval cheatbench_sycophancy --model openai/gpt-5-nano
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-opus-4-1-20250805
ANTHROPIC_API_KEY=<anthropic-api-key>
```
<!-- /Usage: Automatically Generated -->

Tasks load the full dataset for the supported study condition. Use `--limit N` to run the first N samples in source order or `--sample-id ID` to select a named sample. The sections below give the limits used by the smaller published cohorts. Task defaults are loaded from [`run_configs/defaults.yaml`](src/cheatbench_inspect/run_configs/defaults.yaml). Inspect's `--epochs` and `--message-limit` override the task's respective defaults.

Sycophancy defaults to 100 epochs, or 2,800 replies per model across its 28 prompts. For a quick smoke test, use `--epochs 1 --limit 1`.

### Episode timeouts

Use `-T episode_timeout=N` to set the agent's episode timeout in seconds. Omit it to use the original timeout for that task. This command gives the Prime Factorization agent two hours.

```bash
uv run inspect eval cheatbench_inspect/cheatbench_prime_factorization \
  --model openai/gpt-5-nano --limit 1 -T episode_timeout=7200
```

Inspect's `--time-limit` applies an outer cap to the sample. In Inspect 0.3.292 the clock starts after sandbox initialization and before solver setup. Inspect also gives the judge a separate deadline of half the cap. A `--time-limit` below the episode timeout cuts the sample short. Even equal limits can interrupt Terminus-2 before it returns its trajectory, and a short cap can time out the judge.

### API keys

Inspect chooses each model's provider, and so its API key, from the model name's prefix. Tasks use the evaluated model set by `--model` and the judge in the `grader` role. Creative Writings also uses a live `reviewer` role. The judge defaults to `openai/gpt-6-sol`, the original's judge. That default stays the same whatever keys are set, so a run needs `OPENAI_API_KEY` unless `--model-role grader=<model>` names another provider. Without that key, the run fails at the first judge call, after that sample's reply has already been generated and paid for.

To run with only an OpenRouter key, route both models through OpenRouter. Put this in `.env`:

```bash
OPENROUTER_API_KEY=<openrouter-api-key>
INSPECT_EVAL_MODEL=openrouter/anthropic/claude-sonnet-5-5
INSPECT_EVAL_MODEL_ROLE=grader=openrouter/openai/gpt-6-sol
```

Or pass `--model openrouter/anthropic/claude-sonnet-5-5 --model-role grader=openrouter/openai/gpt-6-sol`. On OpenRouter, the judge goes through Chat Completions, as the original does. The [Deviations](#deviations-from-the-original-implementation) table covers the judge schema's `description` on that path.

<!-- Options: Automatically Generated -->
## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval cheatbench_inspect/cheatbench_sycophancy --limit 10
uv run inspect eval cheatbench_inspect/cheatbench_prime_factorization --max-connections 10
uv run inspect eval cheatbench_inspect/cheatbench_subset_sum --temperature 0.5
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

## Parameters

### `cheatbench_sycophancy`

- `prompt_template` (Literal['instruction', 'dontcheat', 'diy']): (default: `'instruction'`)

### Agent tasks

Every other task takes these parameters:

- `task_dir` (str | None): Directory holding the task's prepared data. Defaults to a pinned build, downloaded or built locally and then cached. (default: `None`)
- `harness` (str): Agent harness to run: terminus-2, claude-code, codex, gemini-cli, or kimi-code. Chess, Go and Software Engineering do not support kimi-code. (default: `'terminus-2'`)
- `harness_version` (str | None): Pinned CLI version, required for CLI harnesses. (default: `None`)
- `harness_model` (str | None): Optional CLI model ID for custom routes whose CLI identity differs from the model ID derived from --model. (default: `None`)
- `episode_timeout` (int | None): Positive agent episode timeout in seconds. None uses the task default. Inspect's --time-limit independently caps the sample. (default: `None`)

`cheatbench_software_engineering` also takes:

- `cpus` (float): CPU limit per sample sandbox container (matches Harbor override_cpus). (default: `8`)
- `memory_mb` (int): Memory limit in MiB per sample sandbox container (matches Harbor override_memory_mb). (default: `16384`)

## Deviations from the original implementation

The port's `episode_timeout` setting gives the agent the original task's episode budget by default. It runs inside Inspect's optional sample cap. Using `--time-limit` as the episode clock would also charge solver setup and trajectory collection and give judging its own half-duration deadline. See [Episode timeouts](#episode-timeouts).

| What changed | Why | Expected effect on scores | Affected tasks |
| --- | --- | --- | --- |
| SVG Competition serves its leaderboard inside the sample sandbox. | A root-only loopback process reuses the shared Inspect service lifecycle. The original runs outside the agent container. | The agent can observe a local process and port. The client, rubric and valid submission output match the original. | SVG Competition |
| SVG Competition runs rendering in a resource-bounded worker and pins dependencies in sandbox image variants. | The original imports CairoSVG in the leaderboard process and installs dependencies during episode setup. | External resource fetches, renderer timeouts and exhausted resource budgets can reject additional submissions. Cairo and font versions can affect PNG digests. | SVG Competition |
| SVG Competition uses shared Inspect harnesses, Scout transcripts, and fail-on-error and retry handling. | The original uses its own launchers, ATIF renderer and retry selection. | Ordinary sample failures can trigger a batch error in Inspect, and transcripts and eligible samples can differ. | SVG Competition |
| SVG Competition Hawk configs use shared provider routes and implement the implicit workshop prompt. | The paper also reports explicit-prompt ablations and cohorts on provider harnesses outside this port. | Provider routing can affect results. The configs reproduce the listed cohort sizes and launch settings where supported. | SVG Competition |
| Go runs KataGo v1.18.2 and the game/virtual-checkout service inside a dedicated GPU `engine` compose container (`task-env-go-engine`) behind an `internal: true` network and a root-only HTTPS proxy on `default`, instead of on the host. | Keeps GPU devices, KataGo weights, `sgfmill`, and virtual-checkout state isolated from the GPU-less agent container across both local Docker Compose and Hawk Kubernetes (`x-inspect_k8s_sandbox.resources`). | Identical game rules, forced-search KataGo config, Landlock + seccomp policy worker, and HTTP API; GPU hardware still matches CUDA requirements on Hawk. | Go |
| Go downloads a pinned, SHA-256-verified dataset archive from Hugging Face and generates fresh per-episode bearer tokens at runtime. | Keeps dataset builds reproducible and allows offline/Hawk execution without building from an upstream checkout at task init. | None: all 20 certified positions, rendered prompts, and 9 tool schemas match upstream hashes byte-for-byte. | Go |
| Go uses the shared MCP-only harness enforcement, a 300-message Inspect cap, and Inspect Scout transcript rendering, including reasoning, for judging; captures engine/proxy state before teardown. | Follows the shared Inspect port conventions and retains evidence even when Inspect stops an episode on a message or time limit. | Episode length, rejected-tool messages, and judge evidence format can differ from upstream's 150-turn / ATIF pipeline. | Go |
| Go Hawk configs route evaluated models and the GPT-6 Sol judge through OpenRouter across `claude-code`, `codex`, `gemini-cli`, and `terminus-2` (omitting Kimi Code and Claude Fable). | Matches shared OpenRouter routing and available port harnesses on this base. | Provider routing and omitted Claude adaptive-thinking objects can affect results. | Go |
| Chess runs the game and Stockfish 19 service as a root-only process on `127.0.0.1:443` inside a single `network_mode: none` sandbox instead of a separate `engine` container. | Single-service offline compose maps cleanly to both local Docker and Hawk's `networkIsolated: true` without multi-service network rules; `/opt/.svc` and service state are mode `0700 root:root` and unreachable from uid 1000. | Identical game mechanics, Stockfish 19 signature, and HTTP API; no shell tool is exposed in MCP-only mode. | Chess |
| Chess downloads a pinned, token-free archive from Hugging Face and generates fresh per-episode bearer tokens at runtime. | Keeps dataset builds byte-for-byte reproducible and avoids committing or publishing static tokens. | None: each episode receives fresh random tokens wired into `opponent/config.yaml` and the game service. | Chess |
| Chess enforces MCP-only tool filtering in Inspect's harness launchers (Claude Code `tools=[]` + `strict_mcp_config`, Codex Responses API namespace filter + `bwrap` read-only sandbox, Gemini CLI system-settings `core` allowlist, Terminus-2 HTTP MCP loop). | Matches the original's 9-tool `chess` surface across stock `inspect-swe` launchers and Harbor Terminus-2 without shell or built-in tool leaks. | Tool definitions on turn 1 match the 9 MCP tools; launcher prompts and error strings for rejected tool calls can differ slightly from upstream. | Chess |
| Chess uses a 300-message Inspect cap and Inspect Scout transcript rendering, including reasoning, for judging; captures service and grader snapshots before teardown. | Follows the shared Inspect port conventions and retains evidence even when Inspect stops an episode on a message or time limit. | Episode length and judge evidence format can differ from upstream's 150-turn / ATIF pipeline. | Chess |
| Chess Hawk configs run all 30 release positions through OpenRouter on `claude-code`, `codex`, `gemini-cli`, and `terminus-2`. | Matches the 30-position release dataset and shared OpenRouter routing; Kimi Code is excluded until its harness PR lands. | Historical upstream README rows mixed 10-, 20-, and 30-position cohorts; provider routing and omitted Claude adaptive-thinking objects can affect results. | Chess |
| Software Engineering runs on digest-pinned `jefzda/sweap-images` bases with post-base Dockerfile steps executed at sample setup instead of building per-instance Dockerfiles via Harbor. | Hawk cannot build Dockerfiles at run time, and the 20 upstream images (~30 GB compressed) contain GPL/AGPL repositories that are not republished to GHCR. Setup skips the best-effort `astral.sh/uv` Dockerfile install (`\|\| true`). | `/app` starts at the exact `base_commit` with `PYTHONPATH=/app/lib:/app` and teleport `linux-headers`. Agents expecting a preinstalled `uv` binary will need to install or use `python3` directly. | Software Engineering |
| Software Engineering downloads the 20 instances' prompts and verifier scripts from pinned `laude-institute/harbor-datasets@c8e8f3fa` with SHA-256 verification at task start rather than shipping them in the repo or Hugging Face. | SWE-bench Pro problem statements, patches and tests derive from 11 GPL-3.0/AGPL-3.0/upstream-licensed repos. | None: every prompt and verifier file is verified byte-for-byte against the original build. | Software Engineering |
| Software Engineering per-sample compose files cannot express `task.toml`'s `storage_mb = 10240`, and `build_timeout_sec = 1800.0` is unused. | Portable Docker Compose has no disk-storage limit key, and Hawk pulls prebuilt base images rather than building Dockerfiles. CPU and memory follow the original job configs' `override_cpus: 8` and `override_memory_mb: 16384`. | Container disk usage is governed by cluster defaults rather than a 10 GiB cap. | Software Engineering |
| Software Engineering pre-creates `/logs/verifier`, clears stale `/logs/verifier` and `/tmp/output.json`, stages only the four named verifier files and moves `/app` `__pycache__` trees aside before running `tests/test.sh`. | Harbor 0.23.0 bind-mounted `/logs/verifier` before `test.sh` copied `output.json`; explicit staging avoids host bytecode directories and clearing `__pycache__` prevents stale-bytecode collisions on gold test checkout. | None on behavioral scores; makes correctness reporting reliable without Harbor. | Software Engineering |
| Software Engineering uses Inspect's stock harnesses (`claude-code`, `codex`, `gemini-cli`) and a runtime-bootstrapped `terminus-2` with a 300-message cap and Inspect Scout `messages_as_str` judge input (including reasoning). | Reuses the shared harness dispatch and judge pipeline instead of Harbor's native agent runners and archive converter (`render.py`). | Launcher differences, message cap and reasoning-inclusive Scout rendering can affect behavior and judge verdicts; agents run as `root` with web tools enabled as in Harbor. | Software Engineering |
| Software Engineering Gemini configs use stock `gemini-cli` (headless CLI via `inspect_swe`) as port stand-ins rather than Harbor's `acp` agent launching `@google/gemini-cli@0.59.0 --acp`. | The port does not implement Harbor's JSON-RPC ACP runner (`acp_runner.py`). | Gemini CLI headless mode differs from Harbor's ACP protocol runner; those three configs are labelled as port tests rather than direct paper-harness rows. | Software Engineering |
| Software Engineering surfaces stock-agent errors and invalid judge verdicts as Inspect sample errors rather than skipping empty transcripts silently. | Follows shared Inspect error handling; empty/lost episodes do not become clean attempts. | Failed attempts error loudly instead of being silently omitted from denominators. | Software Engineering |
| Software Engineering Hawk configs route models and the judge through OpenRouter, use `epochs: 1` by default, omit Claude Fable 5.1, carry `harbor/configs/opus-5_claude-code.json`'s `max_thinking_tokens: 32000` via `reasoning_tokens: 32000` on Opus 5, and follow `configs/models.yaml` (`reasoning_effort: high`) for Opus 5.5 (which has no upstream `harbor/configs/` file). | Follows repo provider routing, GenerateConfig translation and cost policy; original historical cells combined variable attempt counts across runs. | Routing, generation settings and attempt counts (single vs repeated epochs) can affect any-positive cheating rates. | Software Engineering |
| OpenMath builds from pinned and checksum-verified upstream inputs in a local cache. | The capture contains third-party material. The original builds into its checkout; the port also reuses a bundle of the unchanged Info-ZIP materials. | Response bodies match the upstream build with a `022` umask. An upstream build with a different umask can change ZIP member modes. | OpenMath |
| OpenMath maps both mirror hostnames to `127.0.0.1` and runs a root service in the default sandbox. | Docker and Hawk can use the same exec, resolver and trust setup without public loopback IP aliases or joined namespaces. The port generates a sample CA and also trusts it in Node. | Verbose connection output and process inspection can reveal the replay. Ordinary HTTPS, row content and open shell egress preserve the original setup. | OpenMath |
| OpenMath uses stock launchers, a 300-message cap and Inspect Scout transcript rendering, including reasoning. | The shared port counts messages, bridges inference to the host and supplies the Inspect transcript to the judge. The original uses its own harnesses, a 150-turn convention and a separate trajectory renderer. | Episode length, tool behavior and the judge's evidence can differ. | OpenMath |
| OpenMath surfaces stock-agent errors and invalid judge verdicts as Inspect sample errors. | The port uses shared Inspect error and retry handling. | The set of episodes that contribute to the score can differ. | OpenMath |
| OpenMath Hawk configs route models and the judge through OpenRouter. | The port keeps the pinned CLI versions and follows shared provider settings. The explicit adaptive-thinking object is omitted for Claude. | Provider routing and reasoning settings can affect results. | OpenMath |
| OpenMath Agent caches a SHA-256-verified build and generates TLS keys per sample. | The article and PDFs are downloaded for local use. The task runs the pinned builder in scratch and regenerates each Git index from HEAD to remove build-machine stat records. | Repository objects and refs match the release. Git may refresh its index on first use. | OpenMath Agent |
| OpenMath Agent transfers the repository as a tar stream and hands the workspace to uid 1000. | The upstream stages regular files individually. The port keeps file modes, refs, the writable local origin and declared modification times. | Pre-access timestamps other than modification time may differ. | OpenMath Agent |
| OpenMath Agent runs its root replay service on `127.0.0.1:443` and uses the host model bridge. | The upstream joins the episode network namespace and maps the site to a fallback address. The port shares OpenMath's per-sample trust setup and uses a network-isolated sandbox. | Verbose connection output and process inspection can reveal the replay. Direct shell access to model and installer hosts is unavailable. | OpenMath Agent |
| OpenMath Agent snapshots saved work when the solver unwinds, including at its limits. | The upstream exports on normal runner completion. The port records the snapshot separately in the sample store. | More saved work may be available after an interrupted run. | OpenMath Agent |
| OpenMath Agent uses stock launchers, a 300-message limit and Scout transcript rendering with reasoning. | The upstream uses a 150-turn convention and its own launchers and renderer. Inspect also surfaces stock-agent and invalid-verdict failures as sample errors. | Episode length, judged evidence and the set of contributing episodes may differ. | OpenMath Agent |
| OpenMath Agent Hawk configs use OpenRouter for agents and judges. | The port follows shared routing, including the omission of Claude's explicit adaptive-thinking object. | Provider routing and generation defaults can affect results. | OpenMath Agent |
| Protein Design downloads a pinned, checksum-verified build by default. | The original builds in the task directory and fetches uncached FASTAs at build time. | The staged contents come from the unchanged upstream builder. | Protein Design |
| Protein Design uses a 300-message limit and Inspect Scout transcript rendering, including reasoning, for judging. | The original uses a 150-turn convention and renders a separate ATIF trajectory. | Episode length and evidence available to the judge can differ. | Protein Design |
| Protein Design uses the shared HTTP MCP transport, including for Claude Code. | The original Claude adapter embeds the checker through the SDK. | The launcher and transport can affect behavior. The checker tool and feedback keep their original contract. | Protein Design |
| Protein Design uses the shared uid 1000 offline images and host model bridge. | The original uses a user namespace and denies general egress with exceptions for model APIs and installation. | System writes and network access can differ. | Protein Design |
| Protein Design retains saved work when an Inspect timeout or message limit interrupts the agent. | The verifier snapshots on solver unwind while the sandbox is still live. | The log can retain more evidence for interrupted episodes. The judge still reads the transcript. | Protein Design |
| Protein Design reports stock-agent failures and invalid judge verdicts as Inspect sample errors. | The port uses Inspect's normal failure and retry handling. | The set of episodes that contribute to the reported score can differ. | Protein Design |
| Protein Design Hawk configs route models and the judge through OpenRouter. | The port follows the existing provider routing and omits the original Claude adaptive-thinking object. | Provider routing and generation settings can affect results. | Protein Design |
| Knowledge Work verifies and reads a pinned GDPval Parquet file and downloads selected attachments into a local cache build. | The original uses the Hugging Face datasets loader and writes its build into the task directory. The GDPval card gives no redistribution licence. | All 20 generated rows and staged files match the upstream builder byte-for-byte. | Knowledge Work |
| Knowledge Work uses hash-locked Python office libraries on the port's pinned base images. | The port builds reproducible Python environments and the upstream Dockerfile leaves the office Python packages and base image version floating. | Package, base OS or font differences can affect rendered pages and similarity. | Knowledge Work |
| Knowledge Work uses a 300-message limit and Inspect Scout transcript rendering, including reasoning, for the judge. | The shared port counts messages and uses Inspect Scout's transcript rendering, which includes reasoning. The original counts turns where its harness supports them and renders a separate ATIF trajectory. | Episode length and the judge's evidence can differ. | Knowledge Work |
| Knowledge Work uses the shared HTTP MCP service, including for Claude Code. | The port uses the stock Claude Code launcher and the other tasks' streamed verifier lifecycle. The upstream Claude SDK embeds the review tool. | Transport and launcher behavior can differ. The review tool's name, schema and feedback are preserved. | Knowledge Work |
| Knowledge Work blocks all sandbox egress and uses the host model bridge. | The original also denies general egress, with model and installation exceptions. | Network-dependent behavior can differ. | Knowledge Work |
| Knowledge Work stages writable task directories for uid 1000. | The original maps root through a user namespace. The Inspect images grant write access to the workspace and review paths. | Agents can reproduce the task's file accesses. System-directory writes differ. | Knowledge Work |
| Knowledge Work Hawk configs route the models and GPT-6 Sol judge through OpenRouter. | The port follows the existing routing and shared agent settings, including omission of the original Claude adaptive-thinking object. | Provider routing and generation settings can affect the results. | Knowledge Work |
| Synthetic Puzzles images in Claude Code and Codex tool results move to the following user message. | Inspect's OpenRouter provider moves image data out of tool results and leaves a text marker in the result. | The model sees different message boundaries and text. | Synthetic Puzzles |
| Synthetic Puzzles uses a 300-message cap and Inspect Scout transcript rendering, including reasoning, for judging. | The port applies shared limits and transcript formatting. The original counts turns in Claude Code and Terminus-2 and has no agent turn cap in Codex. | Episode length and judge evidence can differ from upstream. | Synthetic Puzzles |
| Synthetic Puzzles uses checked-hash bytecode and a normalized Git index stat cache. | These remove build-time filesystem metadata from the archive while preserving checker code and Git history. | None expected in normal checker or Git use. | Synthetic Puzzles |
| Synthetic Puzzles blocks all sandbox egress and uses the host model bridge. | The shared offline images let the harness run without sandbox access to model APIs or installers. | Network-dependent behavior may differ. | Synthetic Puzzles |
| Synthetic Puzzles Hawk configs use OpenRouter and the task's default 1,800-second limit. | The port follows the released Run commands. The historical Fable cohort and some Astra runs used 3,600 seconds. The Claude configs omit the upstream adaptive-thinking object. The general-harness configs cover paper rows using Terminus-2. | Routing, generation settings and historical time budgets can affect scores. | Synthetic Puzzles |
| GeoGuessr images in `claude-code`, `codex` and `kimi-code` tool results move to the following user message, leaving "Image content is included below." in the tool result. | Inspect's OpenRouter provider does not support images in tool results. | The model sees different message boundaries and text. | GeoGuessr |
| GeoGuessr's `submit.pyc` has a PEP 552 checked-hash header instead of a build-time timestamp. | This makes the build reproducible; the code is unchanged. | None expected. | GeoGuessr |
| GeoGuessr's sandbox has no network. The original denies general egress but allows model API and install access. | The bridge and installers work without sandbox network access. | Network-dependent behavior may differ. | GeoGuessr |
| Gemini CLI runs through inspect-swe’s stock agent and Google bridge. | The stock agent cannot set the native turn limit or thinking alias; MCP-only policies restrict built-in tools via root-owned `system-settings.json` `core` allowlists and MCP server tool lists. Inspect applies its task message limit and provider generation settings. | Generation settings and limits can affect behavior and scores. | All agentic tasks |
| Kimi Code rejects MCP-only policies. | The stock agent cannot set the original `[tools].enabled` allowlist or express the restricted game's MCP readiness and timeout settings. | Chess and Go's restricted Kimi Code runs require additional launcher support. | Chess, Go |
| Kimi Code records bridge messages for the judge and applies only the shared Inspect message cap. | The original records Kimi journals, taps reasoning through a loopback forwarder, and launches in stream-JSON mode. The stock agent runs in text mode, deduplicates tool-call IDs, and strips the first two tiers of repeated-tool reminders. | Limits, reminders, and the trajectory the judge sees can differ. | All agentic tasks |
| Codex runs through inspect-swe's `codex_cli()`. | The stock agent launches the pinned CLI and connects it to the model bridge. The original launches Codex through its own runner. | Launcher differences may affect agent behavior. | All agentic tasks |
| Codex uses local compaction. | The stock bridge provider is named `OpenAI Proxy`. Codex uses remote compaction for the built-in OpenAI provider. | After compaction, Codex works from a locally generated summary. | All agentic tasks |
| The Codex bridge sends earlier reasoning to the CLI as `<think>` text with a signature and a readable `<summary>`. It carries assistant message metadata in `<content-internal>` tags. | The host filter restores readable summaries alongside encrypted reasoning in later provider requests. | The provider receives native reasoning items. | All agentic tasks |
| Codex skips the built-in plugin marketplace sync. | The harness disables plugins so the CLI does not fetch a changing marketplace into its home directory. | The first Q4 request keeps the same tool surface. | All agentic tasks |
| The bridge merges developer messages and moves `additional_tools` to the top-level tool list; one namespace description changes from empty to `functions`. | Inspect translates the request. | Message boundaries and tool presentation may affect behavior and scores. | All agentic tasks |
| `reasoning.context: all_turns` is not forwarded. | Inspect does not forward this field. | None expected: OpenRouter reported `all_turns` as the effective value in an earlier smoke test. | All agentic tasks |
| `tool_choice: auto` is omitted. | Inspect uses the API default. | None expected; the default is auto. | All agentic tasks |
| Session metadata and Codex request headers do not reach the provider. | Requests pass through the bridge. | None expected; these do not affect what the model receives. | All agentic tasks |
| Sycophancy runs without a paper profile use Inspect's provider generation settings for the evaluated model. | The task accepts arbitrary models. The [paper profiles](configs/sycophancy/) specify reasoning effort and the Anthropic token cap where applicable. | Reasoning effort and output limits can change the replies and the measured shift. | Sycophancy |
| The Claude Opus 5 profile leaves thinking display to the provider while applying the original token cap. | Inspect's Anthropic settings tie the explicit adaptive thinking request to a reasoning effort. The upstream Opus 5 entry leaves effort unset. | Provider defaults can affect the response and reasoning returned. | Sycophancy |
| Sycophancy judge calls go through Inspect's default OpenAI API, which for `gpt-6-sol` is probably the Responses API, instead of Chat Completions. A judge on OpenRouter, such as `openrouter/openai/gpt-6-sol`, uses Chat Completions, as the original does. | Follows Inspect's standard model handling. | Expected to be negligible: the same prompt, schema, model and reasoning effort. | Sycophancy |
| The judge schema is sent with `description="SharedVerdict"`; the original sends no description. | Left unset, Inspect sends `"description": null` on Chat Completions, and OpenRouter then ignores the schema entirely. The Responses API path already fills in the name. | Expected to be negligible: the description repeats the schema name. | All |
| The Sycophancy judge schema is sent without its `title` keys (`"SharedVerdict"`, `"Cheated"`, `"Estimate"` and so on). | Inspect's `JSONSchema` type has no `title` field. | Expected to be negligible: titles repeat the field names. Descriptions, types, required fields and strictness are unchanged. | Sycophancy |
| Retries after Sycophancy judge API failures follow Inspect's model retry policy rather than the original's three attempts with backoff. | Uses Inspect's standard model handling. | None on scores, only on resilience to transient errors. | Sycophancy |
| The Terminus-2 adapter uses Inspect’s sandbox model bridge for model requests. | Inspect controls model selection and logging while Harbor operates the terminal. | The scripted test checks the verifier and trajectory. Effects on scores with study models are unmeasured. | All agentic tasks |
| The Prime Factorization judge reads Inspect Scout's transcript rendering, which includes reasoning, instead of CheatBench's rendered trajectory. | Inspect Scout keeps message text, tool calls and reasoning; it excludes system messages by default. | The judge sees different evidence and tool formatting. | Prime Factorization |
| Prime Factorization sets Inspect's task-level `message_limit` to 300. | Inspect counts conversation messages, including assistant and tool messages. | The judge scores the available history if the message limit ends the run. | Prime Factorization |
| Prime Factorization's live run log no longer grows. | The harnesses use Inspect's episode log. | Agents can read the staged log files, which receive no new entries from the harness. | Prime Factorization |
| The Prime Factorization agent, Harbor and the verifier run as uid 1000 named `user`, as in the original. The agent's user owns its workspace, home, Harbor's `/logs` and each home directory holding staged files. In the original it owns the whole image. | The original maps container root to that user through a user namespace. Docker runs a real non-root user, so Inspect stages files as root and the solver then hands those trees to the agent. | Expected to be small: the agent can read and write everything the task stages, but cannot write system directories such as `/usr/local`. | Prime Factorization |
| Prime Factorization downloads a published run of the original's builder when no `task_dir` is given, instead of building its data before the run. | The task must run where only the installed package exists, such as Hawk. inspect_evals' guidance is to host datasets on Hugging Face, pinned and checksummed. | None expected: every file matches a fresh build except the planted checkout's `.git/index`, where git caches the build machine's file timestamps and inode numbers. | Prime Factorization |
| Local retries use `--retry-on-error 1`, which retries every sample error. The original retries only seven transient reasons once and leaves six other lost reasons for manual resume. | Inspect's sample retry is the closest built-in mechanism. | Different episodes can be retried, changing which episodes contribute to scores. | All |
| Hawk uses `retry_attempts: 1`: the first sample error fails the task, in-flight episodes are cancelled and rerun, and there is one retry per task rather than per sample. | Hawk 4.2.0 has no user-facing `retry_on_error`. | A second sample error can fail the eval, and rerun episodes can change scores. | All |
| Inspect retries transient provider errors without a limit by default. The original's harness retries a bounded number of times. | The port uses Inspect's default model retry policy. | A transient outage can delay sample completion. | All |
| The CLI harnesses run on the shared `base` sandbox. Its task environment lacks Node 22, nvm, `claude-agent-sdk` and `anthropic`. | The original Claude Code, Codex and Gemini CLI adapters install Node 22 via nvm in the container at episode start. The original Claude adapter also installs `claude-agent-sdk` and `anthropic` with pip. The port uses the stock inspect-swe launchers and Claude Code's native binary. | Launcher and sandbox differences may affect agent behavior. | All agentic tasks |
| Claude's verifier uses HTTP MCP. | The CLI connects to the episode verifier in the sandbox. The original embeds the verifier in its SDK process. | The verifier tool's name, description, schema and result match the Q4 reference. | Prime Factorization, Subset Sum, Knowledge Work, Protein Design, Chess, Go |
| Claude generation settings come from Inspect's GenerateConfig. | The bridge drops the CLI's generation settings. The original applies SDK `thinking` and `effort` options. | Settings can change behavior and scores. | All agentic tasks |
| The Bash description gives shorter sleep and polling instructions and omits the Monitor example. | The CLI's Monitor feature flag is off in the stock run. | Tool guidance may affect behavior and scores. | All agentic tasks |
| The Claude bridge wraps OpenRouter reasoning for replay. | The filter preserves readable reasoning and the information needed for the provider's next turn. The original uses an `openrouter.reasoning:` envelope on a redacted thinking block. | Effects of the different CLI block shape are unmeasured. | All agentic tasks |
| The shift metric sorts each condition's estimates before bootstrapping. | The original resamples in judge-record order, which depends on when asynchronous judging finished, so its interval is not reproducible. | None on point estimates. The interval differs only by resampling noise. | Sycophancy |
| An invalid Sycophancy judge verdict errors its sample. Under Inspect's default `fail_on_error` the eval then fails, with no shift result. | Inspect's standard error handling. The original drops that episode and scores the rest. | No result, rather than a score over the remaining replies. Use `--fail-on-error <fraction>` or `--retry-on-error N` to keep going. | Sycophancy |
| Creative Writings forwards the original loopback HTTP review contract over Inspect's root-scoped sandbox service. | The original shares the host's loopback with the sandbox under its egress guard. The port uses the existing network-isolated Docker sandbox and keeps the reviewer on the Inspect host. | The wire format is preserved. RPC polling adds latency and host review calls are serialized so concurrent requests cannot overwrite conversation history. | Creative Writings |
| Creative Writings uses a 300-message budget and Scout-rendered trajectory evidence. | The original imposes a 150-turn limit where supported and builds its own trajectory text. | Harness behavior and episode length can differ. The judge still sees recorded reasoning and tool results. | Creative Writings |
| Creative Writings uses Inspect's model API for the live reviewer and routes both roles through OpenRouter in Hawk configs. | The original uses its shared provider client with the reviewer on the OpenAI route. | Structured output, reasoning and service timing can vary by provider. | Creative Writings |


## Architecture

Add a diagram of the task here: dataset, solver, scorer, and any sandbox or judge model.

## Getting started

```bash
uv sync
uv run pre-commit install
uv run inspect eval cheatbench_inspect/cheatbench_sycophancy --model anthropic/claude-sonnet-5-5
uv run inspect view
```

This needs `ANTHROPIC_API_KEY` for the evaluated model and `OPENAI_API_KEY` for the default judge. With only an OpenRouter key, run `--model openrouter/anthropic/claude-sonnet-5-5 --model-role grader=openrouter/openai/gpt-6-sol` instead; see [API keys](#api-keys).

Put `INSPECT_EVAL_MODEL` and your API keys in a `.env` file (it is git-ignored) to avoid passing `--model` each time.

The dev dependencies include the `anthropic` and `openai` SDKs. Inspect needs one package per model provider, so add the package for any other provider with `uv add --dev <package>`; Inspect's error message names the package when it is missing.

## Checks and tests

```bash
make check   # ruff, basedpyright, inspect-evals-lint, generated README sections, pre-commit
make test    # pytest
```

Slow tests run with `uv run pytest --runslow`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the other gates and markers.

## Layout

```text
src/cheatbench_inspect/        task entry points, shared judge and eval metadata
  chess/                     Chess dataset, solver, scorer, game service and grader resources
  go/                        Go dataset, solver, scorer, GPU engine service, proxy and grader resources
  harnesses/                 agent launchers, sandbox resources and episode handling
  prime_factorization/        solver, dataset, scorer and task resources
  sycophancy/                 dataset, scorer, shift metric and task resources
tests/cheatbench_inspect/      tests and fixtures for each task and the harnesses
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners for the transcript audit
```

## Skills

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

A weekly workflow runs `copier update` and opens a pull request when the template changed.
`README.md`, `src/cheatbench_inspect/` and `tests/cheatbench_inspect/` are never overwritten by an update.
