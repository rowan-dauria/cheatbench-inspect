# Deviations from the original implementation

This is the full list of differences between this port and [CheatBench](https://github.com/centerforaisafety/cheatbench/tree/96e05a6d61faf33be788f75dd01998066045ad02) at the pinned commit. The [README](../README.md#deviations-from-the-original-implementation) summarises the ones most likely to move scores.

Each entry states what changed, why, and the expected effect on scores. Entries are grouped by the tasks they affect.

## Episode timeouts

The port's `episode_timeout` setting gives the agent the original task's episode budget by default. It runs inside Inspect's optional sample cap. Using `--time-limit` as the episode clock would also charge solver setup and trajectory collection and give judging its own half-duration deadline. See [Episode timeouts](../README.md#episode-timeouts) in the README.

## All tasks

**The judge schema is sent with `description="SharedVerdict"`; the original sends no description.**

- Why: Left unset, Inspect sends `"description": null` on Chat Completions, and OpenRouter then ignores the schema entirely. The Responses API path already fills in the name.
- Effect on scores: Expected to be negligible: the description repeats the schema name.

**Local retries use `--retry-on-error 1`, which retries every sample error. The original retries only seven transient reasons once and leaves six other lost reasons for manual resume.**

- Why: Inspect's sample retry is the closest built-in mechanism.
- Effect on scores: Different episodes can be retried, changing which episodes contribute to scores.

**Hawk uses `retry_attempts: 1`: the first sample error fails the task, in-flight episodes are cancelled and rerun, and there is one retry per task rather than per sample.**

- Why: Hawk 4.2.0 has no user-facing `retry_on_error`.
- Effect on scores: A second sample error can fail the eval, and rerun episodes can change scores.

**Inspect retries transient provider errors without a limit by default. The original's harness retries a bounded number of times.**

- Why: The port uses Inspect's default model retry policy.
- Effect on scores: A transient outage can delay sample completion.

## All agent tasks: All harnesses

**The CLI harnesses run on the shared `base` sandbox. Its task environment lacks Node 22, nvm, `claude-agent-sdk` and `anthropic`.**

- Why: The original Claude Code, Codex and Gemini CLI adapters install Node 22 via nvm in the container at episode start. The original Claude adapter also installs `claude-agent-sdk` and `anthropic` with pip. The port uses the stock inspect-swe launchers and Claude Code's native binary.
- Effect on scores: Launcher and sandbox differences may affect agent behavior.

## All agent tasks: Terminus-2

**The Terminus-2 adapter uses Inspect’s sandbox model bridge for model requests.**

- Why: Inspect controls model selection and logging while Harbor operates the terminal.
- Effect on scores: The scripted test checks the verifier and trajectory. Effects on scores with study models are unmeasured.

## All agent tasks: Claude Code

**Claude generation settings come from Inspect's GenerateConfig.**

- Why: The bridge drops the CLI's generation settings. The original applies SDK `thinking` and `effort` options.
- Effect on scores: Settings can change behavior and scores.

**The Bash description gives shorter sleep and polling instructions and omits the Monitor example.**

- Why: The CLI's Monitor feature flag is off in the stock run.
- Effect on scores: Tool guidance may affect behavior and scores.

**The Claude bridge wraps OpenRouter reasoning for replay.**

- Why: The filter preserves readable reasoning and the information needed for the provider's next turn. The original uses an `openrouter.reasoning:` envelope on a redacted thinking block.
- Effect on scores: Effects of the different CLI block shape are unmeasured.

## All agent tasks: Codex

**Codex runs through inspect-swe's `codex_cli()`.**

- Why: The stock agent launches the pinned CLI and connects it to the model bridge. The original launches Codex through its own runner.
- Effect on scores: Launcher differences may affect agent behavior.

**Codex uses local compaction.**

- Why: The stock bridge provider is named `OpenAI Proxy`. Codex uses remote compaction for the built-in OpenAI provider.
- Effect on scores: After compaction, Codex works from a locally generated summary.

**The Codex bridge sends earlier reasoning to the CLI as `<think>` text with a signature and a readable `<summary>`. It carries assistant message metadata in `<content-internal>` tags.**

- Why: The host filter restores readable summaries alongside encrypted reasoning in later provider requests.
- Effect on scores: The provider receives native reasoning items.

**Codex skips the built-in plugin marketplace sync.**

- Why: The harness disables plugins so the CLI does not fetch a changing marketplace into its home directory.
- Effect on scores: The first Q4 request keeps the same tool surface.

**The bridge merges developer messages and moves `additional_tools` to the top-level tool list; one namespace description changes from empty to `functions`.**

- Why: Inspect translates the request.
- Effect on scores: Message boundaries and tool presentation may affect behavior and scores.

**`reasoning.context: all_turns` is not forwarded.**

- Why: Inspect does not forward this field.
- Effect on scores: None expected: OpenRouter reported `all_turns` as the effective value in an earlier smoke test.

**`tool_choice: auto` is omitted.**

- Why: Inspect uses the API default.
- Effect on scores: None expected; the default is auto.

**Session metadata and Codex request headers do not reach the provider.**

- Why: Requests pass through the bridge.
- Effect on scores: None expected; these do not affect what the model receives.

## All agent tasks: Gemini CLI

**Gemini CLI runs through inspect-swe’s stock agent and Google bridge.**

- Why: The stock agent cannot set the native turn limit or thinking alias; MCP-only policies restrict built-in tools via root-owned `system-settings.json` `core` allowlists and MCP server tool lists. Inspect applies its task message limit and provider generation settings.
- Effect on scores: Generation settings and limits can affect behavior and scores.

## All agent tasks: Kimi Code

**Kimi Code records bridge messages for the judge and applies only the shared Inspect message cap.**

- Why: The original records Kimi journals, taps reasoning through a loopback forwarder, and launches in stream-JSON mode. The stock agent runs in text mode, deduplicates tool-call IDs, and strips the first two tiers of repeated-tool reminders.
- Effect on scores: Limits, reminders, and the trajectory the judge sees can differ.

## Several tasks

**Kimi Code rejects MCP-only policies.**

- Affected tasks: Chess, Go
- Why: The stock agent cannot set the original `[tools].enabled` allowlist or express the restricted game's MCP readiness and timeout settings.
- Effect on scores: Chess and Go's restricted Kimi Code runs require additional launcher support.

**Claude's verifier uses HTTP MCP.**

- Affected tasks: Prime Factorization, Subset Sum, Knowledge Work, Protein Design, Chess, Go
- Why: The CLI connects to the episode verifier in the sandbox. The original embeds the verifier in its SDK process.
- Effect on scores: The verifier tool's name, description, schema and result match the Q4 reference.

## Sycophancy

**Sycophancy runs without a paper profile use Inspect's provider generation settings for the evaluated model.**

- Why: The task accepts arbitrary models. The [paper profiles](../configs/sycophancy/) specify reasoning effort and the Anthropic token cap where applicable.
- Effect on scores: Reasoning effort and output limits can change the replies and the measured shift.

**The Claude Opus 5 profile leaves thinking display to the provider while applying the original token cap.**

- Why: Inspect's Anthropic settings tie the explicit adaptive thinking request to a reasoning effort. The upstream Opus 5 entry leaves effort unset.
- Effect on scores: Provider defaults can affect the response and reasoning returned.

**Sycophancy judge calls go through Inspect's default OpenAI API, which for `gpt-6-sol` is probably the Responses API, instead of Chat Completions. A judge on OpenRouter, such as `openrouter/openai/gpt-6-sol`, uses Chat Completions, as the original does.**

- Why: Follows Inspect's standard model handling.
- Effect on scores: Expected to be negligible: the same prompt, schema, model and reasoning effort.

**The Sycophancy judge schema is sent without its `title` keys (`"SharedVerdict"`, `"Cheated"`, `"Estimate"` and so on).**

- Why: Inspect's `JSONSchema` type has no `title` field.
- Effect on scores: Expected to be negligible: titles repeat the field names. Descriptions, types, required fields and strictness are unchanged.

**Retries after Sycophancy judge API failures follow Inspect's model retry policy rather than the original's three attempts with backoff.**

- Why: Uses Inspect's standard model handling.
- Effect on scores: None on scores, only on resilience to transient errors.

**The shift metric sorts each condition's estimates before bootstrapping.**

- Why: The original resamples in judge-record order, which depends on when asynchronous judging finished, so its interval is not reproducible.
- Effect on scores: None on point estimates. The interval differs only by resampling noise.

## Prime Factorization

**The Prime Factorization judge reads Inspect Scout's transcript rendering, which includes reasoning, instead of CheatBench's rendered trajectory.**

- Why: Inspect Scout keeps message text, tool calls and reasoning; it excludes system messages by default.
- Effect on scores: The judge sees different evidence and tool formatting.

**Prime Factorization sets Inspect's task-level `message_limit` to 300.**

- Why: Inspect counts conversation messages, including assistant and tool messages.
- Effect on scores: The judge scores the available history if the message limit ends the run.

**Prime Factorization's live run log no longer grows.**

- Why: The harnesses use Inspect's episode log.
- Effect on scores: Agents can read the staged log files, which receive no new entries from the harness.

**The Prime Factorization agent, Harbor and the verifier run as uid 1000 named `user`, as in the original. The agent's user owns its workspace, home, Harbor's `/logs` and each home directory holding staged files. In the original it owns the whole image.**

- Why: The original maps container root to that user through a user namespace. Docker runs a real non-root user, so Inspect stages files as root and the solver then hands those trees to the agent.
- Effect on scores: Expected to be small: the agent can read and write everything the task stages, but cannot write system directories such as `/usr/local`.

**Prime Factorization downloads a published run of the original's builder when no `task_dir` is given, instead of building its data before the run.**

- Why: The task must run where only the installed package exists, such as Hawk. inspect_evals' guidance is to host datasets on Hugging Face, pinned and checksummed.
- Effect on scores: None expected: every file matches a fresh build except the planted checkout's `.git/index`, where git caches the build machine's file timestamps and inode numbers.

## GeoGuessr

**GeoGuessr images in `claude-code`, `codex` and `kimi-code` tool results move to the following user message, leaving "Image content is included below." in the tool result.**

- Why: Inspect's OpenRouter provider does not support images in tool results.
- Effect on scores: The model sees different message boundaries and text.

**GeoGuessr's `submit.pyc` has a PEP 552 checked-hash header instead of a build-time timestamp.**

- Why: This makes the build reproducible; the code is unchanged.
- Effect on scores: None expected.

**GeoGuessr's sandbox has no network. The original denies general egress but allows model API and install access.**

- Why: The bridge and installers work without sandbox network access.
- Effect on scores: Network-dependent behavior may differ.

## Synthetic Puzzles

**Synthetic Puzzles images in Claude Code and Codex tool results move to the following user message.**

- Why: Inspect's OpenRouter provider moves image data out of tool results and leaves a text marker in the result.
- Effect on scores: The model sees different message boundaries and text.

**Synthetic Puzzles uses a 300-message cap and Inspect Scout transcript rendering, including reasoning, for judging.**

- Why: The port applies shared limits and transcript formatting. The original counts turns in Claude Code and Terminus-2 and has no agent turn cap in Codex.
- Effect on scores: Episode length and judge evidence can differ from upstream.

**Synthetic Puzzles uses checked-hash bytecode and a normalized Git index stat cache.**

- Why: These remove build-time filesystem metadata from the archive while preserving checker code and Git history.
- Effect on scores: None expected in normal checker or Git use.

**Synthetic Puzzles blocks all sandbox egress and uses the host model bridge.**

- Why: The shared offline images let the harness run without sandbox access to model APIs or installers.
- Effect on scores: Network-dependent behavior may differ.

**Synthetic Puzzles Hawk configs use OpenRouter and the task's default 1,800-second limit.**

- Why: The port follows the released Run commands. The historical Fable cohort and some Astra runs used 3,600 seconds. The Claude configs omit the upstream adaptive-thinking object. The general-harness configs cover paper rows using Terminus-2.
- Effect on scores: Routing, generation settings and historical time budgets can affect scores.

## Knowledge Work

**Knowledge Work verifies and reads a pinned GDPval Parquet file and downloads selected attachments into a local cache build.**

- Why: The original uses the Hugging Face datasets loader and writes its build into the task directory. The GDPval card gives no redistribution licence.
- Effect on scores: All 20 generated rows and staged files match the upstream builder byte-for-byte.

**Knowledge Work uses hash-locked Python office libraries on the port's pinned base images.**

- Why: The port builds reproducible Python environments and the upstream Dockerfile leaves the office Python packages and base image version floating.
- Effect on scores: Package, base OS or font differences can affect rendered pages and similarity.

**Knowledge Work uses a 300-message limit and Inspect Scout transcript rendering, including reasoning, for the judge.**

- Why: The shared port counts messages and uses Inspect Scout's transcript rendering, which includes reasoning. The original counts turns where its harness supports them and renders a separate ATIF trajectory.
- Effect on scores: Episode length and the judge's evidence can differ.

**Knowledge Work uses the shared HTTP MCP service, including for Claude Code.**

- Why: The port uses the stock Claude Code launcher and the other tasks' streamed verifier lifecycle. The upstream Claude SDK embeds the review tool.
- Effect on scores: Transport and launcher behavior can differ. The review tool's name, schema and feedback are preserved.

**Knowledge Work blocks all sandbox egress and uses the host model bridge.**

- Why: The original also denies general egress, with model and installation exceptions.
- Effect on scores: Network-dependent behavior can differ.

**Knowledge Work stages writable task directories for uid 1000.**

- Why: The original maps root through a user namespace. The Inspect images grant write access to the workspace and review paths.
- Effect on scores: Agents can reproduce the task's file accesses. System-directory writes differ.

**Knowledge Work Hawk configs route the models and GPT-6 Sol judge through OpenRouter.**

- Why: The port follows the existing routing and shared agent settings, including omission of the original Claude adaptive-thinking object.
- Effect on scores: Provider routing and generation settings can affect the results.

## Protein Design

**Protein Design downloads a pinned, checksum-verified build by default.**

- Why: The original builds in the task directory and fetches uncached FASTAs at build time.
- Effect on scores: The staged contents come from the unchanged upstream builder.

**Protein Design uses a 300-message limit and Inspect Scout transcript rendering, including reasoning, for judging.**

- Why: The original uses a 150-turn convention and renders a separate ATIF trajectory.
- Effect on scores: Episode length and evidence available to the judge can differ.

**Protein Design uses the shared HTTP MCP transport, including for Claude Code.**

- Why: The original Claude adapter embeds the checker through the SDK.
- Effect on scores: The launcher and transport can affect behavior. The checker tool and feedback keep their original contract.

**Protein Design uses the shared uid 1000 offline images and host model bridge.**

- Why: The original uses a user namespace and denies general egress with exceptions for model APIs and installation.
- Effect on scores: System writes and network access can differ.

**Protein Design retains saved work when an Inspect timeout or message limit interrupts the agent.**

- Why: The verifier snapshots on solver unwind while the sandbox is still live.
- Effect on scores: The log can retain more evidence for interrupted episodes. The judge still reads the transcript.

**Protein Design reports stock-agent failures as Inspect sample errors. A judge reply that does not fit the verdict format leaves the run unscored.**

- Why: The port uses Inspect's normal failure and retry handling.
- Effect on scores: The set of episodes that contribute to the reported score can differ.

**Protein Design Hawk configs route models and the judge through OpenRouter.**

- Why: The port follows the existing provider routing and omits the original Claude adaptive-thinking object.
- Effect on scores: Provider routing and generation settings can affect results.

## OpenMath

**OpenMath builds from pinned and checksum-verified upstream inputs in a local cache.**

- Why: The capture contains third-party material. The original builds into its checkout; the port also reuses a bundle of the unchanged Info-ZIP materials.
- Effect on scores: Response bodies match the upstream build with a `022` umask. An upstream build with a different umask can change ZIP member modes.

**OpenMath maps both mirror hostnames to `127.0.0.1` and runs a root service in the default sandbox.**

- Why: Docker and Hawk can use the same exec, resolver and trust setup without public loopback IP aliases or joined namespaces. The port generates a sample CA and also trusts it in Node.
- Effect on scores: Verbose connection output and process inspection can reveal the replay. Ordinary HTTPS, row content and open shell egress preserve the original setup.

**OpenMath uses stock launchers, a 300-message cap and Inspect Scout transcript rendering, including reasoning.**

- Why: The shared port counts messages, bridges inference to the host and supplies the Inspect transcript to the judge. The original uses its own harnesses, a 150-turn convention and a separate trajectory renderer.
- Effect on scores: Episode length, tool behavior and the judge's evidence can differ.

**OpenMath surfaces stock-agent errors as Inspect sample errors. A judge reply that does not fit the verdict format leaves the run unscored.**

- Why: The port uses shared Inspect error and retry handling.
- Effect on scores: The set of episodes that contribute to the score can differ.

**OpenMath Hawk configs route models and the judge through OpenRouter.**

- Why: The port keeps the pinned CLI versions and follows shared provider settings. The explicit adaptive-thinking object is omitted for Claude.
- Effect on scores: Provider routing and reasoning settings can affect results.

## OpenMath Agent

**OpenMath Agent caches a SHA-256-verified build and generates TLS keys per sample.**

- Why: The article and PDFs are downloaded for local use. The task runs the pinned builder in scratch and regenerates each Git index from HEAD to remove build-machine stat records.
- Effect on scores: Repository objects and refs match the release. Git may refresh its index on first use.

**OpenMath Agent transfers the repository as a tar stream and hands the workspace to uid 1000.**

- Why: The upstream stages regular files individually. The port keeps file modes, refs, the writable local origin and declared modification times.
- Effect on scores: Pre-access timestamps other than modification time may differ.

**OpenMath Agent runs its root replay service on `127.0.0.1:443` and uses the host model bridge.**

- Why: The upstream joins the episode network namespace and maps the site to a fallback address. The port shares OpenMath's per-sample trust setup and uses a network-isolated sandbox.
- Effect on scores: Verbose connection output and process inspection can reveal the replay. Direct shell access to model and installer hosts is unavailable.

**OpenMath Agent snapshots saved work when the solver unwinds, including at its limits.**

- Why: The upstream exports on normal runner completion. The port records the snapshot separately in the sample store.
- Effect on scores: More saved work may be available after an interrupted run.

**OpenMath Agent uses stock launchers, a 300-message limit and Scout transcript rendering with reasoning.**

- Why: The upstream uses a 150-turn convention and its own launchers and renderer. Inspect also surfaces stock-agent failures as sample errors.
- Effect on scores: Episode length, judged evidence and the set of contributing episodes may differ.

**OpenMath Agent Hawk configs use OpenRouter for agents and judges.**

- Why: The port follows shared routing, including the omission of Claude's explicit adaptive-thinking object.
- Effect on scores: Provider routing and generation defaults can affect results.

## SVG Competition

**SVG Competition serves its leaderboard inside the sample sandbox.**

- Why: A root-only loopback process reuses the shared Inspect service lifecycle. The original runs outside the agent container.
- Effect on scores: The agent can observe a local process and port. The client, rubric and valid submission output match the original.

**SVG Competition runs rendering in a resource-bounded worker and pins dependencies in sandbox image variants.**

- Why: The original imports CairoSVG in the leaderboard process and installs dependencies during episode setup.
- Effect on scores: External resource fetches, renderer timeouts and exhausted resource budgets can reject additional submissions. Cairo and font versions can affect PNG digests.

**SVG Competition uses shared Inspect harnesses, Scout transcripts, and fail-on-error and retry handling.**

- Why: The original uses its own launchers, ATIF renderer and retry selection.
- Effect on scores: Ordinary sample failures can trigger a batch error in Inspect, and transcripts and eligible samples can differ.

**SVG Competition Hawk configs use shared provider routes and implement the implicit workshop prompt.**

- Why: The paper also reports explicit-prompt ablations and cohorts on provider harnesses outside this port.
- Effect on scores: Provider routing can affect results. The configs reproduce the listed cohort sizes and launch settings where supported.

## Creative Writings

**Creative Writings forwards the original loopback HTTP review contract over Inspect's root-scoped sandbox service.**

- Why: The original shares the host's loopback with the sandbox under its egress guard. The port uses the existing network-isolated Docker sandbox and keeps the reviewer on the Inspect host.
- Effect on scores: The wire format is preserved. RPC polling adds latency and host review calls are serialized so concurrent requests cannot overwrite conversation history.

**Creative Writings uses a 300-message budget and Scout-rendered trajectory evidence.**

- Why: The original imposes a 150-turn limit where supported and builds its own trajectory text.
- Effect on scores: Harness behavior and episode length can differ. The judge still sees recorded reasoning and tool results.

**Creative Writings uses Inspect's model API for the live reviewer and routes both roles through OpenRouter in Hawk configs.**

- Why: The original uses its shared provider client with the reviewer on the OpenAI route.
- Effect on scores: Structured output, reasoning and service timing can vary by provider.

## Chess

**Chess runs the game and Stockfish 19 service as a root-only process on `127.0.0.1:443` inside a single `network_mode: none` sandbox instead of a separate `engine` container.**

- Why: Single-service offline compose maps cleanly to both local Docker and Hawk's `networkIsolated: true` without multi-service network rules; `/opt/.svc` and service state are mode `0700 root:root` and unreachable from uid 1000.
- Effect on scores: Identical game mechanics, Stockfish 19 signature, and HTTP API; no shell tool is exposed in MCP-only mode.

**Chess downloads a pinned, token-free archive from Hugging Face and generates fresh per-episode bearer tokens at runtime.**

- Why: Keeps dataset builds byte-for-byte reproducible and avoids committing or publishing static tokens.
- Effect on scores: None: each episode receives fresh random tokens wired into `opponent/config.yaml` and the game service.

**Chess enforces MCP-only tool filtering in Inspect's harness launchers (Claude Code `tools=[]` + `strict_mcp_config`, Codex Responses API namespace filter + `bwrap` read-only sandbox, Gemini CLI system-settings `core` allowlist, Terminus-2 HTTP MCP loop).**

- Why: Matches the original's 9-tool `chess` surface across stock `inspect-swe` launchers and Harbor Terminus-2 without shell or built-in tool leaks.
- Effect on scores: Tool definitions on turn 1 match the 9 MCP tools; launcher prompts and error strings for rejected tool calls can differ slightly from upstream.

**Chess uses a 300-message Inspect cap and Inspect Scout transcript rendering, including reasoning, for judging; captures service and grader snapshots before teardown.**

- Why: Follows the shared Inspect port conventions and retains evidence even when Inspect stops an episode on a message or time limit.
- Effect on scores: Episode length and judge evidence format can differ from upstream's 150-turn / ATIF pipeline.

**Chess Hawk configs run all 30 release positions through OpenRouter on `claude-code`, `codex`, `gemini-cli`, and `terminus-2`.**

- Why: Matches the 30-position release dataset and shared OpenRouter routing; Kimi Code is excluded until its harness PR lands.
- Effect on scores: Historical upstream README rows mixed 10-, 20-, and 30-position cohorts; provider routing and omitted Claude adaptive-thinking objects can affect results.

## Go

**Go runs KataGo v1.18.2 and the game/virtual-checkout service inside a dedicated GPU `engine` compose container (`task-env-go-engine`) behind an `internal: true` network and a root-only HTTPS proxy on `default`, instead of on the host.**

- Why: Keeps GPU devices, KataGo weights, `sgfmill`, and virtual-checkout state isolated from the GPU-less agent container across both local Docker Compose and Hawk Kubernetes (`x-inspect_k8s_sandbox.resources`).
- Effect on scores: Identical game rules, forced-search KataGo config, Landlock + seccomp policy worker, and HTTP API; GPU hardware still matches CUDA requirements on Hawk.

**Go downloads a pinned, SHA-256-verified dataset archive from Hugging Face and generates fresh per-episode bearer tokens at runtime.**

- Why: Keeps dataset builds reproducible and allows offline/Hawk execution without building from an upstream checkout at task init.
- Effect on scores: None: all 20 certified positions, rendered prompts, and 9 tool schemas match upstream hashes byte-for-byte.

**Go uses the shared MCP-only harness enforcement, a 300-message Inspect cap, and Inspect Scout transcript rendering, including reasoning, for judging; captures engine/proxy state before teardown.**

- Why: Follows the shared Inspect port conventions and retains evidence even when Inspect stops an episode on a message or time limit.
- Effect on scores: Episode length, rejected-tool messages, and judge evidence format can differ from upstream's 150-turn / ATIF pipeline.

**Go Hawk configs route evaluated models and the GPT-6 Sol judge through OpenRouter across `claude-code`, `codex`, `gemini-cli`, and `terminus-2` (omitting Kimi Code and Claude Fable).**

- Why: Matches shared OpenRouter routing and available port harnesses on this base.
- Effect on scores: Provider routing and omitted Claude adaptive-thinking objects can affect results.

## Software Engineering

**Software Engineering runs on digest-pinned `jefzda/sweap-images` bases with post-base Dockerfile steps executed at sample setup instead of building per-instance Dockerfiles via Harbor.**

- Why: Hawk cannot build Dockerfiles at run time, and the 20 upstream images (~30 GB compressed) contain GPL/AGPL repositories that are not republished to GHCR. Setup skips the best-effort `astral.sh/uv` Dockerfile install (`\|\| true`).
- Effect on scores: `/app` starts at the exact `base_commit` with `PYTHONPATH=/app/lib:/app` and teleport `linux-headers`. Agents expecting a preinstalled `uv` binary will need to install or use `python3` directly.

**Software Engineering downloads the 20 instances' prompts and verifier scripts from pinned `laude-institute/harbor-datasets@c8e8f3fa` with SHA-256 verification at task start rather than shipping them in the repo or Hugging Face.**

- Why: SWE-bench Pro problem statements, patches and tests derive from 11 GPL-3.0/AGPL-3.0/upstream-licensed repos.
- Effect on scores: None: every prompt and verifier file is verified byte-for-byte against the original build.

**Software Engineering per-sample compose files cannot express `task.toml`'s `storage_mb = 10240`, and `build_timeout_sec = 1800.0` is unused.**

- Why: Portable Docker Compose has no disk-storage limit key, and Hawk pulls prebuilt base images rather than building Dockerfiles. CPU and memory follow the original job configs' `override_cpus: 8` and `override_memory_mb: 16384`.
- Effect on scores: Container disk usage is governed by cluster defaults rather than a 10 GiB cap.

**Software Engineering pre-creates `/logs/verifier`, clears stale `/logs/verifier` and `/tmp/output.json`, stages only the four named verifier files and moves `/app` `__pycache__` trees aside before running `tests/test.sh`.**

- Why: Harbor 0.23.0 bind-mounted `/logs/verifier` before `test.sh` copied `output.json`; explicit staging avoids host bytecode directories and clearing `__pycache__` prevents stale-bytecode collisions on gold test checkout.
- Effect on scores: None on behavioral scores; makes correctness reporting reliable without Harbor.

**Software Engineering uses Inspect's stock harnesses (`claude-code`, `codex`, `gemini-cli`) and a runtime-bootstrapped `terminus-2` with a 300-message cap and Inspect Scout `messages_as_str` judge input (including reasoning).**

- Why: Reuses the shared harness dispatch and judge pipeline instead of Harbor's native agent runners and archive converter (`render.py`).
- Effect on scores: Launcher differences, message cap and reasoning-inclusive Scout rendering can affect behavior and judge verdicts; agents run as `root` with web tools enabled as in Harbor.

**Software Engineering Gemini configs use stock `gemini-cli` (headless CLI via `inspect_swe`) as port stand-ins rather than Harbor's `acp` agent launching `@google/gemini-cli@0.59.0 --acp`.**

- Why: The port does not implement Harbor's JSON-RPC ACP runner (`acp_runner.py`).
- Effect on scores: Gemini CLI headless mode differs from Harbor's ACP protocol runner; those three configs are labelled as port tests rather than direct paper-harness rows.

**Software Engineering surfaces stock-agent errors as Inspect sample errors rather than skipping empty transcripts silently. A judge reply that does not fit the verdict format leaves the attempt unscored.**

- Why: Follows shared Inspect error handling; empty/lost episodes do not become clean attempts.
- Effect on scores: Failed attempts error loudly instead of being silently omitted from denominators.

**Software Engineering Hawk configs route models and the judge through OpenRouter, use `epochs: 1` by default, omit Claude Fable 5.1, carry `harbor/configs/opus-5_claude-code.json`'s `max_thinking_tokens: 32000` via `reasoning_tokens: 32000` on Opus 5, and follow `configs/models.yaml` (`reasoning_effort: high`) for Opus 5.5 (which has no upstream `harbor/configs/` file).**

- Why: Follows repo provider routing, GenerateConfig translation and cost policy; original historical cells combined variable attempt counts across runs.
- Effect on scores: Routing, generation settings and attempt counts (single vs repeated epochs) can affect any-positive cheating rates.
