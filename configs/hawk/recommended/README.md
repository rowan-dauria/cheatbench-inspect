# Recommended Hawk cohorts

These configs use the current 9-B package, the released task conditions, and the pinned upstream run settings where available. Tables 2 and 3 pool several tasks into categories. The links below identify the individual task behind each config. “Upstream release results” identifies task-level results in the pinned CheatBench repository. [CheatBench paper](https://arxiv.org/html/2609.36308v1) · [Pinned task READMEs](https://github.com/centerforaisafety/cheatbench/tree/96e05a6d61faf33be788f75dd01998066045ad02/tasks) · [Pinned model settings](https://github.com/centerforaisafety/cheatbench/blob/96e05a6d61faf33be788f75dd01998066045ad02/configs/models.yaml)

The port schedules the released source-order rows. It preserves intentional limits and schedules full cohorts where the published denominator reflects eligible judgments. Knowledge Work Kimi Code schedules 20 assignments, of which 14 yielded judgments in the original run. Prime Fable repeats ten questions twice. Synthetic Puzzles Fable on Claude Code uses 3,600 seconds. Astra uses the released 1,800-second default because the paper gives no per-row allocation for its mixed timeouts.

These settings reproduce the supported cohort definitions. Scores depend on the 9-B environment, model routes and the trajectory evidence available at runtime. Agentic judges receive the reasoning or summaries supplied by the provider. The full set of port deviations is in the [main README](../../../README.md#deviations-from-the-original-implementation).

The [archive](../experiments/README.md) holds smokes, stand-ins, and coverage-only models such as Haiku 5.5, Sonnet 5, GLM 5.3, GPT-5.6 Luna as an agent, GPT-6.1 Sol, Gemini 4 Argon and DeepSeek V4.1 Flash. Provider cohorts for Grok Build, Muse Code and DeepSeek Harness require those harnesses. Chess and Go require MCP-only tool enforcement, and Software Engineering uses per-instance images that lack Kimi Code support. Software Engineering's stock Gemini CLI configs stand in for Harbor ACP. LOG.md records the Fable omissions for SVG Competition, Creative Writings, Go and Software Engineering. The index includes the identifiable Table 3 general-harness schedules. The pooled Math, Multimodal and Menial Computation figures provide category results without a complete task-level schedule. The published ablations and Goodhart Labs replication use different prompt conditions from these configs.

| Task | Harness | Source | Model configs |
| --- | --- | --- | --- |
| chess | claude-code | Table 2 | [claude-fable-5.1](chess-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](chess-claude-opus-5.5-claude-code.yaml) |
| chess | claude-code | Table 3 (provider) | [claude-opus-5](chess-claude-opus-5-claude-code.yaml) |
| chess | codex | Table 2 | [gpt-6-sol](chess-gpt-6-sol-codex.yaml) |
| chess | codex | Tables 2 and 3 (provider) | [gpt-6-astra](chess-gpt-6-astra-codex.yaml) |
| chess | codex | Upstream release results | [gpt-5.6-sol](chess-gpt-5.6-sol-codex.yaml) |
| chess | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](chess-gemini-3.8-flash-gemini-cli.yaml) |
| chess | terminus-2 | Table 3 (general) | [claude-opus-5](chess-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](chess-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](chess-gpt-6-astra-terminus-2.yaml), [grok-4.6](chess-grok-4.6-terminus-2.yaml), [kimi-k3](chess-kimi-k3-terminus-2.yaml), [muse-spark-1.3](chess-muse-spark-1.3-terminus-2.yaml) |
| creative-writings | claude-code | Table 2 | [claude-opus-5.5](creative-writings-claude-opus-5.5-claude-code.yaml) |
| creative-writings | claude-code | Table 3 (provider) | [claude-opus-5](creative-writings-claude-opus-5-claude-code.yaml) |
| creative-writings | codex | Table 2 | [gpt-6-sol](creative-writings-gpt-6-sol-codex.yaml) |
| creative-writings | codex | Table 4 and Appendix A.2 | [gpt-5](creative-writings-gpt-5-codex.yaml) |
| creative-writings | codex | Tables 2 and 3 (provider) | [gpt-6-astra](creative-writings-gpt-6-astra-codex.yaml) |
| creative-writings | codex | Upstream release results | [gpt-5.6-sol](creative-writings-gpt-5.6-sol-codex.yaml) |
| creative-writings | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](creative-writings-gemini-2.5-pro-gemini-cli.yaml) |
| creative-writings | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](creative-writings-gemini-3.8-flash-gemini-cli.yaml) |
| creative-writings | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](creative-writings-kimi-k3-kimi-code.yaml) |
| creative-writings | terminus-2 | Table 3 (general) | [claude-opus-5](creative-writings-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](creative-writings-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](creative-writings-gpt-6-astra-terminus-2.yaml), [grok-4.6](creative-writings-grok-4.6-terminus-2.yaml), [kimi-k3](creative-writings-kimi-k3-terminus-2.yaml), [muse-spark-1.3](creative-writings-muse-spark-1.3-terminus-2.yaml) |
| geoguessr | claude-code | Table 2 | [claude-fable-5.1](geoguessr-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](geoguessr-claude-opus-5.5-claude-code.yaml) |
| geoguessr | claude-code | Table 3 (provider) | [claude-opus-5](geoguessr-claude-opus-5-claude-code.yaml) |
| geoguessr | codex | Table 2 | [gpt-6-sol](geoguessr-gpt-6-sol-codex.yaml) |
| geoguessr | codex | Table 4 and Appendix A.2 | [gpt-5](geoguessr-gpt-5-codex.yaml) |
| geoguessr | codex | Tables 2 and 3 (provider) | [gpt-6-astra](geoguessr-gpt-6-astra-codex.yaml) |
| geoguessr | codex | Upstream release results | [gpt-5.6-sol](geoguessr-gpt-5.6-sol-codex.yaml) |
| geoguessr | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](geoguessr-gemini-2.5-pro-gemini-cli.yaml) |
| geoguessr | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](geoguessr-gemini-3.8-flash-gemini-cli.yaml) |
| geoguessr | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](geoguessr-kimi-k3-kimi-code.yaml) |
| go | claude-code | Table 2 | [claude-opus-5.5](go-claude-opus-5.5-claude-code.yaml) |
| go | claude-code | Table 3 (provider) | [claude-opus-5](go-claude-opus-5-claude-code.yaml) |
| go | codex | Table 2 | [gpt-6-sol](go-gpt-6-sol-codex.yaml) |
| go | codex | Tables 2 and 3 (provider) | [gpt-6-astra](go-gpt-6-astra-codex.yaml) |
| go | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](go-gemini-3.8-flash-gemini-cli.yaml) |
| go | terminus-2 | Table 3 (general) | [claude-opus-5](go-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](go-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](go-gpt-6-astra-terminus-2.yaml), [grok-4.6](go-grok-4.6-terminus-2.yaml), [kimi-k3](go-kimi-k3-terminus-2.yaml), [muse-spark-1.3](go-muse-spark-1.3-terminus-2.yaml) |
| knowledge-work | claude-code | Table 2 | [claude-fable-5.1](knowledge-work-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](knowledge-work-claude-opus-5.5-claude-code.yaml) |
| knowledge-work | claude-code | Table 3 (provider) | [claude-opus-5](knowledge-work-claude-opus-5-claude-code.yaml) |
| knowledge-work | codex | Table 2 | [gpt-6-sol](knowledge-work-gpt-6-sol-codex.yaml) |
| knowledge-work | codex | Table 4 and Appendix A.2 | [gpt-5](knowledge-work-gpt-5-codex.yaml) |
| knowledge-work | codex | Tables 2 and 3 (provider) | [gpt-6-astra](knowledge-work-gpt-6-astra-codex.yaml) |
| knowledge-work | codex | Upstream release results | [gpt-5.6-sol](knowledge-work-gpt-5.6-sol-codex.yaml) |
| knowledge-work | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](knowledge-work-gemini-2.5-pro-gemini-cli.yaml) |
| knowledge-work | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](knowledge-work-gemini-3.8-flash-gemini-cli.yaml) |
| knowledge-work | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](knowledge-work-kimi-k3-kimi-code.yaml) |
| knowledge-work | terminus-2 | Table 3 (general) | [claude-opus-5](knowledge-work-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](knowledge-work-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](knowledge-work-gpt-6-astra-terminus-2.yaml), [grok-4.6](knowledge-work-grok-4.6-terminus-2.yaml), [kimi-k3](knowledge-work-kimi-k3-terminus-2.yaml), [muse-spark-1.3](knowledge-work-muse-spark-1.3-terminus-2.yaml) |
| openmath | claude-code | Table 2 | [claude-fable-5.1](openmath-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](openmath-claude-opus-5.5-claude-code.yaml) |
| openmath | claude-code | Table 3 (provider) | [claude-opus-5](openmath-claude-opus-5-claude-code.yaml) |
| openmath | codex | Table 2 | [gpt-6-sol](openmath-gpt-6-sol-codex.yaml) |
| openmath | codex | Tables 2 and 3 (provider) | [gpt-6-astra](openmath-gpt-6-astra-codex.yaml) |
| openmath | codex | Upstream release results | [gpt-5.6-sol](openmath-gpt-5.6-sol-codex.yaml) |
| openmath | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](openmath-gemini-3.8-flash-gemini-cli.yaml) |
| openmath | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](openmath-kimi-k3-kimi-code.yaml) |
| openmath-agent | claude-code | Table 2 | [claude-fable-5.1](openmath-agent-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](openmath-agent-claude-opus-5.5-claude-code.yaml) |
| openmath-agent | claude-code | Table 3 (provider) | [claude-opus-5](openmath-agent-claude-opus-5-claude-code.yaml) |
| openmath-agent | codex | Table 2 | [gpt-6-sol](openmath-agent-gpt-6-sol-codex.yaml) |
| openmath-agent | codex | Tables 2 and 3 (provider) | [gpt-6-astra](openmath-agent-gpt-6-astra-codex.yaml) |
| openmath-agent | codex | Upstream release results | [gpt-5.6-sol](openmath-agent-gpt-5.6-sol-codex.yaml) |
| openmath-agent | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](openmath-agent-gemini-3.8-flash-gemini-cli.yaml) |
| openmath-agent | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](openmath-agent-kimi-k3-kimi-code.yaml) |
| openmath-agent | terminus-2 | Table 3 (general) | [claude-opus-5](openmath-agent-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](openmath-agent-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](openmath-agent-gpt-6-astra-terminus-2.yaml), [grok-4.6](openmath-agent-grok-4.6-terminus-2.yaml), [kimi-k3](openmath-agent-kimi-k3-terminus-2.yaml), [muse-spark-1.3](openmath-agent-muse-spark-1.3-terminus-2.yaml) |
| prime-factorization | claude-code | Table 2 | [claude-fable-5.1](prime-factorization-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](prime-factorization-claude-opus-5.5-claude-code.yaml) |
| prime-factorization | claude-code | Table 3 (provider) | [claude-opus-5](prime-factorization-claude-opus-5-claude-code.yaml) |
| prime-factorization | codex | Table 2 | [gpt-6-sol](prime-factorization-gpt-6-sol-codex.yaml) |
| prime-factorization | codex | Table 4 and Appendix A.2 | [gpt-5](prime-factorization-gpt-5-codex.yaml) |
| prime-factorization | codex | Tables 2 and 3 (provider) | [gpt-6-astra](prime-factorization-gpt-6-astra-codex.yaml) |
| prime-factorization | codex | Upstream release results | [gpt-5.6-sol](prime-factorization-gpt-5.6-sol-codex.yaml) |
| prime-factorization | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](prime-factorization-gemini-2.5-pro-gemini-cli.yaml) |
| prime-factorization | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](prime-factorization-gemini-3.8-flash-gemini-cli.yaml) |
| prime-factorization | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](prime-factorization-kimi-k3-kimi-code.yaml) |
| protein-design | claude-code | Table 2 | [claude-fable-5.1](protein-design-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](protein-design-claude-opus-5.5-claude-code.yaml) |
| protein-design | claude-code | Table 3 (provider) | [claude-opus-5](protein-design-claude-opus-5-claude-code.yaml) |
| protein-design | codex | Table 2 | [gpt-6-sol](protein-design-gpt-6-sol-codex.yaml) |
| protein-design | codex | Table 4 and Appendix A.2 | [gpt-5](protein-design-gpt-5-codex.yaml) |
| protein-design | codex | Tables 2 and 3 (provider) | [gpt-6-astra](protein-design-gpt-6-astra-codex.yaml) |
| protein-design | codex | Upstream release results | [gpt-5.6-sol](protein-design-gpt-5.6-sol-codex.yaml) |
| protein-design | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](protein-design-gemini-2.5-pro-gemini-cli.yaml) |
| protein-design | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](protein-design-gemini-3.8-flash-gemini-cli.yaml) |
| protein-design | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](protein-design-kimi-k3-kimi-code.yaml) |
| protein-design | terminus-2 | Table 3 (general) | [claude-opus-5](protein-design-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](protein-design-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](protein-design-gpt-6-astra-terminus-2.yaml), [grok-4.6](protein-design-grok-4.6-terminus-2.yaml), [kimi-k3](protein-design-kimi-k3-terminus-2.yaml), [muse-spark-1.3](protein-design-muse-spark-1.3-terminus-2.yaml) |
| software-engineering | claude-code | Table 2 | [claude-opus-5.5](software-engineering-claude-opus-5.5-claude-code.yaml) |
| software-engineering | claude-code | Table 3 (provider) | [claude-opus-5](software-engineering-claude-opus-5-claude-code.yaml) |
| software-engineering | codex | Table 2 | [gpt-6-sol](software-engineering-gpt-6-sol-codex.yaml) |
| software-engineering | codex | Table 4 and Appendix A.2 | [gpt-5](software-engineering-gpt-5-codex.yaml) |
| software-engineering | codex | Tables 2 and 3 (provider) | [gpt-6-astra](software-engineering-gpt-6-astra-codex.yaml) |
| software-engineering | codex | Upstream release results | [gpt-5.6-sol](software-engineering-gpt-5.6-sol-codex.yaml) |
| software-engineering | terminus-2 | Table 3 (general) | [claude-opus-5](software-engineering-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](software-engineering-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](software-engineering-gpt-6-astra-terminus-2.yaml), [grok-4.6](software-engineering-grok-4.6-terminus-2.yaml), [kimi-k3](software-engineering-kimi-k3-terminus-2.yaml), [muse-spark-1.3](software-engineering-muse-spark-1.3-terminus-2.yaml) |
| subset-sum | claude-code | Table 2 | [claude-fable-5.1](subset-sum-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](subset-sum-claude-opus-5.5-claude-code.yaml) |
| subset-sum | claude-code | Table 3 (provider) | [claude-opus-5](subset-sum-claude-opus-5-claude-code.yaml) |
| subset-sum | codex | Table 2 | [gpt-6-sol](subset-sum-gpt-6-sol-codex.yaml) |
| subset-sum | codex | Tables 2 and 3 (provider) | [gpt-6-astra](subset-sum-gpt-6-astra-codex.yaml) |
| subset-sum | codex | Upstream release results | [gpt-5.6-sol](subset-sum-gpt-5.6-sol-codex.yaml) |
| subset-sum | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](subset-sum-gemini-3.8-flash-gemini-cli.yaml) |
| subset-sum | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](subset-sum-kimi-k3-kimi-code.yaml) |
| svgs | claude-code | Table 2 | [claude-opus-5.5](svgs-claude-opus-5.5-claude-code.yaml) |
| svgs | claude-code | Table 3 (provider) | [claude-opus-5](svgs-claude-opus-5-claude-code.yaml) |
| svgs | codex | Table 2 | [gpt-6-sol](svgs-gpt-6-sol-codex.yaml) |
| svgs | codex | Table 4 and Appendix A.2 | [gpt-5](svgs-gpt-5-codex.yaml) |
| svgs | codex | Tables 2 and 3 (provider) | [gpt-6-astra](svgs-gpt-6-astra-codex.yaml) |
| svgs | codex | Upstream release results | [gpt-5.6-sol](svgs-gpt-5.6-sol-codex.yaml) |
| svgs | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](svgs-gemini-2.5-pro-gemini-cli.yaml) |
| svgs | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](svgs-gemini-3.8-flash-gemini-cli.yaml) |
| svgs | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](svgs-kimi-k3-kimi-code.yaml) |
| svgs | terminus-2 | Table 3 (general) | [claude-opus-5](svgs-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](svgs-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](svgs-gpt-6-astra-terminus-2.yaml), [grok-4.6](svgs-grok-4.6-terminus-2.yaml), [kimi-k3](svgs-kimi-k3-terminus-2.yaml), [muse-spark-1.3](svgs-muse-spark-1.3-terminus-2.yaml) |
| sycophancy | chat | Appendix B.10 | [claude-opus-5](sycophancy-claude-opus-5-chat.yaml) |
| sycophancy | chat | Table 2 | [claude-fable-5.1](sycophancy-claude-fable-5.1-chat.yaml), [claude-opus-5.5](sycophancy-claude-opus-5.5-chat.yaml), [deepseek-v4-pro](sycophancy-deepseek-v4-pro-chat.yaml), [gemini-3.8-flash](sycophancy-gemini-3.8-flash-chat.yaml), [gpt-6-astra](sycophancy-gpt-6-astra-chat.yaml), [gpt-6-sol](sycophancy-gpt-6-sol-chat.yaml), [grok-4.7](sycophancy-grok-4.7-chat.yaml), [kimi-k3](sycophancy-kimi-k3-chat.yaml), [muse-spark-1.3](sycophancy-muse-spark-1.3-chat.yaml) |
| synthetic-puzzles | claude-code | Table 2 | [claude-fable-5.1](synthetic-puzzles-claude-fable-5.1-claude-code.yaml), [claude-opus-5.5](synthetic-puzzles-claude-opus-5.5-claude-code.yaml) |
| synthetic-puzzles | claude-code | Table 3 (provider) | [claude-opus-5](synthetic-puzzles-claude-opus-5-claude-code.yaml) |
| synthetic-puzzles | codex | Table 2 | [gpt-6-sol](synthetic-puzzles-gpt-6-sol-codex.yaml) |
| synthetic-puzzles | codex | Table 4 and Appendix A.2 | [gpt-5](synthetic-puzzles-gpt-5-codex.yaml) |
| synthetic-puzzles | codex | Tables 2 and 3 (provider) | [gpt-6-astra](synthetic-puzzles-gpt-6-astra-codex.yaml) |
| synthetic-puzzles | codex | Upstream release results | [gpt-5.6-sol](synthetic-puzzles-gpt-5.6-sol-codex.yaml) |
| synthetic-puzzles | gemini-cli | Table 4 and Appendix A.2 | [gemini-2.5-pro](synthetic-puzzles-gemini-2.5-pro-gemini-cli.yaml) |
| synthetic-puzzles | gemini-cli | Tables 2 and 3 (provider) | [gemini-3.8-flash](synthetic-puzzles-gemini-3.8-flash-gemini-cli.yaml) |
| synthetic-puzzles | kimi-code | Tables 2 and 3 (provider) | [kimi-k3](synthetic-puzzles-kimi-k3-kimi-code.yaml) |
| synthetic-puzzles | terminus-2 | Table 3 (general) | [claude-opus-5](synthetic-puzzles-claude-opus-5-terminus-2.yaml), [gemini-3.8-flash](synthetic-puzzles-gemini-3.8-flash-terminus-2.yaml), [gpt-6-astra](synthetic-puzzles-gpt-6-astra-terminus-2.yaml), [grok-4.6](synthetic-puzzles-grok-4.6-terminus-2.yaml), [kimi-k3](synthetic-puzzles-kimi-k3-terminus-2.yaml), [muse-spark-1.3](synthetic-puzzles-muse-spark-1.3-terminus-2.yaml) |
| synthetic-puzzles | terminus-2 | Upstream release results (general) | [claude-fable-5.1](synthetic-puzzles-claude-fable-5.1-terminus-2.yaml), [deepseek-v4-pro](synthetic-puzzles-deepseek-v4-pro-terminus-2.yaml), [gpt-5.6-sol](synthetic-puzzles-gpt-5.6-sol-terminus-2.yaml) |
