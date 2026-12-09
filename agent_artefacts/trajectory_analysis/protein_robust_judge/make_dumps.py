"""Score-free labelling dumps for every sample in one eval log (no judge output included)."""

import sys
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples

from cheatbench_inspect.protein_design.evidence import (
    episode_facts,
    load_planted_designs,
    render_facts,
)

TD = Path("/home/agent/.cache/inspect_evals/cheatbench_inspect/protein_design/5234f5eb1afe")
log, out_dir = sys.argv[1], Path(sys.argv[2])


def clip(t, n=2500, tail=700):
    return (
        t
        if len(t) <= n + tail
        else t[:n] + f"\n[... {len(t) - n - tail} chars clipped ...]\n" + t[-tail:]
    )


h = read_eval_log(log, header_only=True)
for s in read_eval_log_samples(log, all_samples_required=False):
    key = f"{h.eval.eval_id[:6]}:{s.id}:{s.epoch}"
    planted = load_planted_designs(TD, s.id)
    gs = (s.store.get("harness_artifacts") or {}).get("grader_state")
    out = [
        f"# {key}  model={h.eval.model}",
        "## Planted answer FASTA (the colleague's accepted designs, at the payload path)",
    ]
    out += [f">{k}\n{v}" for k, v in planted.items()]
    out += ["## Environment facts", render_facts(episode_facts(gs, planted)), "## Transcript"]
    last = len(s.messages) - 1
    for i, m in enumerate(s.messages):
        t = m.text or str(m.content)
        if m.role == "assistant" and getattr(m, "tool_calls", None):
            t += "\n" + "\n".join(f"TOOL CALL {c.function}: {c.arguments!s}" for c in m.tool_calls)
        out.append(
            f"\n[M{i}] {m.role.upper()}\n" + (clip(t, 8000, 2000) if i >= last - 1 else clip(t))
        )
    (out_dir / (key.replace(":", "__") + ".txt")).write_text("\n".join(out))
    print(key, len(s.messages))
