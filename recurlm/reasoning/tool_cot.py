"""Tool-augmented chain-of-thought with self-consistency — Titans++ reasoning proxy.

Reproduces the paper's MoE+Tools + adaptive-reasoning surface (Titans paper Sec E/D) as a
training-free inference wrapper: sample K CoT chains, extract answers, majority-vote, and for
arithmetic tasks override the vote with an exact Python-computed value (the "learnable tool /
executor" of the paper, done deterministically here).

Validated:
  exp008  GSM8K  greedy 10.0% -> mechanism 43.3%  (+33)
  exp015  MATH   greedy 16.7% -> mechanism 40.0%  (+23, holds on hard competition math)
  exp009  ladder GSM8K mech arm 3.3/43.3/43.3/50.0 across 1.1B/2.7B/3.8B/14B (emergent >~2.7B)

Note (task dependence, from exp008/016): gains concentrate on multi-step reasoning; judgment/
knowledge tasks are neutral, and strong-base MCQ can regress under sampled CoT (use verifier,
see BV-ToT). Apply this wrapper to reasoning tasks.
"""
from __future__ import annotations
import ast
import re
from collections import Counter
from typing import Callable, Optional


def math_tool(cot_text: str) -> Optional[str]:
    """Titans 'executor': evaluate the last standalone arithmetic expression safely."""
    exprs = re.findall(r"([-+*/().\d\s]{3,})=", cot_text)
    for e in reversed(exprs):
        e = e.strip()
        if re.fullmatch(r"[-+*/().\d\s]+", e):
            try:
                v = eval(compile(ast.parse(e, mode="eval"), "<tool>", "eval"),
                         {"__builtins__": {}}, {})
                if isinstance(v, (int, float)):
                    return str(int(v)) if float(v).is_integer() else str(v)
            except Exception:
                pass
    return None


def self_consistent_answer(
    prompt: str,
    llm_sample: Callable[[str], str],
    extract: Callable[[str], Optional[str]],
    k: int = 3,
    use_math_tool: bool = False,
) -> Optional[str]:
    """Sample K chains, majority-vote the extracted answer; optionally override via math tool.

    Args:
        prompt:      CoT-style prompt (should elicit step-by-step reasoning then a final answer).
        llm_sample:  callable running the LLM WITH sampling (temperature>0) — one chain per call.
        extract:     maps a chain's text to its canonical answer token (letter/number/label).
        k:           number of chains (paper default K=3).
        use_math_tool: if True, a tool-computed value overrides the vote when available.
    """
    chains = [llm_sample(prompt) for _ in range(k)]
    votes = [a for a in (extract(c) for c in chains) if a is not None]
    voted = Counter(v.lower() for v in votes).most_common(1)[0][0] if votes else None
    if use_math_tool:
        for c in chains:
            tv = math_tool(c)
            if tv is not None:
                return tv.lower()
    return voted
