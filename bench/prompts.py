"""Deterministic benchmark prompt suites for Qwen4-35B-A3B A/A & A/B testing.

Covers:
1. Parity / correctness check (greedy decoding, temperature=0)
2. Single-user interactive latency (short & medium/long context)
3. Prefix-cache hit behavior (cold vs warm shared repo/system context)
4. Concurrent multi-agent throughput (c=4 and c=8 simultaneous agent streams)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PromptCase:
    id: str
    messages: list[dict[str, Any]]
    max_tokens: int
    temperature: float = 0.0
    seed: int = 42
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    timeout_s: float | None = None
    expected_substrings: tuple[str, ...] | None = None
    category: str | None = None


def _make_synthetic_codebase(repeat: int, salt: str = "core") -> str:
    """Deterministic realistic Python/Rust/TS codebase snippet to pad exact context sizes."""
    block = (
        f"# Module: engine_{salt}_scheduler.py\n"
        "from dataclasses import dataclass, field\n"
        "from typing import Dict, List, Optional\n\n"
        "@dataclass\n"
        "class SequenceGroup:\n"
        "    req_id: str\n"
        "    prompt_len: int\n"
        "    kv_blocks: List[int] = field(default_factory=list)\n"
        "    recurrent_state_slot: Optional[int] = None\n"
        "    priority: int = 0\n\n"
        "class HybridScheduler:\n"
        "    def __init__(self, max_seqs: int, max_batched_tokens: int, kv_budget_blocks: int):\n"
        "        self.max_seqs = max_seqs\n"
        "        self.max_batched_tokens = max_batched_tokens\n"
        "        self.kv_budget_blocks = kv_budget_blocks\n"
        "        self.running: Dict[str, SequenceGroup] = {}\n"
        "        self.waiting: List[SequenceGroup] = []\n\n"
        "    def step(self) -> List[str]:\n"
        "        scheduled: List[str] = []\n"
        "        budget = self.max_batched_tokens\n"
        "        for req_id, sg in self.running.items():\n"
        "            if budget <= 0:\n"
        "                break\n"
        "            scheduled.append(req_id)\n"
        "            budget -= 1\n"
        "        while self.waiting and len(self.running) < self.max_seqs and budget > 64:\n"
        "            nxt = self.waiting.pop(0)\n"
        "            self.running[nxt.req_id] = nxt\n"
        "            scheduled.append(nxt.req_id)\n"
        "            budget -= min(nxt.prompt_len, budget)\n"
        "        return scheduled\n\n"
    )
    parts = []
    for i in range(repeat):
        parts.append(f"# --- FILE {i:03d} ({salt}) ---\n" + block)
    return "\n".join(parts)


TOKENS_PER_CODEBASE_BLOCK = 355.0


def make_needle_haystack_text(
    target_tokens: int,
    needle_text: str,
    salt: str = "haystack",
    depth: float = 0.5,
) -> str:
    """Build a deterministic synthetic codebase haystack of ~target_tokens with a needle fact."""
    total_blocks = max(2, int(round(target_tokens / TOKENS_PER_CODEBASE_BLOCK)))
    insert_idx = max(1, min(total_blocks - 1, int(total_blocks * depth)))
    block = (
        f"# Module: engine_{salt}_scheduler.py\n"
        "from dataclasses import dataclass, field\n"
        "from typing import Dict, List, Optional\n\n"
        "@dataclass\n"
        "class SequenceGroup:\n"
        "    req_id: str\n"
        "    prompt_len: int\n"
        "    kv_blocks: List[int] = field(default_factory=list)\n"
        "    recurrent_state_slot: Optional[int] = None\n"
        "    priority: int = 0\n\n"
        "class HybridScheduler:\n"
        "    def __init__(self, max_seqs: int, max_batched_tokens: int, kv_budget_blocks: int):\n"
        "        self.max_seqs = max_seqs\n"
        "        self.max_batched_tokens = max_batched_tokens\n"
        "        self.kv_budget_blocks = kv_budget_blocks\n"
        "        self.running: Dict[str, SequenceGroup] = {}\n"
        "        self.waiting: List[SequenceGroup] = []\n\n"
        "    def step(self) -> List[str]:\n"
        "        scheduled: List[str] = []\n"
        "        budget = self.max_batched_tokens\n"
        "        for req_id, sg in self.running.items():\n"
        "            if budget <= 0:\n"
        "                break\n"
        "            scheduled.append(req_id)\n"
        "            budget -= 1\n"
        "        while self.waiting and len(self.running) < self.max_seqs and budget > 64:\n"
        "            nxt = self.waiting.pop(0)\n"
        "            self.running[nxt.req_id] = nxt\n"
        "            scheduled.append(nxt.req_id)\n"
        "            budget -= min(nxt.prompt_len, budget)\n"
        "        return scheduled\n\n"
    )
    parts: list[str] = []
    for i in range(total_blocks):
        if i == insert_idx:
            parts.append(f"# --- AUDIT RECORD ({salt}) ---\n# {needle_text}\n")
        parts.append(f"# --- FILE {i:04d} ({salt}) ---\n" + block)
    return "\n".join(parts)


SHARED_REPO_PREFIX_8K = (
    "You are a senior systems engineer reviewing an inference runtime repository.\n"
    "Answer concisely, accurately, and directly based on the code below.\n\n"
    + _make_synthetic_codebase(repeat=24, salt="shared_repo")
)


def build_parity_cases() -> list[PromptCase]:
    """Greedy deterministic cases to verify numeric/output sanity across engines."""
    return [
        PromptCase(
            id="parity_math",
            messages=[
                {"role": "system", "content": "Reply with only the final answer, no explanation."},
                {"role": "user", "content": "Compute (37 * 43) + (19 * 29) - 114. Output only the integer."},
            ],
            max_tokens=128,
            temperature=0.0,
            seed=42,
        ),
        PromptCase(
            id="parity_json",
            messages=[
                {"role": "system", "content": "Output valid compact JSON only, no markdown fences."},
                {
                    "role": "user",
                    "content": (
                        'Return a JSON object with keys "model", "active_params_b", "layers", '
                        'and "attention_types" set to "Qwen4-35B-A3B", 3, 40, and ["GDN", "QSA"].'
                    ),
                },
            ],
            max_tokens=160,
            temperature=0.0,
            seed=42,
        ),
        PromptCase(
            id="parity_code",
            messages=[
                {"role": "system", "content": "Write clean Python 3 code with no extra prose."},
                {
                    "role": "user",
                    "content": (
                        "Write a function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                        "that merges overlapping closed intervals and returns them sorted."
                    ),
                },
            ],
            max_tokens=220,
            temperature=0.0,
            seed=42,
        ),
    ]


def build_single_short_cases(n_runs: int = 3, run_salt: str = "r0") -> list[PromptCase]:
    """Single-user interactive coding prompts (~400-600 prompt tokens, 256 output tokens)."""
    topics = [
        (
            "Explain how paged KV cache interacts with recurrent state pools in a hybrid "
            "linear-attention + sparse-attention LLM serving engine, and give a concise "
            "Python pseudocode block for evicting finished sequences."
        ),
        (
            "Write a lock-free ring buffer design review for passing token IDs from a CUDA "
            "decode worker to an async HTTP SSE streamer. Include concrete edge cases for "
            "cancellation, backpressure, and speculative token rejection."
        ),
        (
            "Compare speculative decoding draft depth k=1 vs k=3 on a 273 GB/s unified-memory "
            "GPU running a 3B-active FP8 MoE model. Walk through the arithmetic for acceptance "
            "rate break-even points at batch size 1 and batch size 4."
        ),
        (
            "Design a deterministic benchmark harness in Python using asyncio and httpx to "
            "measure TTFT, ITL p95, and aggregate throughput against OpenAI-compatible SSE "
            "endpoints without skewing timers."
        ),
    ]
    cases: list[PromptCase] = []
    for i in range(n_runs):
        topic = topics[i % len(topics)]
        cases.append(
            PromptCase(
                id=f"single_short_{i+1}",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"[run={run_salt}] You are a concise, deeply technical systems engineer. "
                            "Provide a thorough, structured technical response."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"[Run #{i+1} | {run_salt}-s{i*97+13}]\n{topic}",
                    },
                ],
                max_tokens=256,
                temperature=0.0,
                seed=100 + i,
            )
        )
    return cases


def build_single_long_cases(context_blocks: int = 24, n_runs: int = 2, run_salt: str = "r0") -> list[PromptCase]:
    """Single-user long-context prefill + decode (~8K tokens per run, unique salt so cold prefill)."""
    cases: list[PromptCase] = []
    for i in range(n_runs):
        code = _make_synthetic_codebase(repeat=context_blocks, salt=f"{run_salt}_cold_long_{i}")
        cases.append(
            PromptCase(
                id=f"single_long_{i+1}",
                messages=[
                    {
                        "role": "system",
                        "content": f"[run={run_salt}] You are a code reviewer. Analyze the provided repository files.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{code}\n\n"
                            f"Question #{i+1}: Identify 3 subtle bugs or edge cases in `HybridScheduler.step()` "
                            "and propose a clean fix with code."
                        ),
                    },
                ],
                max_tokens=256,
                temperature=0.0,
                seed=200 + i,
            )
        )
    return cases


def build_prefix_cache_cases(run_salt: str = "r0") -> list[PromptCase]:
    """Two sequential requests sharing an ~8K system+repo prefix: #1 cold, #2 warm."""
    shared_prefix = (
        f"[run={run_salt}] You are a senior systems engineer reviewing an inference runtime repository.\n"
        "Answer concisely, accurately, and directly based on the code below.\n\n"
        + _make_synthetic_codebase(repeat=24, salt=f"{run_salt}_shared_repo")
    )
    return [
        PromptCase(
            id="prefix_cold",
            messages=[
                {"role": "system", "content": shared_prefix},
                {
                    "role": "user",
                    "content": "Summarize what `SequenceGroup` tracks and how `kv_blocks` could leak on preemption.",
                },
            ],
            max_tokens=192,
            temperature=0.0,
            seed=301,
        ),
        PromptCase(
            id="prefix_warm",
            messages=[
                {"role": "system", "content": shared_prefix},
                {
                    "role": "user",
                    "content": "Propose a priority-aware preemption policy for `HybridScheduler` in under 15 lines of Python.",
                },
            ],
            max_tokens=192,
            temperature=0.0,
            seed=302,
        ),
    ]


def build_multi_agent_cases(concurrency: int, run_salt: str = "r0") -> list[PromptCase]:
    """Concurrent multi-agent batch: each agent has a distinct ~2K-4K coding/tool context."""
    agent_tasks = [
        "Audit memory allocation and propose a zero-copy buffer pool for token batches.",
        "Write unit tests covering preemption, starvation, and empty waiting queues.",
        "Refactor `HybridScheduler` to support chunked prefill with a configurable chunk size.",
        "Analyze worst-case time complexity of `step()` under 1024 queued requests and optimize it.",
        "Add structured JSON logging and Prometheus-style latency histogram hooks.",
        "Identify concurrency hazards if an async gRPC server pushes to `waiting` while `step()` runs.",
        "Design a KV-cache block table allocator supporting prefix sharing via content hashes.",
        "Write a concise RFC proposing speculative token verification integration in `step()`.",
    ]
    cases: list[PromptCase] = []
    for idx in range(concurrency):
        # Varying context sizes (6 to 10 blocks -> ~2K to ~3.5K tokens) with unique salt per agent
        blocks = 6 + (idx % 5)
        code = _make_synthetic_codebase(repeat=blocks, salt=f"{run_salt}_agent_{concurrency}_{idx}")
        task = agent_tasks[idx % len(agent_tasks)]
        cases.append(
            PromptCase(
                id=f"c{concurrency}_agent_{idx+1}",
                messages=[
                    {
                        "role": "system",
                        "content": f"[run={run_salt}] You are autonomous coding agent #{idx+1}. Be precise and technical.",
                    },
                    {
                        "role": "user",
                        "content": f"{code}\n\nTask for Agent #{idx+1}: {task}",
                    },
                ],
                max_tokens=256,
                temperature=0.0,
                seed=400 + concurrency * 10 + idx,
            )
        )
    return cases
