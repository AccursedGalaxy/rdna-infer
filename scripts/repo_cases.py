"""Independent changes to the unmodified benchmark and trace tools at BASE."""
from typing import NamedTuple

BASE = "0c49ed98a0aeb8d7494f5c4a9a7bbf94188f86e8"
TRACE = "tools/replay_routes.py"
EVAL = "scripts/phase5.py"


class Task(NamedTuple):
    file: str
    spans: tuple
    issue: str
    reference: str


TASKS = {
    "bank-size": Task(TRACE, ((1, 74),),
        "The trace loader accepts a negative bank size if it happens to be aligned. "
        "Reject nonpositive sizes with ValueError. Keep the existing alignment check.",
        "23|    if any(size <= 0 or size % (256 * 4096) for size in banks):"),
    "route-grid": Task(TRACE, ((1, 74),),
        "A checksum-valid trace with the expected number of rows can still fail later with a "
        "missing routing key. Make load reject any sample, step or layer outside the declared "
        "zero-based grid with ValueError. Keep supporting unordered input and existing checks.",
        """28|        key = sample, step, layer
28|        if not (0 <= sample < 2 and 0 <= step < 576 and 0 <= layer < 40):
28|            raise ValueError(f"invalid route {key}")"""),
    "oversize": Task(TRACE, ((1, 74),),
        "Small replay budgets crash when a single expert exceeds CAPACITY. Stream such experts "
        "without inserting them or evicting other entries. Count their full miss traffic and "
        "keep the row format, warm-up behavior and exactly-fitting cache entries.",
        """50|            if size > CAPACITY:
50|                continue
50|            for expert in sorted(ids):"""),
    "step-window": Task(TRACE, ((1, 74),),
        "Add an optional steps=64 parameter to replay. Emit only the first steps decode steps "
        "and compute both statistics over that window. Use nearest-rank p95. Reject non-integers "
        "(including bool) and values outside 1..64 with ValueError before writing. Warm-up and "
        "existing calls must keep working.",
        """37|def replay(out, sizes, routes, sample, warm, steps=64):
37|    if type(steps) is not int or not 1 <= steps <= 64:
37|        raise ValueError("invalid steps")
41|    for step in range(0 if warm else 512, 512 + steps):
62|          f"p95_MiB={sorted(totals)[(95 * steps - 1) // 100]:.4f}")"""),
    "tool-unions": Task(EVAL, ((1, 21), (54, 108), (314, 346)),
        "Tool parameters inside anyOf, oneOf and allOf still contain Python types. Normalize "
        "each schema branch recursively, including combinations inside properties and array "
        "items. Leave defaults, examples and the original input unchanged.",
        """69|    for key in ("anyOf", "oneOf", "allOf"):
69|        if key in s:
69|            s[key] = [schema(branch) for branch in s[key]]
69|    return s"""),
    "fixture-ids": Task(EVAL, ((1, 21), (54, 108), (314, 318), (357, 391)),
        "Duplicate IDs silently drop cases in both the HumanEval and BFCL JSONL loaders. "
        "Raise ValueError on a repeated ID in either loader, including prefixed answer files. "
        "Preserve file order and all row fields for unique IDs.",
        """56|        return unique_fields([(x["task_id"], x) for x in map(json.loads, f)])
74|    return unique_fields([(x["id"], x) for x in map(json.loads, file.read_text().splitlines())])"""),
    "stream-choice": Task(EVAL, ((1, 21), (96, 153), (314, 354)),
        "The single-completion client sometimes concatenates two alternatives. In request, "
        "raise ValueError for multiple choices in one event or any explicit nonzero choice index "
        "even in a later event. Keep usage-only events, missing indices and fragmented tools.",
        """130|            if len(event.get("choices", [])) > 1:
130|                raise ValueError("multiple choices")
130|            for choice in event.get("choices", []):
130|                if choice.get("index", 0) != 0:
130|                    raise ValueError("wrong choice index")"""),
    "stream-tail": Task(EVAL, ((1, 21), (96, 153), (314, 354)),
        "After a choice reports a finish_reason, request must reject any later nonempty "
        "content, tool-call fragments or another finish_reason with ValueError. Allow the last "
        "text and finish_reason together, empty deltas, final usage and the DONE marker.",
        """134|                if finish and (delta.get("content") or delta.get("tool_calls") or choice.get("finish_reason")):
134|                    raise ValueError("data after finish")
134|                finish = choice.get("finish_reason") or finish"""),
    "timing-data": Task(EVAL, ((1, 21), (357, 429)),
        "Corrupt result rows make compare report impossible throughput. Before aggregation, "
        "validate each side's seconds as finite positive int or float and ttft as None or a "
        "finite number in [0, seconds]. Reject booleans and bad values with ValueError. "
        "Preserve the return schema and existing pairing checks.",
        """3|import gzip
3|import math
420|        for r in (row, other):
420|            sec, first = r["seconds"], r["ttft"]
420|            if type(sec) not in (int, float) or not math.isfinite(sec) or sec <= 0:
420|                raise ValueError("invalid duration")
420|            if first is not None and (type(first) not in (int, float) or not math.isfinite(first) or not 0 <= first <= sec):
420|                raise ValueError("invalid first token time")
420|        if (row["request_sha256"] != other["request_sha256"] or"""),
    "depth-audit": Task(EVAL, ((1, 21), (77, 108), (357, 391)),
        "Scoring imported results can silently label a short prompt as a deep run. In evaluate, "
        "require every code or retrieval row to report usage.prompt_tokens as an integer equal "
        "to the configured depth. Raise ValueError on missing or invalid counts, including "
        "when both engines report the same wrong length. Leave other suites alone.",
        """378|        if suite in ("code", "retrieval"):
378|            count = row.get("usage", {}).get("prompt_tokens")
378|            if type(count) is not int or count != args.depth:
378|                raise ValueError("invalid prompt depth")
378|        rows[name] = row"""),
}
