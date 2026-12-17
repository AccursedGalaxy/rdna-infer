"""Rescore completed, matched cases. Exclude none of the attempts in a cohort."""
import argparse
from collections import Counter
import json
import math
from statistics import median

from repo_run import BASE, DEPTHS, ENGINES, ROOT, TASKS, decode_strata, inputs, metrics, request_body, score
from repo_bench import FORMATS, SEARCH, cohort, digest


def report(label, depth, names, edit_format="lines", engines=ENGINES, search_prefix=False):
    if search_prefix and (engines != ("rdna",) or edit_format != "search"):
        raise ValueError("Search prefix requires --engine rdna --edit-format search")
    totals = {engine: [] for engine in engines}
    limit = None
    for name in names:
        meta, ids = inputs(name, depth, edit_format)
        folder = cohort(ROOT, edit_format)/label/str(depth)/name
        for engine, rows in totals.items():
            run = folder/engine
            if not (run/"grade").is_file():
                raise ValueError(f"Incomplete cohort at {run}")
            cfg = json.loads((run/"config.json").read_text())
            args = {"edit_format": "lines", "search_prefix": False, **cfg["args"]}
            if limit is None:
                limit = args["limit"]
            expected = digest(json.dumps(request_body(meta, limit, search_prefix)).encode())
            if (cfg["commit"] != BASE or cfg["request_sha256"] != expected or
                    cfg["ids_sha256"] != meta["ids_sha256"] or
                    args != dict(engine=engine, label=label, task=name, depth=depth, limit=limit,
                                 edit_format=edit_format, search_prefix=search_prefix)):
                raise ValueError(f"Unmatched input at {run}")
            row = json.loads((run/"response.json").read_text())
            if search_prefix and not row["content"].startswith(SEARCH + "\n"):
                raise ValueError(f"Missing response prefix at {run}")
            guard = metrics((run/"log").read_text(errors="replace"), engine)
            usage = row["usage"]
            seconds = row["guarded_seconds"]
            if (not guard.items() <= row.items() or not math.isfinite(seconds) or seconds <= 0 or
                    usage["prompt_tokens"] != depth or usage["prompt_tokens_details"]["cached_tokens"] or
                    not 0 < usage["completion_tokens"] <= limit):
                raise ValueError(f"Invalid record at {run}")
            if engine == "strata":
                raw = decode_strata((run/"stdout").read_text(), ids, limit)
                if any(row[k] != v for k, v in raw.items()):
                    raise ValueError(f"Output mismatch at {run}")
            result = score(name, row, edit_format)
            if result != (run/"grade").read_text().strip():
                raise ValueError(f"Grade changed at {run}")
            rows.append(dict(row, name=name, result=result))
    summary = {}
    for engine, rows in totals.items():
        seconds = sum(r["guarded_seconds"] for r in rows)
        passed = sum(r["result"] == "pass" for r in rows)
        delays = [r["ttft"] for r in rows if r["ttft"] is not None]
        summary[engine] = dict(passed=passed, cases=len(rows), outcomes=dict(Counter(r["result"] for r in rows)),
            results={r["name"]: r["result"] for r in rows},
            guarded_seconds=round(seconds, 3),
            correct_per_guarded_hour=round(3600 * passed / seconds, 2) if len(rows) == len(TASKS) else None,
            median_first_token_s=median(delays) if delays else None,
            peak_cpu=max(r["cpu_c"] for r in rows), peak_junction=max(r["junction_c"] for r in rows),
            peak_mib=max(r["peak_mib"] for r in rows), minimum_free_mib=min(r["free_mib"] for r in rows))
        if edit_format == "search" or len(engines) == 1:
            summary[engine]["applied"] = sum(r["result"] not in ("incomplete", "invalid-patch") for r in rows)
    result = dict(label=label, depth=depth, limit=limit, engines=summary)
    if edit_format == "search" or len(engines) == 1:
        result["edit_format"] = edit_format
        result["search_prefix"] = search_prefix
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("depth", type=int, choices=DEPTHS)
    parser.add_argument("--edit-format", choices=FORMATS, default="lines")
    parser.add_argument("--search-prefix", action="store_true", help="Score native responses with a supplied SEARCH marker")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", choices=TASKS, help="Report one pilot without a throughput ranking")
    group.add_argument("--engine", choices=ENGINES, help="Score all ten tasks for one engine")
    group.add_argument("--matched", action="store_true", help="Only tasks completed by every engine")
    args = parser.parse_args()
    names = [args.task] if args.task else list(TASKS)
    if args.matched:
        folder = cohort(ROOT, args.edit_format)/args.label/str(args.depth)
        names = [name for name in TASKS if all((folder/name/e/"grade").is_file() for e in ENGINES)]
        if not names:
            parser.error("No complete three-engine cases")
    engines = (args.engine,) if args.engine else ENGINES
    result = report(args.label, args.depth, names, args.edit_format, engines, args.search_prefix)
    result["excluded_tasks"] = [name for name in TASKS if name not in names]
    print(json.dumps(result, indent=2))
