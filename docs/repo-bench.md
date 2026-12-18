# Repository patch pilot

Each case starts from commit `0c49ed98a0aeb8d7494f5c4a9a7bbf94188f86e8`. The ten tasks cover two Python modules in this repository. Four exercise trace validation and expert cache replay. Six exercise tool schemas, fixture loading, streamed completions and result scoring. They are new tasks on existing code. The cases and reference edits live in `scripts/repo_cases.py`.

Each engine sees the same issue and source within a given edit format. The 16K prompt includes more read-only repository excerpts around the editable code. The model gets one attempt and no tools. A capped response fails even if the partial patch would pass.

The grader runs the pinned Phase 5 Python tests and one task-specific check from `tests/repo_checks.py` inside a disposable Bubblewrap namespace. The candidate sees a read-only copy of the relevant sources and tests, a private scratch directory and the system Python runtime. It cannot write to the checkout. The tests are withheld from the prompt. Run both controls before collecting responses. The original source must pass the existing suite and fail the task check. Each reference edit must pass both.

## Local setup

Run from the root with the frozen Phase 5 artifacts. The CPU tool links the same chat template and tokenizer as the native engine. It writes little-endian IDs on this x86-64 host.

```sh
mkdir -p runs/phase6
c++ -std=c++20 -Wall -Wextra -Wpedantic -Isrc tools/repo_prompt.cpp runs/phase5/overlap/librdna_core.a -o runs/phase6/repo_prompt
python3 -B scripts/repo_bench.py controls
python3 -B scripts/repo_bench.py prepare
python3 -B -m unittest tests.test_repo_bench tests.test_phase5
```

The runner uses the local cooling checks in `runs/thermal/resume.sh` and `runs/thermal/kraken-pump.sh`, the systemd user manager, a Vulkan validation layer and the Phase 5 model paths. It starts one fresh process per task, with no prefix reuse. All engines share a CPU allowance of 6 ms per 10 ms across all threads. The guard runs outside that allowance. It stops at 85°C CPU, 90°C GPU junction or less than 2,048 MiB free device memory.

## Search and replace

The default format uses one original line number per replacement line. With `--edit-format search`, the prompt shows unnumbered source. Each search must match a unique sequence of whole lines in one editable excerpt, including indentation. The grader checks all blocks against the original file and rejects the entire patch if any match fails or overlaps another. An empty replacement deletes the matched lines.

The two formats use the same issues, editable ranges and tests. The amount of read-only context varies slightly to keep the prompt length fixed. The search runs live under `runs/phase6/search/`. The report counts patches that applied separately from fixes that passed the tests.

Prepare the prompts and check the reference patches on the CPU.

```sh
python3 -B scripts/repo_bench.py controls --edit-format search
python3 -B scripts/repo_bench.py prepare --edit-format search
```

After checking GPU ownership and cooling, run one case at a time. Keep the 256-token limit for comparison with the numbered baseline. Review the guard log after each case.

```sh
python3 -B scripts/repo_run.py controlled rdna bank-size 4096 --limit 256 --edit-format search
```

After ten attempts per format, compare the same engine across both runs.

```sh
python3 -B scripts/repo_report.py controlled 4096 --engine rdna
python3 -B scripts/repo_report.py controlled 4096 --engine rdna --edit-format search
```

Omit `--engine rdna` for the three-engine comparison. The report refuses an incomplete set unless you explicitly select matched cases or a single task.

### Native run with a supplied opening marker

The native server can start an answer with `<<<<<<< SEARCH` and a newline. Those tokens count toward the output limit. The prefix contains no source text. Use a separate label and report this score on its own. The commands below also raise the limit to 1,024 tokens, so the comparison measures both changes together.

```sh
python3 -B scripts/repo_run.py assisted rdna bank-size 4096 --limit 1024 --edit-format search --search-prefix
python3 -B scripts/repo_report.py assisted 4096 --engine rdna --edit-format search --search-prefix
```

Run each of the ten cases once before scoring. A patch only passes if it satisfies the task check and the existing tests.

## Controlled comparison

Check the GPU is free before each invocation. Inspect the guard log and cooling readings after each. Stop on any hardware failure. Creating `runs/phase6/STOP` aborts an active guarded run and blocks new runs. A run label, depth, task and engine identify a single attempt. The runner refuses to overwrite an existing attempt.

```sh
python3 -B scripts/repo_run.py smoke rdna bank-size 4096 --limit 32
python3 -B scripts/repo_run.py smoke llama bank-size 4096 --limit 32
python3 -B scripts/repo_run.py smoke strata bank-size 4096 --limit 32
python3 -B scripts/repo_report.py smoke 4096 --task bank-size
```

Use 16384 for the longer prompt. Use a fresh label and the same output budget for every case in a full comparison. The default report requires all ten cases on all three engines at that depth. With `--matched` it scores only tasks completed by all three and lists exclusions. The report checks prompt and request hashes, guard summaries, token budgets and scores. It includes failed answers in the denominator. Guarded time covers process startup, the request, shutdown and the six-second cooldown. It excludes preflight and grading. Partial results omit the hourly rate.

The native and llama.cpp servers report client-observed first text. The Strata CLI reports its own first-token time. Treat these as diagnostics. Only the full guarded duration uses a common clock. The native engine uses the frozen Phase 5 build, llama.cpp uses b13358 and Strata uses 0.1.81 with all cache misses sent to the GPU. They share the Swift IQ3_XXS source and Q8_0 lookup. Strata's packer rounded 241 tensors and the runtime converts 20 BF16 attention matrices to Q8_0. A passing patch establishes behavior on the tests, without establishing logit parity or performance at unrestricted CPU settings.

The local Swift pack omitted Strata's draft block. Keep the CPU quota and drafting settings with any timing claims. The [RX 6800 XT comparison](daily-coding.md#strata-on-the-rx-6800-xt) explains why the published MTP results and the local OpenCode runs differ.
