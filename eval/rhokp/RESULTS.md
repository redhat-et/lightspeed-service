# RHOKP stack results: CPU vs GPU writer on ruler-v1 (2026-12-02/03)

All arms ran the same 100 questions (ruler-v1) through OLS built from main, with
docs retrieval through the RHOKP MCP `search` tool. The **CPU writer** is an
in-cluster model on vLLM CPU; the **GPU writer** is a hosted model. Each arm ran
once. Answers were scored by an LLM judge panel (PASS = mean score ≥ 0.75).
Unscorable items are excluded from both arms of each comparison, and empty
answers score 0.0. Every number states its n.

## Arms

| arm | writer | `max_results` | tool rounds | change |
|---|---|---|---|---|
| cpu-v1 / gpu-v1 | CPU / GPU | 5 | 5 | as first shipped |
| cpu-v1b / gpu-v1b | CPU / GPU | 5 | 10 | round cap raised |
| cpu-v1c | CPU | 3 | 10 | fewer passages |
| cpu-v1d | CPU | 3 | 10 | + search-first prompt sentence |
| cpu-v1e | CPU | 3 | 10 | + forced `tool_choice="required"` on round 1 |

## Scores

| arm | panel pass (n) | mean | empty | unscorable | latency p50 / p95 |
|---|---|---|---|---|---|
| cpu-v1 | 60 (99) | 0.696 | 0 | 1 | 20.5 / 50.3 s |
| gpu-v1 | 56 (96) | 0.607 | 27 | 4 | 12.1 / 16.6 s |
| cpu-v1b | 56 (100) | 0.682 | 0 | 0 | 22.5 / 55.7 s |
| gpu-v1b | 76 (94) | 0.789 | 10 | 6 | 13.2 / 29.5 s |
| cpu-v1c | 60 (98) | 0.715 | 0 | 2 | 17.7 / 39.8 s |
| **cpu-v1d** | **71 (97)** | **0.782** | 0 | 3 | 21.2 / 44.4 s |
| cpu-v1e | 68 (99) | 0.780 | 0 | 1 | 21.3 / 45.6 s |

Paired comparisons (items scorable in both, 10k bootstrap):

| comparison | n | mean gap [95% CI] | reading |
|---|---|---|---|
| cpu-v1c − cpu-v1b | 98 | +0.034 [−0.014, +0.085] | noise |
| **cpu-v1d − cpu-v1c** | 96 | **+0.067 [+0.019, +0.120]** | gain; net +11 passes (17 gained, 6 lost) |
| cpu-v1e − cpu-v1c | 97 | +0.064 [+0.018, +0.113] | gain; net +7 passes |
| gpu-v1b − cpu-v1c | 92 | +0.065 [−0.014, +0.143] | CI crosses 0 |
| gpu-v1b − cpu-v1d | 92 | +0.015 [−0.053, +0.083] | level on mean; GPU passes 8 more (75 vs 67) |

Noise floor: cpu-v1 and cpu-v1b ran an identical path (the CPU writer never uses
more than 2 rounds) and scored 60 vs 56.

## Findings

1. **The GPU writer was capped by tool rounds.** With 5 rounds it returned 27 empty
   answers; with 10 that fell to 10. Of the remaining empties, 9 stop at 10/10
   rounds and 1 is a service 500 ("tool-result safety inspection could not be
   completed").
2. **rows=3 on CPU is faster at the same quality.** Three passages carry ~0.58× the
   tool-result tokens of five. p50 latency fell 21% and p95 28%, and writer input
   fell 31%. Each passage is a whole section: about 2.1k tokens per passage
   (cl100k, direct capture); about 3.1k as counted in the writer's tool results
   (different tokenizer and wrapping). We use rows=3 as the CPU default.
3. **The CPU writer skipped the docs search on ~30% of questions** (29/100 in
   cpu-v1c) and passed 45% of those, against 68% when it searched. The GPU writer
   searched on 99/100.
4. **One prompt sentence fixes most of it.** cpu-v1d searched on round 1 for 97/100
   questions. On the 29 questions cpu-v1c never searched, it went from 13 to 21
   passes (+8, pre-registered subset). The other questions moved +3, inside the −3
   non-inferiority floor. Cost: p50 latency 17.7 → 21.2 s, writer input +32%.
5. **The code-level force adds nothing over the prompt.** cpu-v1e searched on 100/100
   questions but gained +7, not +11. It also searches before refusing clearly
   off-topic questions, which the prompt arm refuses without a tool call.
6. **Retrieval scores do not predict failures.** `score / original_score − 1` is the
   query-to-chunk cosine. On every returned passage it fell between 0.73 and 0.95,
   and its AUC against CPU pass/fail was 0.45–0.58 across the top-1, max, mean and
   gap features (0.5 = chance). Score-threshold routing does not work here.
7. **60 of 100 questions are answerable from RHOKP's top 5 passages.** All returned
   passages were product documentation.

## Defects seen

- `search_offloaded_content` failed on every call ("signal only works in main thread
  of the main interpreter"): 444 failures in gpu-v1b. It wastes GPU tool rounds.
- One request returned a 500 from the tool-result safety inspection.
- Reasoning judges sometimes use their whole output budget and return no score, even
  at 8192 tokens. Those items are the unscorable ones above.

## Caveats

- One run per arm. The search-first gain is about 1.7× the run-to-run noise.
- The search-first subset was chosen from the same ruler, so this is in-sample
  evidence. Replication on a different question set is the next step.
- The "answerable" labels were computed with 5 passages and reused for rows=3.
