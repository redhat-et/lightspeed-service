# RHOKP evaluation kit: CPU and GPU writers on the 100-question ruler

This directory holds the configuration we used to measure OLS answer quality on
the RHOKP stack, where docs retrieval is the built-in `search` tool that OLS
proxies to the Red Hat Offline Knowledge Portal (RHOKP) MCP server. Results are
in [RESULTS.md](RESULTS.md).

Writer models, judge models, endpoints and the OLS image digests are
placeholders. Configure them for your own environment. The RHOKP image is the
public Red Hat image, kept by digest.

## What is here

| file | purpose |
|---|---|
| `../eval_data.yaml` | the 100-question ruler (ruler-v1, sha256 `c1488c47…`): main's set plus two gold-correction commits (seven corrected answers) |
| `manifests/rhokp.yaml` | stock RHOKP image as a Deployment, Service (service-ca TLS on 8443) and NetworkPolicy (ingress from the namespace only, no egress) |
| `manifests/arm-cpu.yaml` | OLS arm for the CPU writer: ServiceAccount, Service, Deployment |
| `manifests/arm-cpu-search-first.yaml` | CPU arm that mounts the search-first system prompt |
| `manifests/arm-cpu-forced.yaml` | CPU arm on an image built with the forced-search patch, with `OLS_FORCE_FIRST_SEARCH=1` |
| `manifests/arm-gpu.yaml` | OLS arm for the GPU writer |
| `manifests/search-first-prompt.yaml` | ConfigMap carrying `system_prompt_search_first.txt` |
| `olsconfig-cpu.yaml` | CPU arm config: `max_results: 3`, `max_iterations: 10` |
| `olsconfig-cpu-search-first.yaml` | the same, plus `system_prompt_path` pointing at the search-first prompt |
| `olsconfig-cpu-forced.yaml` | identical to `olsconfig-cpu.yaml` (the change is in the image) |
| `olsconfig-gpu.yaml` | GPU arm config: `max_results: 5`, `max_iterations: 10` |
| `system_prompt_search_first.txt` | main's default system prompt, verbatim, plus one sentence (below) |
| `passage_capture.py` | calls RHOKP `search` directly with each raw question and stores the passages |
| `judges_panel.example.yaml` | judge panel template: any number of judges, all configurable |

## Placeholders

| placeholder | meaning |
|---|---|
| `<CPU_WRITER_URL>`, `<CPU_WRITER_MODEL>` | the in-cluster CPU model (vLLM, OpenAI-compatible) |
| `<GPU_WRITER_URL>`, `<GPU_WRITER_MODEL>` | the GPU model (OpenAI-compatible endpoint) |
| `<OLS_IMAGE>` | OLS built without the forced-search commit (main's behaviour) |
| `<OLS_IMAGE_WITH_FORCE_PATCH>` | OLS built from this branch, including the env-gated patch |
| `<CPU_WRITER_API_KEY>` | value for the CPU writer's `cpu-writer-creds` Secret (the local vLLM ignores it) |
| `<JUDGE_MODEL_*>`, `<OUTPUT_BUDGET>` | judge models and their output budgets |

Create the `cpu-writer-creds` and `gpu-writer-creds` Secrets in the namespace,
each with an `api-key` entry. Set the CPU value to `<CPU_WRITER_API_KEY>` (the
local vLLM ignores it) and the GPU value to the endpoint's key. No real key is in
this directory.

## The two search-first changes

**Prompt (config only).** `system_prompt_search_first.txt` is main's default
system prompt with this one sentence appended:

> For any question about OpenShift or the Red Hat products listed above, you must
> call the `search` tool before you answer, and base your answer on what it
> returns.

Load it with `ols_config.system_prompt_path`. No code change is involved.

**Forced (code).** The commit on this branch that touches
`ols/src/query_helpers/llm_execution_agent.py` binds tools with
`tool_choice="required"` on round 1 when the docs `search` tool is present and
`OLS_FORCE_FIRST_SEARCH=1`. Later rounds are unchanged, and the final round
keeps `tool_choice="none"`. With the variable unset, behaviour is identical to
main. A named `tool_choice` was tried first; the server returned
`finish_reason="stop"`, which OLS treats as the end of the turn, so the call was
dropped.

## Arm settings

- `OCP_CLUSTER_VERSION` must be set on every arm (we used `4.21`). Without it,
  docs search fails closed and every answer is ungrounded.
- `max_iterations: 10` (tool rounds). With 5, the GPU writer ran out of rounds
  and returned empty answers on 27 of 100 questions.
- `max_results` is the number of RHOKP passages per `search` call. Each passage
  is a whole section: about 2.1k tokens per passage (cl100k, direct capture);
  about 3.1k as counted in the writer's tool results (different tokenizer and
  wrapping). We use 3 for CPU and 5 for GPU.
- `SSL_CERT_FILE` points at `/etc/certs/bundle/ca-bundle.crt` on an `emptyDir`.
  OLS writes that file at startup (`runner.py`, `_ensure_cert_bundle`): it
  concatenates the system CA bundle with every `.crt`/`.pem` under the sibling
  `/etc/certs/` mounts (here `service-ca/service-ca.crt`) and writes the combined
  file. No init container is involved; the write happens because
  `dev_config.run_on_localhost` is false.
- Arms are plain Deployments, with no operator and no exporter sidecar. The
  manifests are copied from what ran, with the cluster-specific values removed.

## How we ran it

1. Deploy RHOKP and wait for Solr to be ready. The MCP endpoint answers `/mcp`
   with 503 for about 70 s after start while it loads.
2. Build OLS from this branch and deploy one arm at a time, with its olsconfig
   as a ConfigMap named `olsconfig` (the GPU arm uses `olsconfig-gpu`).
3. Warm up with 10 throwaway questions, then run the 100 questions in ask mode
   with lightspeed-evaluation against the arm's route. We used a 1800 s route
   timeout.
4. Rejudge the stored answers with the judge panel. Re-ask each failed judge cell
   once with the same settings. If it still fails, the item is unscorable and is
   excluded from both arms of any comparison. Empty answers score 0.0.
5. Compare arms pairwise on items scorable in both, using a 10k-sample bootstrap
   CI of the mean score difference.
