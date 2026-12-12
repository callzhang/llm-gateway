# llm-gateway

A lightweight local LLM gateway that dynamically allocates GPU slots for [vLLM](https://github.com/vllm-project/vllm) backends and exposes them through a [LiteLLM](https://github.com/BerriAI/litellm) proxy.

## What it does

```
Client
  │
  ▼
LiteLLM proxy  (:8901)   — OpenAI-compatible API, routing, fallbacks
  │
  ▼
model_manager  (:8002)   — Dynamic GPU slot allocator
  │               │
  ▼               ▼
vLLM slot 0    vLLM slot 1    …  vLLM slot N
GPU 0 :9000    GPU 1 :9010      GPU N :9000+N×10
(on-demand)    (on-demand, scale-out)
```

**model_manager** is a thin routing and scheduling layer. It sits between LiteLLM and vLLM and handles:

- **Cold start** — first request for a model spins up vLLM on a free GPU slot
- **Idle unload** — no requests for N seconds → kill vLLM, free the slot
- **Scale-out** — ≥2 concurrent requests on an occupied slot → spawn a second instance on the next free slot, round-robin across both
- **Scale-in** — the extra instance idles out naturally
- **gpu_busy 503** — all slots occupied by other models → immediate error (no queue)
- **Sticky routing** — `x-task-id` header pins all turns of a task to the same vLLM slot for KV-cache reuse; the binding lapses after `STICKY_IDLE_TTL` (300 s) idle, and a sticky request whose slot is queueing may still overflow to the peer region

model_manager does **no data transformation** — it receives standard OpenAI chat/completions requests from LiteLLM and proxies them verbatim to vLLM.

## Key design decisions

### Why not just run vLLM directly?

On a 2-GPU workstation where GPU 0 is also used for desktop/other tasks, you want:
- Models that load on demand (not always occupying VRAM)
- Automatic unloading after inactivity
- Multiple models sharing the same GPUs with mutual exclusion

### Port layout

vLLM's EngineCore subprocess binds `api_port + N` (typically +2) for its internal ZMQ IPC socket. Slots must be spaced far enough apart that one slot's EngineCore cannot collide with another slot's API port.

```
Slot 0  API :9000  →  EngineCore IPC :9002  (internal, not exposed)
Slot 1  API :9010  →  EngineCore IPC :9012  (well clear of slot 0)
Slot 2  API :9020  →  EngineCore IPC :9022  …
```

If you assign consecutive ports (e.g. 9000 and 9001), slot 1 will always fail with *Address already in use*. The default gap of 10 is conservative and safe.

### Co-resident small models (VRAM budget, not a slot)

A slot holds one large model per GPU.  A *co-resident* model (`ModelConfig(coresident=True)`,
today `qwen3-asr-0.6b`, ~3 GiB) instead shares a GPU with whatever primary owns the slot:

- **Admission by budget.** A request is placed on a GPU whose *current* free VRAM (nvidia-smi),
  minus what co-resident models still starting there will take, covers the model's min-viable
  footprint (`MODEL_MIN_VIABLE_GIB`, in GiB so it holds on any card size) plus `HARD_MARGIN_MIB`.  A GPU without a
  primary is preferred, then the one with the most room.  If none fits the caller gets 503
  `gpu_busy` with each GPU's free GiB.
- **Lanes.** Each (model, GPU) gets a virtual slot with a fixed port
  (`GPU_CORESIDENT_PORT_BASE + gpu*100 + model_index*10`, default 9100+), outside `self.slots`,
  so it never occupies or blocks a primary slot.  Ports are fixed so a restart adopts the vLLM
  it left running.
- **Primaries outrank it.** Before a primary spawns, an *idle* co-resident model on that GPU is
  stopped if the primary would otherwise be too tight.  A busy one is left alone.
- **Own idle timeout** (`ModelConfig.idle_timeout`, ASR: 300 s) and no scale-out replicas.
- `_check_gpu_free` treats live backends' process groups as expected neighbours; any other vLLM
  process on the GPU is still a leftover.
- Requests: `POST /v1/audio/transcriptions` (multipart; `model` is read from the form field
  without copying the upload).  Status: `coresident` list in `/admin/status`.

#### ASR adapter (`asr_adapter/`)

The transcription route is not a raw proxy.  `model_manager` decodes the upload with ffmpeg and
runs the whole pipeline itself, so every client of `qwen3-asr` gets the same protections:

1. **Chunking** — ~30 s pieces (`ASR_CHUNK_SECONDS`), each cut at the quietest frame near the
   target so words are not sliced.  <=60 s fits the lane's `--max-model-len 1536`; longer needs a
   larger max-model-len (and fewer `--max-num-seqs` to stay inside the VRAM budget).  Measured on
   CPU, longer chunks are slightly slower and no more accurate, so 30 s stays the default.
2. **Silence** — each chunk is trimmed to its voiced span and silent chunks are skipped (the model
   loops on mostly-silent input).
3. **Loop guard** — a chunk whose text is dominated by a repeating phrase is dropped and listed in
   `dropped_segments`.
4. **Engines, per request** — the GPU lane first (`GpuBackend.transcribe_chunk`); when it declines
   (no room, cold-start failure, error) the rest of the request runs on the **CPU worker**
   (`asr_adapter/cpu_worker.py`, transformers bf16 in a child process spawned on demand, stopped
   after `ASR_CPU_IDLE_SECONDS`, one inference at a time, `nice 10`).  The response's `engine`
   field says `gpu`, `cpu` or `gpu+cpu`.  If the CPU worker itself fails the answer is 503.

Formats: `json`, `verbose_json` (segments with start/end), `text`.  Settings: `ASR_CHUNK_SECONDS`,
`ASR_CPU_PYTHON` (needs transformers >= 5.13: the miniforge base), `ASR_CPU_THREADS`,
`ASR_CPU_IDLE_SECONDS`, `ASR_HF_HOME`, `ASR_GPU_API_KEY`.

### Context-window fitting (`context_fit.py`, run by `model_manager.py`)

vLLM rejects a request whose prompt plus requested output exceeds `--max-model-len`, and LiteLLM
passes that 400 through (it only has `context_window_fallbacks`, which needs a second, larger
model, and `trim_messages`, a helper nothing calls, which neither caps output nor counts with the
model's chat template). `model_manager` therefore makes every `/v1/chat/completions` request fit
just before it forwards it to vLLM.

It runs there, not in a LiteLLM hook, because that is the first place the prompt is complete:
LiteLLM's Responses bridge appends the stored `previous_response_id` history *after* its pre-call
hooks, so a hook could count that history but never trim it. By the time the request reaches
`model_manager` it is a plain chat body with the whole history in `messages`, whatever API the
client used (`/v1/chat/completions`, `/v1/responses` with or without `previous_response_id`, Open
WebUI). A native `/v1/responses` call straight to `model_manager` (bypassing LiteLLM) has no
`messages` and is passed through untouched. The sticky-routing key is taken from the client's
original messages before fitting, since dropping old turns changes the first user message.

Input is counted exactly with the model's own tokenizer and chat template (tool definitions
included). With *R* = window − input −
512 safety margin, *requested* = the caller's output cap (or `litellm_params.max_tokens`) and
*F* = requested / 1.1:

OpenCode owns conversation compaction for CoSens App. On Chat Completions and Responses requests
with `X-OpenCode-Client`, LiteLLM passes a context preservation flag to model_manager. The model
receives the full history, including the transcript sent for summarization and the checkpoint
sent on later turns. The gateway caps output at *R* and returns HTTP 400 with
`context_length_exceeded` if *R* falls below the smaller of *requested* and 1024. OpenCode can
then compact and retry with a smaller request.

The following policy applies to requests without the context preservation flag.

| Situation | Action |
|---|---|
| R ≥ requested | untouched |
| F ≤ R < requested | cap the output at R. The model stops there with `finish_reason: "length"` (through the Responses bridge: `status: "incomplete"`) — a normal response, not an error |
| R < F | shrink the input, least lossy step first, recounting after each and stopping once R ≥ F (steps 1–3 below), then drop the oldest turns (step 4), then cap the output at what is left |
| F unreachable | drop turns only if R < 1024 (just far enough to reach 1024); otherwise keep them and cap |
| R < 1 even with only the latest turn | untouched; vLLM returns its own explicit 400 |

Input-shrinking steps, in order. Steps 1–3 only touch turns before the latest user message;
system/developer messages and the latest turn are never modified.

1. **Drop thinking.** Qwen's chat template keeps `reasoning_content` of old turns, so it is billed
   in full (measured: 1,873 vs 68 tokens for one old turn). Removes `reasoning_content`,
   `thinking_blocks` and a leading `…</think>` in answers.
2. **Stub near-duplicates.** A message ≥ 98% similar (Jaccard over word 5-grams, ≥ 400 chars) to a
   *later* message is replaced by a one-line stub; the latest copy is the current state. The
   message itself stays, so roles and tool-call pairing are intact.
3. **Cap tool arguments and results** to `model_info.tool_cap_tokens` (2000), keeping head and
   tail. Arguments stay valid JSON: only string values inside them are cut.
4. **Drop the oldest turns.**

Requests that already fit are never modified, so vLLM's prefix cache stays valid. Steps 1 and 3
are per-message and deterministic; 2 and 4 change earlier messages, which only costs cache hits on
conversations that overflow.

A *turn* starts at a user message and runs to the next one, so a tool call always travels with
its result.
Limits come from `config.yaml` (`model_info.max_input_tokens`, `max_output_tokens`, `tokenizer`,
`tokenizer_revision`, optional `tool_cap_tokens`); LiteLLM registers the first two into `litellm.model_cost`. A model that
declares a window without a tokenizer fails at startup (model_manager loads the tokenizers once,
~5 s). Known gaps: image tokens expand inside vLLM and only their placeholder is counted (the 512
margin absorbs small images). Reasoning models spend the output cap on thinking first, so a tight
cap can end the answer before any visible text. LiteLLM 1.99 reported a capped Responses answer as
`status: "incomplete"` with `incomplete_details: null` (1.104 and later fill `reason`, not checked
here); clients should key on `status`.

**Cost** (qwen3.8-27b tokenizer + chat template, 32-core host, 2026-10-22): one count is about
1.5-2 µs/token, so 29k tokens ≈ 50 ms, 113k ≈ 220 ms, 169k ≈ 300 ms. A request that fits costs
that one count. A 169k-token request that must be shrunk takes 11 counts ≈ 2 s. The work runs in
a thread, so the event loop stays responsive (max lag 13 ms during a 2 s fit), but the tokenizer
is behind a lock: four such overflowing requests at once take ≈ 8 s in total.

**How often it fires.** `scripts/context_fit_stats.py` counts, from `model_manager.log` (from the
first `context_fit: limits for` line on), the chat requests routed and the requests whose input had
to shrink, by the furthest stage reached (thinking, dedup, tool-cap, drop-turns), plus output caps
and requests left to vLLM. The `llm-context-fit-stats.timer` user unit (copy
`systemd/llm-context-fit-stats.*` to `~/.config/systemd/user/`, then
`systemctl --user enable --now llm-context-fit-stats.timer`) appends that report daily at 09:00 to
`logs/context_fit_stats.report`. Before the move to model_manager only 60 WARNING lines survived in
the LiteLLM log, and SpendLogs truncates stored prompts, so there was no way to measure this.
Prompt sizes in SpendLogs (qwen3.8-27b, 100,343 requests over 8 days) show it is rare: p99 is 18.9k
tokens, 0.30% exceed 32k and 0.007% exceed 100.8k, the size at which a 32,768-token output stops
fitting.

**Callback loading.** LiteLLM execs each callback in `config.yaml` by file path without registering
it in `sys.modules`, so callback files must not use `@dataclass` or import sibling modules by name
(`run_litellm.sh` puts nothing on `PYTHONPATH`).
`tests/test_litellm_callbacks.py` loads every callback the way the proxy does; run it before
restarting `llm-litellm` after editing one.

### Scale-out threshold

Scale-out is driven by vLLM's real queue (`num_requests_waiting`, summed over a model's replicas),
sampled every 10s into a sliding-window accumulator (`SCALE_OUT_TIERS`, default `4:100,3:200,2:300`
= depth:seconds, window `SCALE_WINDOW`=900s). Each firing adds **one more replica** on the emptiest
free slot with room; there is no fixed replica cap, so the 7-GPU A100 region can grow a model past two
GPUs. Only one spawn is in flight per model: while a replica is still starting there is no accrual.
Extra replicas (every one but the lowest slot) shed after `REPLICA_IDLE_TIMEOUT` once the model has
been quiet for `REPLICA_QUIET_BEFORE_RECLAIM`.

New chat requests without a task binding go to the lowest slot with fewer than `PACK_REQUESTS` (default 2)
in flight, and to the least-loaded instance once every one has that many. Under light load the higher
slots get nothing, fall idle and are reclaimed as above; spreading requests evenly kept every replica a
little busy, so none was. `PACK_REQUESTS=0` spreads them evenly. See `docs/priority-dispatch.md`.

A slot can also be overloaded with an empty queue: vLLM admits every request and serves each one
slowly. When every running replica has at least `SCALE_OUT_BUSY_REQUESTS` (default 3) requests in
flight, the model also accrues at `1/SCALE_OUT_BUSY_SUSTAIN` per second (default 120s), in the same
window. A firing backed only by this busy signal takes a free slot and never evicts another model;
`SCALE_OUT_BUSY_REQUESTS=0` turns it off. Busy samples also count as backlog for scale-in.

### Request priority: granted by virtual key

model_manager's per-backend priority gate admits queued chat requests by the body field
`priority` (0-255, smaller first, missing = 100; design in `docs/request-priority-gate.md`).
Clients send it as a nested `extra_body: {extra_body: {priority: N}}` in the OpenAI SDK, which
LiteLLM forwards as a top-level field. A top-level `priority` is moved there by
`request_priority_hook.py`, so both forms work.

Priority 0 is a grant held by a LiteLLM virtual key, not something a client can claim:

- `request_priority_hook.py` (a LiteLLM callback) reads the key's metadata. A key with
  `gateway_priority: P` runs at P when the request sends no priority, and may only send a larger
  number. Any other key may send 1-255 as before; a 0 it sends becomes 1. Malformed values are left
  for model_manager to reject with 400. What a client sends is checked on every route
  (`/v1/messages` and `/v1/completions` too); the grant is only filled in on chat and Responses.
- The peer region's requests reach model_manager from another host without passing that hook, so
  model_manager raises their priority to `PEER_PRIORITY_FLOOR` (1). Only this host's LiteLLM
  (a loopback caller) can deliver a 0.
- Cross-region overflow (`OVERFLOW_QUEUE_DEPTH`) counts only the requests queued ahead of the
  incoming one (priority number <= its own). A granted request is not sent to the peer region for a
  queue it would jump; it waits at the head of the gate, up to `GATE_MAX_WAIT_SECONDS`.

Grant a key (master key from `gateway.env`):

```bash
curl -sS -X POST http://127.0.0.1:8900/key/update -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"key": "<key or its hash>", "metadata": {"purpose": "...", "gateway_priority": 0}}'
```

`/key/update` replaces the whole metadata object, so resend the existing fields. Keys on GPU4
(2026-11-22): only `friday-memory-us-prod` (US production friday-memory, created 2026-11-22, value
in `~/.config/llm-gateway/keys/friday-memory-us-prod.key`, mode 600) holds `gateway_priority: 0`.
`memory-ci-controller` is shared by prod cosens-rsi's `recipe_fallback`, US live Memory, the GPU4
test stack and CI, so it holds no grant; its clients' priority-0 requests now run at 1. A key
synced to the A100 (`scripts/sync_cn_litellm_keys.sh`) carries its metadata, but the A100's
LiteLLM does not load the hook.

### Streaming through Cloudflare: keepalive before the first token

Cloudflare answers 524 when the origin sends no response bytes for about 100 s. LiteLLM writes
nothing until model_manager's first chunk arrives, and model_manager sends nothing while a request
waits at the priority gate or in prefill. So a streaming request queued for minutes 524'd even
with `stream: true`. Keepalives from model_manager would not help: LiteLLM's OpenAI client drops SSE
comments, and LiteLLM still buffers its first real chunk before writing headers.

The bytes therefore come from LiteLLM itself. `litellm_settings.sse_keepalive_ping_interval_seconds:
15` turns on LiteLLM's TTFT keepalive (`open_sse_before_first_byte`). A streaming chat or
Responses request still silent after 15 s gets 200 `text/event-stream` headers and a `: ping\n\n`
comment every 15 s until the real stream starts. Gaps mid-stream get the same comment. Requests
that answer within 15 s are byte-identical to before, and non-streaming requests are unaffected.
SSE comments are ignored by spec; openai-python 1.109.1 and 2.30.0 were checked with
`responses.create(stream=True)` and `chat.completions.create(stream=True)`.

The trade-off: once a ping is sent, the status line is committed. A failure found later (an
upstream 4xx/5xx after the gate, or the peer region also failing) reaches the client as
`data: {"error": {..., "code": "<status>"}}` and `data: [DONE]` under the 200. The OpenAI SDK
raises `APIError` for it, not the status-specific subclass, and LiteLLM 1.99 replaced the message
with "Error processing stream start". A 503 `queue_overflow` from the gate still moves the request
to the peer region inside LiteLLM, behind the pings. `tests/test_litellm_proxy_stream.py` runs the
real proxy with this repo's `litellm_settings` against a slow fake upstream to pin this behaviour.

Pre-call hooks run inside that wrapper, so a hook must answer within one interval for its error
to keep a real HTTP status. On 2026-11-22 `previous_response_hook` waited up to 30 s for history,
so US prod Memory's streaming continuations got a 200, pings and a generic stream error instead of
a 410, and its jobs failed for good. The hook now answers 410 at once for an id this proxy never
issued (it must decrypt with this proxy's key to LiteLLM's managed id naming one of its
deployments), and waits at most 12 s for its own ids. Spend-log rows are written every
`general_settings.proxy_batch_write_at` (2) + 0-5 s, so a row lands inside that wait.
`tests/test_previous_response_hook.py` checks both numbers against `config.yaml`.

**Streamed responses can be continued with `previous_response_id`** since LiteLLM 1.108.19
(2026-11-27, checked in both regions). Use the id from `response.completed`. On 1.99 a streamed
answer answered 410, and a list-shaped `input` silently lost the user messages on replay
(`docs/litellm-upgrade-1.108.md`).

## Public-facing stack (Open WebUI + systemd target + tunnel)

Beyond the model_manager/LiteLLM/vLLM core, the deployment on this host exposes a
colleague-facing chat UI and groups every component under one systemd target.

```
https://llm.preseen.ai
   │  (Cloudflare tunnel — see "Public tunnel" below; NOT part of this repo)
   ▼
Open WebUI      127.0.0.1:8080   chat UI, login required
   ▼
LiteLLM proxy   127.0.0.1:8900   OpenAI-compatible API
   ▼
model_manager   127.0.0.1:8002   dynamic GPU slots → vLLM
```

### One unit to manage them all — `llm-gateway.target`

The stack is grouped under `systemd/llm-gateway.target`. Each service declares
`PartOf=llm-gateway.target`, so start/stop/restart on the target propagates to
all members, while each keeps its own `Restart=` supervision and log file.

```bash
sudo systemctl start    llm-gateway.target   # bring up the whole stack
sudo systemctl stop     llm-gateway.target   # tear it all down
sudo systemctl restart  llm-gateway.target
systemctl status        llm-gateway.target
# components remain independently controllable, e.g.:
sudo systemctl restart  llm-litellm
```

These are system units running as `derek`: systemd-oomd spares only root-owned cgroups from swap
kills, and it repeatedly killed model_manager when it was a user unit (2026-11). While
`llm-jit-warmup` is failed, `sudo systemctl restart --job-mode=ignore-dependencies llm-model-manager`
skips the warm-up.

Members: `llm-model-manager` · `llm-litellm` · `llm-open-webui`. Install/enable
everything with `systemd/install.sh`. The TTS access gateway was retired on 2026-11-27
(`ai-services` calls LiteLLM for speech); its code is kept.

### Loopback-only binding

Both `run_litellm.sh` (`--host 127.0.0.1`, :8900) and `run_open_webui.sh`
(`--host 127.0.0.1`, :8080) bind loopback only. There is **no** open port on the
LAN; the sole external entrypoint is the Cloudflare tunnel, which reaches these
services over `127.0.0.1` on this same host.

### Open WebUI signup restriction

Self-signup is restricted to company accounts. The allowlist is enforced by a
**local patch** in the Open WebUI venv
(`open_webui/routers/auths.py`) keyed off `SIGNUP_ALLOWED_EMAIL_DOMAINS`
(default `stardust.ai`, set in `run_open_webui.sh`). The very first user
(initial admin) is exempt; everyone else must use an allowed company domain.
Self-signup users get `DEFAULT_USER_ROLE=user` — signup cannot create admins.

> The patch lives in the gitignored venv and is lost on `pip install --upgrade
> open-webui`; re-apply it after any Open WebUI upgrade.

### Public tunnel — external root service, not in this repo

`https://llm.preseen.ai` is served by a **single host-wide Cloudflare tunnel**
that also fronts the other `preseen.ai` origins on this machine (embed, ocr,
eval-tracking, the memory-connector backends). It runs as a **root system
service** (`/etc/systemd/system/cloudflared.service`), with its source of truth
in a separate local repo: **`~stardust/preseen-ai-gateway`**.

This used to be a per-service `llm-cloudflared` *user* service inside
`llm-gateway.target`; it was consolidated out. To manage the public tunnel:

```bash
sudo systemctl status cloudflared
journalctl -u cloudflared -f
# add/change a hostname: edit ingress.json in ~stardust/preseen-ai-gateway, then ./sync-ingress.sh
```

## Requirements

- Python 3.12+
- [vLLM](https://github.com/vllm-project/vllm) (any recent version with v1 engine)
- [LiteLLM](https://github.com/BerriAI/litellm) (optional — model_manager works standalone)
- NVIDIA GPU(s) with sufficient VRAM
- `nvidia-smi`, `ss` (iproute2) — used by `monitor.py`

## Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install aiohttp litellm
# vLLM must be installed separately — see https://docs.vllm.ai/en/latest/getting_started/installation.html
```

### 2. Configure GPU slots

**GPU slots are discovered automatically** — no code editing needed for common cases.

By default, model_manager calls `nvidia-smi` at startup to enumerate all available GPUs and assigns:
- Slot 0 → GPU 0 → port 9000
- Slot 1 → GPU 1 → port 9010
- Slot 2 → GPU 2 → port 9020
- …and so on (port gap of 10 between slots)

Override with environment variables if needed:

| Variable | Example | Description |
|---|---|---|
| `GPU_SLOTS` | `0:9000,1:9010` | Explicit `gpu_id:api_port` pairs (overrides all other slot config) |
| `GPU_IDS` | `2,3` | Restrict auto-detection to these GPU indices (skip GPU 0/1 used by desktop) |
| `GPU_PORT_BASE` | `9000` | First slot's API port (default: 9000) |
| `GPU_PORT_GAP` | `10` | Port gap between slots (default: 10; must be > 2 — see port layout above) |

Examples:

```bash
# 4-GPU server, use all GPUs
python3 model_manager.py

# 8-GPU server, reserve GPUs 0-3 for other workloads, use GPUs 4-7
GPU_IDS=4,5,6,7 python3 model_manager.py

# Workstation: GPU 0 reserved for desktop, GPU 1 for models
GPU_IDS=1 python3 model_manager.py

# Fully explicit: GPU 0 on port 9000, GPU 2 on port 9020 (skip GPU 1)
GPU_SLOTS=0:9000,2:9020 python3 model_manager.py
```

Edit `MODEL_CONFIGS` in `model_manager.py` to register your models:

```python
MODEL_CONFIGS: dict[str, tuple[str, str]] = {
    "qwen3.6-35b-a3b-heretic": ("run_qwen36_35b_heretic.sh", "qwen3.6-35b-a3b-heretic"),
    "qwen3.8-27b":             ("run_qwen38_27b.sh",         "qwen3.8-27b"),
}
```

### 3. Write a startup script per model

Each script receives `VLLM_CUDA_DEVICE` and `VLLM_PORT` from model_manager at spawn time. Use them:

```bash
#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=${VLLM_CUDA_DEVICE:-0}

exec vllm serve your-model/name \
  --host 127.0.0.1 \
  --port ${VLLM_PORT:-9002} \
  --served-model-name your-model-name \
  --gpu-memory-utilization 0.93 \
  # ... other vllm flags
```

### 4. Configure LiteLLM (optional)

Edit `config.yaml` — point each model's `api_base` at model_manager (`:8002`):

```yaml
model_list:
  - model_name: your-model-name
    litellm_params:
      model: custom_openai/your-model-name
      api_base: http://127.0.0.1:8002/v1
      api_key: your-vllm-api-key
```

> **Important:** Use the `custom_openai/` provider prefix (not `openai/`). The `openai/` prefix causes LiteLLM to pass Responses API calls through to model_manager unchanged. `custom_openai/` makes LiteLLM handle `/v1/responses` itself — converting to chat/completions, storing history in Postgres, and supporting `previous_response_id` and tool use.

#### Prisma query engine location

LiteLLM stores virtual keys and spend in Postgres through Prisma Client Python, which runs a separate
`query-engine` binary. `prisma generate` writes that binary's absolute path into the installed
`prisma/client.py`, and by default the binary lives under `~/.cache/prisma-python`. If that cache is
wiped, the path in `client.py` points at a missing file and the proxy exits 3 on every start with
`Not connected to the query engine`. The `prisma-query-engine-debian-openssl-3.6.x` path in that error
is only the last lookup fallback; Prisma ships one engine for all of OpenSSL 3.x, named `3.0.x`.

Keep the engine inside LiteLLM's own env instead, and regenerate after every LiteLLM upgrade. LiteLLM
runs from `~/venvs/litellm-<version>` (pinned in `docs/litellm-*-requirements.txt`), the default in
`run_litellm.sh`; the venv uses the interpreter of the `llm-gateway-vllm` conda env, so removing that env
breaks it. On the A100 `gateway.env` points at `/data/derek/venv-litellm-<version>`.

```bash
ENV=~/venvs/litellm-1.108.19
PRISMA_BINARY_CACHE_DIR=$ENV/share/prisma-python PATH=$ENV/bin:$PATH \
  $ENV/bin/prisma generate --schema $ENV/lib/python3.12/site-packages/litellm/proxy/schema.prisma
```

The `llm-litellm` unit sets the same `PRISMA_BINARY_CACHE_DIR`.

#### LiteLLM memory cap and watcher

On 2026-11-01 LiteLLM 1.99.0 grew to 45.8 GB and triggered a global OOM; its normal footprint is about
1.3 GB (1.108.19 in its own venv: 0.8 GB idle, 0.9 GB under a synthetic load). The unit sets `MemoryHigh=3G` (throttle) and
`MemoryMax=4G` (kill and restart only LiteLLM).

`scripts/litellm_mem_watch.sh` runs every minute from the root timer `llm-litellm-mem-watch.timer`
(units in `systemd/system/`). When LiteLLM's `memory.current` reaches 2 GiB it writes, at most once per
10 minutes, to `logs/mem-captures/<time>/`: a `py-spy dump` of the Python stacks (no locals, which hold
request bodies and keys), per-process RSS and `smaps_rollup`, cgroup memory stats, established
connections on :8900, non-idle Postgres queries, and the last 300 log lines. It runs as root because
`kernel.yama.ptrace_scope=1` blocks py-spy on a process the caller did not start.

```bash
sudo install -m 644 systemd/system/llm-litellm-mem-watch.* /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now llm-litellm-mem-watch.timer
```

### 5. Run

```bash
# model_manager alone (listens on :8002)
python3 model_manager.py

# with systemd (system services running as derek)
systemd/install.sh && sudo systemctl start llm-gateway.target

# LiteLLM proxy (reads config.yaml, listens on :8900)
litellm --config config.yaml --port 8900
```

## Qwen3-TTS CustomVoice

The speech endpoint uses `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` through a
dedicated vLLM-Omni environment. It shares the same GPU slots, cold-start,
idle-unload, LiteLLM virtual-key authentication, and public gateway as the chat
models; it does not modify the chat `.venv` or require a LiteLLM upgrade.

Install the pinned runtime on the GPU host:

```bash
python3.12 -m venv .venv-tts
.venv-tts/bin/pip install --upgrade pip
.venv-tts/bin/pip install "vllm-omni==0.26.0" "vllm==0.26.0"
.venv-tts/bin/python -c \
  'import importlib.metadata as m; print("vllm-omni", m.version("vllm-omni")); print("vllm", m.version("vllm"))'
```

### Employees

The employee path through `tts-api.preseen.ai` was retired on 2026-11-28: its tunnel rule, DNS record, Access
application and `llm-tts-access-gateway` are gone, so the `stardust-tts` skill's old endpoint no longer
resolves. Speech for products is served by `ai-services`.

### Server-to-server: LiteLLM virtual key

`llm-api.preseen.ai` still accepts LiteLLM virtual keys, but a key must be
scoped to the TTS model to use this route — the general public key
`public-internet-llm-api-v2` is scoped to the three chat models and cannot
reach it.

```bash
curl --fail-with-body https://llm-api.preseen.ai/v1/audio/speech \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts-1.7b-customvoice",
    "input": "你好，欢迎使用星尘语音服务。",
    "voice": "Vivian",
    "instructions": "温暖、自然、语速稍慢",
    "response_format": "mp3"
  }' \
  --output qwen3-tts.mp3
```

Supported preset voices are `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`, `Eric`,
`Ryan`, `Aiden`, `Ono_Anna`, and `Sohee`. The 1.7B CustomVoice checkpoint
supports instruction-based control of tone, emotion, and pacing. VoiceDesign,
reference-audio cloning, uploaded voices, and user-created speakers are not
enabled. `input` is capped at 3000 characters by default; override with
`QWEN3_TTS_MAX_INPUT_CHARS` on model_manager.

Open WebUI's read-aloud action is configured in `run_open_webui.sh` to use this
same LiteLLM endpoint, its existing scoped UI key, and `Vivian` as the default
voice. The current UI sends its configured voice; use the API when a distinct
`instructions` value is required for each synthesis request.

Speech output is MP3-only. model_manager normalizes an omitted or different
`response_format` to `mp3`, so older clients that still request WAV continue to
work but receive real MP3 bytes. vLLM-Omni performs the MP3 encoding natively,
so no ffmpeg transcode layer is required, and LiteLLM's `audio/mpeg` response
header matches the bytes.

Cold start is ~56s: TTS shares `IDLE_TIMEOUT` (300s) with the chat models, so
five idle minutes unload it. Warm latency is ~0.2s for a short phrase and ~20s
at 2910 characters. Because `/v1/audio/speech` is not streamed, a cold call plus
a long input runs at ~76s against Cloudflare's ~100s non-streaming response
budget; the skill retries once on a 524 rather than the model being pinned warm.

Operational checks:

```bash
curl -sS http://127.0.0.1:8002/admin/status
nvidia-smi
journalctl -u llm-model-manager -u llm-litellm -u llm-open-webui -n 100
```

The status payload includes each chat model's configured vLLM sequence ceiling at
`model_limits.<served-model>.max_num_seqs`. The model manager passes the same value
to the launcher through `VLLM_MAX_NUM_SEQS`; launchers intentionally have no numeric
fallback, so status and the running vLLM process cannot drift between two manually
maintained values.

GPU4's pre-TTS deployment commit is `e922645`. A recoverable rollback keeps the
current branch intact and temporarily runs the services from that detached
commit:

```bash
git switch --detach e922645
sudo systemctl restart llm-model-manager llm-litellm llm-open-webui
```

Return to the deployed branch with `git switch master` and restart the same
units. The dedicated `.venv-tts` and downloaded weights can remain on disk:
without the model registration and launcher they are inert and consume no GPU
memory.

## Environment variables

### Engine key (required)

`ENGINE_API_KEY` in `gateway.env`, generated per host (`openssl rand -hex 32`). The engines take it from their
environment and accept nothing else outside `/health` and `/metrics`: vLLM through
`engine_plugins/require_api_key.py`, SGLang through `engine-api-key.yaml`, which its launch script writes (mode 600).
Only model_manager holds it; callers' `Authorization` headers never reach an engine. After changing it, restart
model_manager, which stops the running engines.

### Gateway key (required)

`GATEWAY_API_KEY` in `gateway.env`, the **same value in both regions** (`openssl rand -hex 32`). The LiteLLM
deployments send it (`config.yaml`, `config.cn.yaml`), including to the peer region, and model_manager answers 401
to any request that uses a model without it, and to the `/admin` slot actions (loopback only; the dashboard asks for
the key). Health, status and model-list GETs stay open. Callers use LiteLLM with
a virtual key; they do not connect to `:8002`. To change it: set it in both files, restart both LiteLLMs and both
model_managers.

The SGLang engine prints its start arguments; `sglang_plugins/friday_redact_keys.py` masks the keys there.

### GPU slot configuration

| Variable | Default | Description |
|---|---|---|
| `GPU_SLOTS` | *(auto)* | Explicit `gpu_id:api_port` pairs, e.g. `0:9000,1:9010` |
| `GPU_IDS` | *(all)* | Comma-separated GPU indices to use, e.g. `1,2,3` |
| `GPU_PORT_BASE` | `9000` | First slot's API port |
| `GPU_PORT_GAP` | `10` | Port gap between slots (must be > 2) |

### Behaviour tuning

| Variable | Default | Description |
|---|---|---|
| `IDLE_TIMEOUT` | `300` | Seconds of inactivity before a slot is unloaded |
| `WAKE_TIMEOUT` | `300` | Max seconds to wait for vLLM to become healthy |
| `HEALTH_POLL`  | `2.0` | Seconds between `/health` polls during startup |
| `LISTEN_PORT`  | `8002` | Port model_manager listens on |
| `PACK_REQUESTS` | `2` | In flight per instance before the next slot gets new requests; `0` spreads them evenly |

## Monitoring

`monitor.py` runs continuously and checks:

- model-manager service health
- Per-slot vLLM API health (`/health`)
- EngineCore process presence (by parent-PID, not fixed port offset)
- **Zombie EngineCore detection** — an EngineCore whose parent died will hold ports and block the next spawn; the monitor flags it and prints the `kill` command
- GPU VRAM usage per slot
- Idle-slot VRAM leaks
- Port audit on all controlled API ports
- Recent events from `model_manager.log`

```bash
python3 monitor.py          # refresh every 30s
python3 monitor.py --once   # one-shot
INTERVAL=60 python3 monitor.py

# background via tmux
tmux new -d -s gateway-monitor 'cd /path/to/llm-gateway && python3 monitor.py'
```

Example output:

```
──────────────────────────────────────────────────────────────────
  LLM Gateway Self-Check  2026-05-18 15:02:07
──────────────────────────────────────────────────────────────────

SERVICE
  model-manager   ✓ running  PID 2600846  uptime 7m 34s

GPU VRAM
  GPU 0  [██████████████████░░] 92%  29,892/32,607 MiB
  GPU 1  [░░░░░░░░░░░░░░░░░░░░]  0%       2/32,607 MiB

SLOTS

  Slot 0  GPU=0  API port:9002
    vLLM API      ✓ HEALTHY  PID 2603148
    EngineCore    ✓ running  PID 2605857  IPC ports: :9004, ...
    VRAM          [██████████████████░░] 92%  29,892/32,607 MiB

  Slot 1  GPU=1  API port:9010
    vLLM API      idle  (port 9010 free)
    EngineCore    idle
    VRAM          [░░░░░░░░░░░░░░░░░░░░]  0%       2/32,607 MiB

ZOMBIE CHECK
  ✓ no zombie EngineCore processes found

ANOMALIES
  ✓ none — system looks healthy
```

## Responses API

The Responses API (`POST /v1/responses`, `previous_response_id`, tool use) is handled entirely by LiteLLM — not model_manager. LiteLLM's `LiteLLMCompletionTransformationHandler`:

1. Looks up prior conversation history from Postgres using `previous_response_id`
2. Converts the Responses API body (including `tools` and `function_call_output`) to a standard chat/completions request
3. Calls model_manager at `/v1/chat/completions` as usual
4. Converts the response back to Responses API format and stores it in Postgres

This requires a Postgres `DATABASE_URL` in the environment. The `custom_openai/` provider prefix (see [Configure LiteLLM](#4-configure-litellm-optional)) is what triggers this path — `openai/` would bypass it.

> **Limitation:** `previous_response_id` (conversation continuity across API calls) is not supported for `custom_openai/` providers in LiteLLM ≤ 1.85.x. The chat-provider bridge ignores it with a debug log. vLLM uses chat/completions natively and has no Responses API session storage. Clients that need multi-turn continuity must send the full conversation history in `messages[]` on each request.

## Tests

Two suites, one per interpreter.  `tests/` covers the gateway (model_manager, hooks, ASR, TTS access)
and runs in the gateway env:

```bash
env -u HF_HUB_CACHE -u TRANSFORMERS_CACHE -u HF_HOME \
  ~/miniforge3/envs/llm-gateway-vllm/bin/python -m unittest discover -s tests -q
```

`tests_vllm/` covers `patches/qwen3_engine_tool_parser.py`, which is installed into the vLLM that
serves the models (vLLM 0.29: `llm-gateway-vllm-029` on GPU4, `/data/derek/venv-vllm029` on the A100),
so it runs with that vLLM's interpreter.  `scripts/install_qwen_parser.sh` runs it before installing:

```bash
VLLM_BIN=~/miniforge3/envs/llm-gateway-vllm-029/bin/vllm scripts/install_qwen_parser.sh
```

## Tested with

- vLLM 0.19.0
- Qwen3.6-35B-A3B-NVFP4 (`compressed-tensors` quantization, 2× RTX 5090)
- Qwen3.6-27B-Text-NVFP4-MTP (speculative decoding with MTP)
- LiteLLM 1.83.x — 1.85.x

## License

MIT
