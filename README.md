# provider-runtime

Async Python library (`>=3.12`): one standardized contract calling five LLM
providers — OpenAI, Anthropic, Gemini, xAI (Grok), DeepSeek — plus
subscription agent backends (Claude Code, Codex, Antigravity ACP).
Wire handling is rented from three official SDK packages (`openai`,
`anthropic`, `google-genai`) behind four owned protocol engines; the contract,
error taxonomy, model registry, retry policy, agent security kernel, and
observability are owned here.

The package ships three execution contracts:

- `provider_runtime.ProviderRuntime` turns a typed `GenerateIntent` into one
  terminal `CallOutcome` (or one sequenced event stream), dispatched through a
  pinned registry row.
- `provider_runtime.agent_runtime.AgentRuntime` controls one explicitly chosen
  local agent session — shared Codex App Server client or Claude Agent SDK —
  and exposes normalized events plus one terminal result.
- `provider_runtime.agent_runtime.antigravity_acp.open_or_resume` runs one
  interactive owner prompt in a stock Antigravity CLI process and observes its
  ACP stop reason. The caller handles app effects, permissions and recovery.

Callers own prompts, credential resolution, durable history, budgets, and
orchestration. There is no fallback between providers, models, backends, or
transports, no dynamic control plane, no response cache, no JSON repair, and
no sampling knobs. Defects raise; expected failures are values carrying full
metadata.

## Facade

```python
from provider_runtime import Credentials, ProviderRuntime, estimate_cost

rt = ProviderRuntime(credentials=Credentials(openai="...", anthropic="..."))

# the 95% call site:
out = await rt.chat("anthropic:claude-fable-5-2", system=SYS, user=question, reasoning="adaptive/high")

out = await rt.generate(intent)                 # CallOutcome
async for event in rt.stream(intent):           # RuntimeStreamEvent(seq, event)
    ...
reply = await rt.json_out(Invoice, intent)      # StructuredReply[Invoice] | Refused | ... | Failed
vectors = await rt.embed(call, credential=cred) # EmbeddingResponse (OpenAI-only port)
cost = estimate_cost(out.meta)                  # Presence[CostEstimate]
```

Credentials are values on the runtime — **the provider lane reads zero
environment variables**. Every terminal outcome, success or failure, carries a
`CallMeta`: provider, model, request id, normalized `TokenUsage` (cache read
and write included), the full attempt trace, billability, the exact native
reasoning value sent, and the registry revision.

`endpoint_overrides` maps provider names to canonical https origins for generation
and openai embedding calls. `provider_runtime.endpoints.normalize_endpoint_overrides`
validates and freezes that map without loading transports or sdks; `None` preserves
provider defaults. overrides retain each adapter's api path, including openai's
`/v1`. custom ca trust belongs to the injected `http_client`, configured with
`httpx.AsyncClient(verify=ssl_context)`.

Multi-turn: use `ContinueGeneration` with the outcome's opaque
`ContinuationArtifact` and the corresponding tool results. Use
`provider_runtime.continuation.encode_continuation` / `decode_continuation`
when crossing a persistence boundary; the bounded canonical codec binds bytes
to the exact target and provider codec. The
artifact carries native reasoning state (encrypted reasoning items, thinking
signatures, `thoughtSignature`, `reasoning_content`, ordered
provider-owned reasoning details) and is replayed verbatim, never parsed, only to the
identical target — anything else raises `InvalidRequest`. DeepSeek
thinking-mode tool turns replay `reasoning_content`; default-auto tool turns
omit `tool_choice`, using the provider's documented default selection. A
nondefault tool choice is rejected before dispatch because the provider does
not support it in thinking mode.

`json_out` derives a strict JSON schema from a pydantic model: native strict
output on openai/anthropic/gemini/xai, JSON mode plus validation on
deepseek. A validation miss returns
`Failed(InvalidStructuredOutput)` with full `CallMeta` — no repair, no retry.

### Portable tools

Install `provider-runtime[llm-tools]` for the optional portable-tool adapter.
For each model request, pass its frozen plan and persisted revealed-target set
in `ToolPublication`, call `provider_runtime.tool_adapter.lower_tools`, then
use the returned request-scoped object's `decode_tool_call` for every provider
tool call. Canonical dotted ids remain application identity;
double-underscore aliases exist only on that provider request. Native and
Discoverable plans publish tools; HostTable plans never do. Where an engine
observes raw arguments, its ingress owns non-UTF-8 and transport-size rejection
before constructing a `ToolCall`; an SDK that exposes only parsed JSON cannot
attest raw transport bytes. The adapter separately enforces valid bounded JSON
and the selected grant's canonical `ParsedJson` input-byte ceiling.

For Codex MCP, pass the same frozen plan to
`provider_runtime.agent_runtime.tool_projection.lower_mcp_tools(`
`McpToolPublication(...))`. The returned server configuration publishes the
same request-local aliases and its `observe` method narrows SDK MCP events back
to canonical tool ids. The optional projection module is not re-exported from
the dependency-light `agent_runtime` package. Neither adapter chooses tools
from a product operation name.

## Architecture

```
types.py       the contract: frozen value vocabulary (intents, outcomes,
               stream events, usage, failures, CallMeta)
errors.py      RuntimeDefect hierarchy + provider-text redaction; defects
               raise, they are never a returned value
endpoints.py   import-light HTTPS-origin validation shared with host configuration
registry.py    private capability rows/resolution; public api_model_catalog()
continuation.py bounded canonical provider-continuation codec
retry.py       single retry owner: DEFAULT_RETRY + the attempt iterator
otel.py        one span per facade call over opentelemetry-api only
prices.py      estimate_cost(meta) over the dated official-provider rate snapshot
runtime.py     ProviderRuntime: dispatch, intent gates, retry loop, stream
               envelope, cancellation, json_out/chat sugar
engines/       the four protocol adapters (Engine protocol; one attempt each)
embeddings.py  OpenAI-only embedding port on the openai SDK
testing.py     FakeEngine + ScriptedRuntime test doubles
tool_adapter.py request-scoped llm-tools lowering and canonical name decode
agent_runtime/ agent lane: authenticated model catalog, tagged session requests,
               MCP projection, security kernel, shared Codex App Server control,
               and the Claude SDK adapter
```

| Engine | SDK | Serves |
|---|---|---|
| `openai_responses` | `openai` | OpenAI proper (native Responses API) |
| `openai_chat` | `openai` (compatibility client) | DeepSeek, xAI |
| `anthropic_messages` | `anthropic` | Anthropic |
| `gemini_generate` | `google-genai` | Gemini |

SDK types never cross the contract boundary, and SDK imports are confined to
`engines/` (plus `embeddings.py`) by a negative gate. Engines make exactly one
attempt and classify errors against the shared taxonomy; the runtime owns
retries, sequence numbering, spans, and attempt-trace accumulation.
The runtime loads only the selected provider's SDK at dispatch. Embedding calls
load the OpenAI port without loading generation engines. Each provider's first
call pays its SDK import cost; importing or constructing the runtime does not.

## Provider catalog and pinning

`provider_runtime.registry.api_model_catalog()` is the sole public catalog
oracle. It returns an immutable, ordered `ApiModelCatalog` containing exact
dispatch, capacity, modality, tool, streaming, structured-output, reasoning,
default, lifecycle, publication membership (`offered`), continuation-codec,
revision, and row-fingerprint facts.
The hand-curated rows and their resolution functions are private runtime
owners; consumers select and compare only public catalog facts. Rows are
verified against provider docs, never a place to remember guesses. Any row
change bumps the catalog's `registry_revision`, which is also stamped into
every `CallMeta` and flows into the consumer's ledger.

api contract v5 includes required `offered` in each row fingerprint. only
published rows resolve for execution; credentials do not decide membership.
Model and
reasoning keys are exact catalog facts; unsupported keys fail before dispatch.
`continuation.pending_tool_calls` exposes the owned pending-call seam without
consumers interpreting native continuation payloads.

## Retry, observability, cost

**Retry** has one owner (`retry.py`): at most 3 attempts, jittered exponential
backoff, provider `retry-after` honored up to 60s, one wall-clock deadline per
call. Every SDK client runs with `max_retries=0`. Only exact transient causes
retry (rate limit, timeout, unavailability, transport failure); streams retry
only before any semantic event reached the consumer, and exhaustion folds into
`Failed(TransientExhausted)` with the full attempt trace on `CallMeta`.

**Observability** depends on `opentelemetry-api` only and is a true no-op
without a configured tracer: one span per facade call, `gen_ai.*` attributes
from a pinned semconv version, custom attributes under `provider_runtime.*`
(attempt count, billability, registry revision). Never on a span: message
content, continuation payloads, credentials.

**Cost** is a derived `CostEstimate` (usd micros, source, as-of date) computed
on demand by `estimate_cost(meta)` over a vendored snapshot of
dated official-provider rates — indicative, never authoritative, never stored
on `CallMeta`. The snapshot records its sources; the library never fetches.

## Agent lane

Exactly two routes ship: `(codex, sdk)` and `(claude, sdk)`. The core package
declares `websockets`; the host separately installs Codex and supervises its
shared service. contained sessions require the exact qualified 0.171.0 binary
and startup catalog. protocol validation, subscription auth, and containment
remain fail-closed. installing a newer version does not certify its behavior.
The Codex route retains the `sdk` name and owns the documented
Unix or authenticated WebSocket App Server client; Claude remains on its official
SDK. This package
owns the authorization model — a retained security kernel with restrictive permission
defaults, narrowing-only policy changes, unsafe-action confirmation for
model-initiated shell/filesystem/network/MCP actions, and bounded, recursively
redacted native events. Sessions require an already-enrolled subscription
account; API-key session credentials are rejected, and quota exhaustion ends
the turn with an `AgentQuotaExhausted` terminal — the lane never overflows
onto API rates. `AgentTerminal.usage` is always local to that invocation and
never replays cumulative native-session history. `AgentTerminal.final_text` is
the provider-selected assistant response, not concatenated assistant traffic;
Codex follows the App Server's last-final-answer/last-unknown rule, while
commentary remains observable but is never executable structured output. Child
environments are runtime-owned and scrubbed. Under
`CodexNativeOptions(builtin_tools="disabled")`, every known native authority
event is first-class and poisons the turn; unknown protocol messages fail closed.
contained codex requires the qualified dedicated host's startup catalog policy;
per-thread tool declarations alone do not establish containment.
The full
living contract is [docs/agent-runtime.md](docs/agent-runtime.md).

for jarvis, nexus, and skid, see [antigravity subscription use and account risk](docs/antigravity-subscription.md).

Codex selection is catalog-bound: query
`AgentRuntime.model_catalog(backend="codex", transport="sdk", auth=auth)`, then submit a
`CodexCatalogSessionRequest` with the exact model key, reasoning key,
definition revision, and row fingerprint. The runtime re-reads and validates
those facts before opening a session and never accepts a free-form Codex model.
Claude uses the separate `ClaudeNativeSessionRequest` arm and reports model
catalog discovery as `UnsupportedCapability`.

prepared codex turns use `prepare_turn` → host arm → `submit`, with explicit
non-submission, accepted, or uncertain evidence. native callbacks, steering,
interrupt, reader-latched terminals, per-handle cleanup, and the canonical
terminal codec share that engine. `prepare_turn` retains only active protocol
state, latest usage, eligible final text, and bounded pending requests;
completed callback, input, and message identities belong to durable host journals.
the provider checks exact live callback identity but does not retain completed
inert item ids to detect their later reuse. hosts must record repeated progress
and reject changed completed callback proposals.

`prepare_observed_turn` has the same arguments and evidence contract, rejects
declared callbacks before submission, and retains bounded whole-turn event/text
and completed-item validation. its turn deadline is the lesser of
`AgentRuntimeConfig.max_turn_seconds` and any explicit request timeout.
`stream_turn` selects that observational behavior.
both preparation methods share one engine; native turns have no cumulative
transcript quota. see
[docs/provider-native-turns.md](docs/provider-native-turns.md) and
[docs/native-agent-evidence.md](docs/native-agent-evidence.md).

`agent_runtime.codex_host` adds the explicit host-control boundary for consumers
whose supervisor can retire a whole native incarnation. resolve a
`CodexHostUnix` or `CodexHostNetwork` configuration once, bind the returned
`CodexHostTarget` with the fresh native thread, and use only its returned endpoint.
`resolve_codex_host(config, target)` and `retire_codex_host(config, target)` never
substitute a replacement incarnation or replay a prompt. the supervisor owns
retirement proof; the consumer owns job/effect fencing and recovery policy. see
[the host contract](docs/provider-native-turns.md#host-incarnation-control).

## Existing terminal agents

`provider-runtime-control` provides one bounded JSON request/reply for
`inspect`, `read`, `send`, `interrupt`, and `stop` on existing Codex/Claude
sessions. it is a command, not a daemon; it never owns the shared server or
copies history. callers select the profile environment before starting it.
Codex uses the existing observe-only control client; Claude uses its native
agent listing/stop commands and the optional SDK saved-message reader.

this boundary is separate from isolated cognition: terminal agents retain the
host user's existing authority. the host owns tmux discovery, process identity,
terminal fallback, and final terminal closure. read coverage and uncertain
writes are explicit; absent expected Codex turn identity never selects a newer
turn for cancellation. installation must use the committed dependency lock
with the `claude-sdk` extra. Claude's public reader loads the saved file before
slicing; bounded output does not imply bounded transcript memory.

## account quota subprocess

`python -m provider_runtime.agent_runtime.quota_cli` reads one bounded closed
stdin document, `{profileKey,endpoint}`, from an already-running codex account
socket. it reuses observe-only quota transport and emits `{ok,result}` or
`{ok:false,error:{code}}`. it never starts a provider, loads a thread, reads
history, writes input or answers approvals. no optional claude SDK is required.
this narrow consumer boundary leaves the independent public conversation and
archive APIs above intact.

## Development

```bash
uv sync --all-extras --all-groups
uv run pytest              # deterministic suite; no network (live_provider deselected)
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

Codex App Server transport is a core dependency. Claude is available through
the optional `--extra claude-sdk`; selecting it without that extra raises the
typed `SdkUnavailable`.

Application tests use `FakeEngine` / `ScriptedRuntime` from
`provider_runtime.testing` (and the doubles in
`provider_runtime.agent_runtime.testing`): the runtime interface with scripted
outcomes, no network, no SDK clients, no credential flows.

### Live matrix (paid, evidence-recorded, never CI)

The live matrix is the acceptance gate the deterministic suite cannot be: per
registry row it probes chat, streaming, a tool round trip, `json_out`, and a
continuation replay against the real providers, and writes one evidence file
per run into `tests/live/evidence/`. It never runs in CI. Since the owner waiver, 2026-10-13,
no paid live run gates any merge or Nexus pin bump: deterministic checks and
controlled proofs (fake models, the stock binary) qualify a change, and its PR
says which paid runs were not made.

```bash
LLM_RUNTIME_LIVE=1 OPENAI_API_KEY=... ANTHROPIC_API_KEY=... GEMINI_API_KEY=... \
DEEPSEEK_API_KEY=... XAI_API_KEY=... \
uv run pytest -m live_provider tests/live/test_provider_matrix.py
```

The `LLM_RUNTIME_LIVE*` variables are read by the opt-in live matrices only,
never by the package. A missing provider key skips that provider's rows with a
recorded reason; the release run is unfiltered with all five keys set. The
agent lane has its own matrix (`tests/live/test_agent_matrix.py`) with the
same opt-in flag and evidence conventions. Its dedicated paid Terra containment
probe is `tests/live/test_codex_containment.py` and requires an explicit
test-owned Codex endpoint. Shared worker/TUI control has its own separately
approved live qualification. The owner waiver, 2026-10-13 covers every paid run in this
section: the provider matrix, the agent matrix, the containment probe and the
shared worker/TUI qualification.

The spec for the current architecture is
[docs/pivot-spec.md](docs/pivot-spec.md); the engineering rules the code is
held to live in [docs/rules/](docs/rules/).
