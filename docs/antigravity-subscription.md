# antigravity subscription use

checked 2026-12-05. google permits a custom interface to the unmodified runtime, headless cli use, and another harness calling agy as a subagent through its supported interfaces. the individual entitlement belongs to one user. google prohibits extracting its credentials for another runtime, pooling entitlements, and using agy as a raw model proxy for an external agent loop. [google terms §6][terms]

| workload | project routing |
| --- | --- |
| ordinary agy terminal, or an app conversation through stock acp | the enrolled user's included quota with paid credits disabled |
| a bounded investigation delegated by skid, jarvis, or nexus | stock agy receives the whole assignment and a scoped tool grant. agy owns the research loop. each host must qualify its account and grant. |
| generic inference, including app-controlled prompting loops | codex or an explicitly funded api |

## interactive acp adapter

`provider_runtime.agent_runtime.antigravity_acp.open_or_resume` takes an
operator-qualified `AcpLaunch` and an exact native `AcpSelection`. the provider
starts one stock process per owner prompt, resumes by native session id, and
checks the model and thought level choices returned by acp. `probe` runs only
`initialize` in a temporary workspace and home.

enroll the personal profile with `agy acp --login`. the adapter uses the
cached login and returns the native error if it expires. install the binary
and updates under operator control. pin its sha256 and keep its installation read-only for the
isolated process. the qualified profile uses an app-readable nonsecret policy
file containing `agentMode: ""`, `enableTerminalSandbox: true`,
`toolPermission: "request-review"` (or `"strict"`) and `useG1Credits: false`.
when the app cannot traverse the profile, pass `AcpLaunch.settings` as a
read-only view of the same policy. the app should have zero access to the
profile credentials. the existing host isolation must hold the full agent
process tree and close it when the stdio connection ends. [settings schema](https://antigravity.google/schemas/v1/settings.json)

`session/prompt` writes once and returns the correlated acp `stopReason` after
all preceding updates have been delivered. `on_prompt_written` signals a local
stdio write only. lost transport leaves the caller to check its receipts. the
caller owns the mcp server, per-turn tool grants and the lifetime of the live
permission request. [prompt lifecycle](https://agentclientprotocol.com/protocol/v1/prompt-turn)

## existing gemini api calls

jarvis's `agy_neon` uses a `GeminiAPIEndpoint` with a credential for its paid gateway. nexus's carbon and neon selections also use metered gemini api billing. [jarvis sdk adapter](../src/provider_runtime/agent_runtime/antigravity_sdk.py) · [nexus billing disclosure][nexus]

check the selected cloud billing account for available developer credits. [credit and redemption rules](https://developers.google.com/profile/help/benefits)

[terms]: https://antigravity.google/terms
[nexus]: https://github.com/NielsdaWheelz/nexus-web/blob/8b2b818d3972bb441fa687525fcf923e43b37b8e/python/nexus/services/generation/catalog.py#L556
