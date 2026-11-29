# antigravity subscription use

checked 2026-11-29 for personal google ai pro and ultra accounts. who drives the session determines whether jarvis, nexus, or skid can use the subscription.

| workflow | google's supported billing path |
| --- | --- |
| you type into jarvis or nexus. the app runs the official local `agy acp`, shows permission requests, and offers tools through mcp. agy owns sign-in, conversation history, and tool execution. | personal google sign-in (`oauth-personal`). the session spends the same quota as the agy cli. [notes-app clarification][notes] |
| you open agy in a skid pane and type the assignment yourself. agy briefs its own native subagents or runs `/swarm`. | subscription quota on one account. google explicitly covers terminal multiplexers such as tmux. this applies to skid when it forwards your own input. [multiplexer guidance][tmux] · [native parallel agents][parallel] |
| codex, claude, or jarvis sends an assignment to agy through `skid send`, acp, or a headless command. | use a gemini api key or eligible google cloud credentials. approving each assignment yourself still counts as external delegation. [delegation ruling][delegation] |
| nexus generates a summary on import, or jarvis wakes on its own schedule and sends a prompt. | use api billing for the google work. google addressed both cases for a single-user study app. [study-app clarification][study] |

google supports direct `agy -p` scripts and ci. wrapping it as an app's inference backend, forwarding its oauth token to a proxy, or rotating accounts to combine quotas can trigger suspension. [antigravity faq][faq]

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

eligible api charges can draw on developer credits claimed against the project's cloud billing account. at the review date the monthly grants were $10 for pro, $40 for ultra 5x, and $100 for ultra 20x. prepay accounts need a positive prepaid balance to draw on those credits. [credit and redemption rules][credits] · [prepay rules][prepay]

## gmail and calendar risk

section 6 names suspension or termination of antigravity or gemini cli access. a product-specific suspension can leave gmail and calendar accessible. google's general terms also allow account-wide action for material or repeated breaches. google gives advance notice when reasonably possible. public appeal reports provide no reliable ban rate for supported use. [antigravity terms][terms] · [google account terms][account-terms] · [reported suspension and appeal guidance][appeal]

one option for someone whose primary account holds critical mail and calendars is to subscribe on a dedicated development account and use that single identity for agy. google permits separate work and personal accounts and prohibits using multiple accounts to bypass its policies. [account policy][accounts]

[notes]: https://github.com/google-antigravity/antigravity-cli/issues/1505
[tmux]: https://discuss.ai.google.dev/t/clarification-on-antigravity-tos-using-agy-as-orchestrator-and-running-interactive-agy-inside-a-terminal-multiplexer-e-g-orca-tmux/202874
[parallel]: https://discuss.ai.google.dev/t/tos-clarification-parallel-antigravity-acp-sessions-across-multiple-paid-ai-pro-accounts-in-t3-code/200536/2
[delegation]: https://discuss.ai.google.dev/t/tos-clarification-is-human-supervised-codex-to-antigravity-acp-delegation-permitted/200697/2
[study]: https://discuss.ai.google.dev/t/personal-study-app-using-agy-acp-with-a-google-ai-subscription-permitted-uses/202796
[faq]: https://antigravity.google/docs/faq
[nexus]: https://github.com/NielsdaWheelz/nexus-web/blob/8b2b818d3972bb441fa687525fcf923e43b37b8e/python/nexus/services/generation/catalog.py#L556
[credits]: https://developers.google.com/profile/help/benefits
[prepay]: https://developers.google.com/profile/help/faq
[terms]: https://antigravity.google/terms
[account-terms]: https://policies.google.com/terms?hl=en-US
[appeal]: https://discuss.ai.google.dev/t/appeal-request-antigravity-cli-403-service-disabled-for-violation-of-terms-of-service/201799
[accounts]: https://support.google.com/accounts/answer/40695?hl=en
