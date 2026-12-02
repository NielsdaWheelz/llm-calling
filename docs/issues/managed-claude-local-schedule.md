# managed claude session-local scheduling

claude code 2.1.334 schedules local fixed-interval work through /loop and its /proactive alias. isolated claude-work runs observed exact cron handles, native tool results and an automatic reply. stop_task acknowledged the exact cron handle, then native CronList still showed it. the native CronDelete path is model-routed. the stream rejected named cron create, list and delete requests.

reproduce with the pinned cli and sdk 0.2.130. run /loop 5m with an isolated fixture prompt, read the exact timer from the CronCreate result, submit stop_task with that id, and compare a native list. see claude-controls/session-feature-cron-exact-cancel-2. the scripted fixture chat used CronDelete for teardown. hosted /schedule is under the owner's cloud waiver.

close after the managed session can bind a native timer, observe its firing, cancel that exact timer under native policy, and reconcile takeover with the provider's saved state. a command acknowledgement with the timer still present leaves the effect open.

after the work2 reset, its 5m fixture gave the same exact counterexample. CronCreate returned the native timer, stop_task acknowledged it and CronList still reported it. see `claude-controls/session-feature-work2-cron`.

the `claude.schedule.cancel` action names the native timer id and takes no arguments. skid and jarvis use the same action. claude executes one visible native turn. the sdk's pre-tool hook limits that turn to one `CronDelete` for the selected id, subject to the existing native permissions. cancellation verifies the native tool result. the enrolled work and work2 fixtures checked the surviving sibling in native `CronList` and reused the exact cancellation receipt on replay. the `claude-controls/recap-cancel-followup` evidence covers the explicit action. exact automatic firing attribution and takeover remain separate.

## idle escape

on pinned claude-work2, one escape on an empty composer cancelled a pending self-paced wakeup. the terminal displayed `Pending wakeup cancelled`. the exact fixed-interval timer kept running and recorded its native fire id. the cancelled wakeup did not fire over the following 68 seconds. this matches the provider's documented distinction between the two loop modes. [provider scheduler reference](https://code.claude.com/docs/en/scheduled-tasks#stop-a-loop)

the authenticated managed cli refused raw escape with `ManagedSessionProtocolMismatch`. both corresponding loops fired and the editor remained unchanged. a separate stdio test acknowledged `interrupt` and the self-paced wakeup still fired. an ordinary visible request can reach `ScheduleWakeup(stop: true)` and verify one cancellation. fixed timers use explicit `CronDelete`. locally retained evidence is under `claude-controls/auto-recap-escape-current` and `claude-controls/native-scheduler-exact-wake-interrupt`.

the owner waived idle escape cancellation. an explicit request can spend a turn to stop the next self-paced wake. fixed timers keep their own controls. the reference product now governs agent session behavior.
