# t3 historical fork admission

t3 v0.1.13 supports a normal fork at a selected run through `thread.fork` with `sourcePoint: {type: "run", runId}`. skid's existing side-chat claim binds the selected source thread and environment. its provider birth always selects the latest stable point.

a typed action that only creates a historical t3 child would leave no worker birth binding for skid to open. a generic resume refuses a t3 thread without that binding. the existing latest-stable fork remains usable.

extend the existing side-chat claim and worker birth binding with the selected t3 run. pass when both callers can fork an earlier completed run after a later run exists, observe the exact ready child and inherited cutoff, and open it without another fork or changes to the source draft.
