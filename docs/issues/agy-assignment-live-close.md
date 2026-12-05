# agy assignment close is unproven live

**problem.** `provider-runtime-agy-assignment` is qualified on the nine stage0
conversations after the fact, not inside a live skid `Stop` hook. stage0 observed
the transcript tail at the hook. nobody has observed whether
`executor_metadata` already records the terminal step and close state at that
moment. three of the nine specimens predate recording the hook's `lastUserInput`
digest, so their close binding was reconstructed from their single input.

**impact.** a store that flushes late returns `pending/close_not_flushed`. if a
human or queued turn then starts first, the result becomes `unknown`, and an
otherwise exact answer goes undelivered. this never produces a wrong `completed`.

**out of scope until qualified.** background continuation, meaning a new execution
started by a `SYSTEM_MESSAGE` from a task the root launched, is `unknown`. stage0
linked sender and task ids on two specimens only.

**resolved when.** skid's journey calls the reconciler from or right after a
recorded `Stop` on a fresh assignment and gets `completed` on the first call or
after a bounded `close_not_flushed` retry. the byte-identical final must be sealed
and reopened. record that receipt in the campaign evidence.
