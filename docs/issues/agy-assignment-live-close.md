# agy assignment root-to-final proof awaits the first gateway assignment

**problem.** `provider-runtime-agy-assignment` is qualified only after the fact, on
nine stage0 conversations. no skid gateway assignment has called it from a live
`Stop`. nobody has seen whether `executor_metadata` records the terminal step and
close by the time that hook fires. three specimens predate recording the hook's
`lastUserInput` digest, so their close binding was reconstructed.

**impact.** a late flush answers `pending/close_not_flushed`. if a new turn starts
first, the answer becomes `unknown` and the result is lost. it never produces a
wrong `completed`.

**out of scope.** background continuation, system messages inside the execution,
and step kinds other than input, planner and run_command answer `unknown`.

**resolved when.** the first gateway assignment reconciles right after its recorded
`Stop` and returns `completed` with a byte-identical, sealed and reopened final.
evidence goes in the campaign's `archive/assignment` directory. the reviewed tests
were retained at `archive/assignment/retained-tests/` (from `3c8b3be`).
