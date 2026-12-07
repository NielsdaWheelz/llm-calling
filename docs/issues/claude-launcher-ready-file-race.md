# claude launcher test reads its ready file before it is written

**problem.** `tests/test_agent_claude_sdk.py::test_the_launcher_turns_the_sdk_child_into_a_group_this_runtime_can_reap`
waits for `ready.exists()` and then parses three integers. the launcher can create
the file before it writes them. the parse then sees an empty file:
`ValueError: not enough values to unpack (expected 3, got 0)`.

**evidence.** it failed once in the full suite of a detached package check on macbook,
2026-12-05, at `67b72c41`. that rehearsal is in the agy campaign's
`archive/file-assignment/final-package/pytest.txt`. it passed six of six in isolation,
and in the earlier full run at `34e50897`. neither change touched the launcher or the
test.

**resolved when.** the launcher writes the ready file atomically, through a temporary
file and rename, or the test waits for complete content. after that the full suite
passes repeatedly under load.
