# t3 live goal clear settlement

a codex goal clear through t3 v0.1.13 sometimes stayed claimed past the 30-second observation window while the disposable goal's model endpoint returned immediately. live clear succeeded against a held model turn, and a later immediate-response run also succeeded. the stalled runs produced no confirming effect receipt in time.

reproduce by starting a goal that keeps requesting turns against a fast local fixture, then inspect and clear while continuation is between turns. keep the original action id and capture the exact queued run and provider goal state on a timeout. close when the ordinary release path reliably clears the native goal across the handoff between turns, or exposes a terminal upstream failure.
