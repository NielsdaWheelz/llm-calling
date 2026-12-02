# codex nonblocking question timeout

codex 0.171.0 can ask a nonblocking question when the optional `default_mode_request_user_input` feature is enabled. the three enrolled home defaults disabled that feature. a trusted project can give a loaded thread different settings. skid shows the native question, allowed answers and a manual skip, and identifies the unverified automatic timeout.

the native terminal grants the foreground request 60 seconds without an indicator, then shows a 60-second countdown. any key or paste in that request cancels its timer for all sibling questions. an untouched request returns an empty answers map. a manual skip returns the question id with an empty list. the next foreground request starts its own clock. plan and approval questions block. [native timing](https://github.com/openai/codex/blob/rust-v0.171.0/codex-rs/tui/src/bottom_pane/request_user_input/mod.rs#L249-L289) · [native expiry](https://github.com/openai/codex/blob/rust-v0.171.0/codex-rs/tui/src/bottom_pane/request_user_input/mod.rs#L917-L938)

close when an enrolled opt-in profile merits this behavior and native comparison verifies foreground expiry, snoozing across views and sibling questions, distinct manual skip, and zero automatic responses for blocking requests.
