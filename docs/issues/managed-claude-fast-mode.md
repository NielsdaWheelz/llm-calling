# managed claude effective fast mode

the native sdk initially reports sdk_opt_in_required for both enrolled profiles. its /fast on command did not enable fast on the stock connection. applying the native fastMode flag put claude-work into on in a subsequent zero-turn result. the work2 result stayed off with extra_usage_disabled while get_settings could still return the requested flag as true. get_status lacks a fast mode row.

reproduce on claude code 2.1.334 and sdk 0.2.130 with an isolated enrolled profile. apply fastMode, then compare get_settings with the next native result. see claude-controls/session-feature-account-probe and claude-controls/session-feature-readback-probe.

close after the fast control's receipt distinguishes actual speed from the requested setting, respects native account refusal, and observes the effect without a surrogate command in the conversation.
