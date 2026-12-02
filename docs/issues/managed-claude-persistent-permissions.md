# managed claude saved permission rule refresh

claude code 2.1.334's scoped user permission writer accepted a fixture deny rule, but the running sdk's `list_permission_rules` omitted it on both enrolled profiles. the managed permission action applies and verifies session-scoped rules. saved account rule editing remains unqualified.

reproduce with an isolated claude profile and a managed sdk connection. add one named user deny rule with `claude edit-permission-rules --json`, then query the running connection with `list_permission_rules`. see `claude-controls/local-control-native-writes` in the managed-session-parity rehearsal evidence.

close after the chosen user or project write is read back from the exact scope and a managed reader can state when it becomes effective. verify removal and preservation of unrelated rules.

a december 1 retry also called native reload_plugins. the read-only get_settings response showed the exact saved user rule, while list_permission_rules still read the prior live policy. on claude-work2, a fresh sdk process picked up the saved rule, and a second fresh process dropped it after removal. the on-disk sibling rules survived. these effects define a separate next-session control and leave the live saved-rule case open. evidence is in claude-controls/session-features-sdk-red-2 and claude-controls/session-feature-account-probe.

7127cf2 exposes one next-session write for exact saved user Read(...) denies. the authenticated gateway and cli verified add/remove on both profiles against new native processes, preserved sibling rules and kept the draft. see claude-controls/session-feature-saved-rule-public-green. the same-session refresh and other saved rule scopes remain open.
