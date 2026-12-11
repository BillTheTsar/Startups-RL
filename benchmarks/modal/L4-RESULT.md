# L4 trial result, 9 December 2026

**Input upload timed out after 75 seconds. Training never started.** Wren's accepted fingerprint matched on recheck. The single-use directory was absent before invocation, and exactly one launch used the $3 gross reservation with $0 prior trial usage. The input transfer may have been partial. It never reached the remote SHA-256 verification or unpacking step. No second attempt was made.

| Stage | Evidence |
| --- | --- |
| Client launch | Reservation recorded at 21:25:49.269 UTC. The preflight had already started. |
| Account check | At 21:25:51 UTC the client confirmed the workspace and recorded $3.32304642 month-to-date metered usage. |
| App allocated | `ap-EfQ0fJBrwaRAhI7JbC4mhY` in `nagi-ovo/main`, receipt at 21:25:52.338 UTC. |
| Sandbox allocated | `sb-trVD7lxEmnYaVwvVjThPHP` at 21:26:36.625 UTC, 47.36 seconds after reservation. Exactly one container, `ta-01M9EB6Z08RFJMB79GNA5Q67ES`, appeared in the App inventory. |
| Runtime startup | Installation of the pinned wheels, the Python 3.13.18 / NumPy 2.5.4 / Torch 2.14.1+cu130 / single-L4 checks, and the outbound-network block all succeeded before the private upload. The failure path did not persist an individual duration for these steps. |
| Input transfer | The 161,675,011-byte ZIP hit the 75-second deadline in `Sandbox.filesystem.copy_from_local`. Byte count received and precise transfer throughput are unknown. |
| Training, evaluation, checkpoint, retrieval | Worker invocation was downstream of upload verification. It was never reached. No trial games, optimizer updates, GPU samples or output checkpoint were produced. |
| Termination | Local terminal receipt at 21:29:44.765 UTC, 235.50 seconds after reservation and 188.14 seconds after sandbox receipt. Modal reported the App stopped at 21:29:45 UTC. The cleanup CLI returned nonzero because the App was already stopped. Independent provider lookup confirmed sandbox return code 137 and zero live sandboxes for this App. |

**Gross usage attributed to the App** was **$0.05152314** in the hourly report queried at 21:30 UTC, including $0.03741106 L4, $0.01039276 CPU, $0.00327055 memory and $0.00044876 network egress. Resource amounts are rounded individually. This is the available App-level figure for the open reporting hour. Any later billing adjustments would need reconciliation against the object IDs. Monthly workspace usage is excluded from this calculation.

The Windows control completed 400 settled games, 12,316 optimizer updates, 49,344 simulated training actions and 1,000 evaluation attempts in the selected segment, with zero caps. This L4 attempt produced no corresponding work or utilization measurements. The laptop's 138.747-second segment also lacks matched retrieval timing. There is no valid speedup, physical VRAM-share result, GPU-busy estimate or migration qualification from this attempt.

[Accepted manifest](l4-preflight.json) · [Reservation](private/l4-control-01/attempt/reservation.json) · [Before-metered receipt](private/l4-control-01/attempt/billing-before.json) · [Termination receipt](private/l4-control-01/attempt/terminated.json) · [Provider verification and itemized usage](private/l4-control-01/attempt/provider-status.json)
