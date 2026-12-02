# Archive

Superseded material, kept for reference. Nothing here is an active
specification. The live documents in `docs/` are derived from the current
source tree and the current `castor stats` derivation.

| File | Why it is archived |
|---|---|
| `roi-and-telemetry-2026-11-15.md` | Dated snapshot of the Sep 4 - Nov 15, 2026 ledger. Its prompt-cost line billed cached tokens at the full input rate and its "effective prefill" divided all prompt tokens (including cache reads) by client-observed TTFT, so the savings and velocity figures do not reproduce. |
| `assets/stats-2026-11.webp` | Screenshot of the superseded dashboard (fabricated peak-decode row, full-rate prompt pricing). |

The current figures come from `castor stats`, which projects the session
ledgers on disk and only reports engine-reported timings.
