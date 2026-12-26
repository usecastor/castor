# src/engine

## Job

Provide the OpenAI-compatible engine client, lifecycle
(boot/canary/stop), and generic health/slot discovery.

## Files owned

`mod.rs`, `backend.rs`, `lifecycle.rs`, `provider.rs`,
`sanitize.rs`, `tls.rs`.

## Inputs and dependencies

Profile data and caps from `src/config.rs`; lockfiles from
`src/state`. Discovery is pinned in
`map/objects/engine-profile.md`.

## Check

```bash
cargo test --lib engine
```
