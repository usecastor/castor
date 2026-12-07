//! SSRF guard regression test: the loopback opt-in (`allow_loopback_for_tests`)
//! is a test-support seam gated on `cfg(test)` / the explicit
//! `castor-test-support` feature. With the seam active, a *default* client
//! (no opt-in) still refuses loopback targets before any request is sent; the
//! `cfg(test)` unit test `fetch_docs_loopback_escape_hatch_is_opt_in` in
//! `src/tools/web.rs` covers the same property from inside the crate, and
//! this file pins it from the external-integration surface so consumers get a
//! typed `BlockedHost` error rather than a silent reach-through.

#[tokio::test]
async fn default_client_blocks_loopback() {
    use castor::tools::web::{WebClient, WebError};

    let c = WebClient::new();
    let err = c
        .fetch_docs("http://127.0.0.1:9/never-sent", None)
        .await
        .unwrap_err();
    assert!(
        matches!(err, WebError::BlockedHost { .. }),
        "loopback must be blocked by default, got {err:?}"
    );
}
