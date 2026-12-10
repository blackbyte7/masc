# Security Policy

## Supported versions

Security fixes go to the latest release on `master`.

## Reporting a vulnerability

Please report vulnerabilities **privately** through
[GitHub Security Advisories](https://github.com/blackbyte7/masc/security/advisories/new).
Do not open a public issue. Include:

- a description of the issue and its impact,
- steps or a proof of concept to reproduce it,
- the affected version / commit and deployment mode (Docker, native, MCP).

You should get an acknowledgement within 7 days. Once a fix is available, the issue will be disclosed in
coordination with you.

## Deployment hardening checklist

MASC spends LLM provider credits on the server's behalf. Before exposing it beyond `localhost`:

- **Set `MASC_API_KEY`.** Without it, the API and the Gradio Studio are unauthenticated, and the server logs a warning at startup.
- **Change `POSTGRES_PASSWORD`** from the Compose default, and keep PostgreSQL bound to `127.0.0.1`.
- **Restrict `CORS_ORIGINS`** to your front-end origins instead of `*`.
- **Proxy headers:** set `TRUST_PROXY_HEADERS=true` only when a reverse proxy you control overwrites `X-Forwarded-For`. Otherwise clients can spoof their IP to evade rate limiting.
- **Custom endpoints:** keep `ALLOW_CUSTOM_BASE_URLS=false` and list trusted endpoints in `ALLOWED_BASE_URLS`. Even when custom URLs are allowed, link-local and cloud-metadata addresses stay blocked. A custom `base_url` always requires an explicit per-request API key, so the server's environment keys never leave the process.
- **Terminate TLS** at a reverse proxy, because MASC itself serves plain HTTP.

## How credentials are handled

- Per-request API keys are **never written to the checkpointer** (PostgreSQL or in-memory). Before a run starts, they are swapped for opaque references. The real keys live only in a bounded in-process vault, scoped to the workflow's thread.
- Keys are stripped from every API/SSE response and from thread-state inspection.
- If the process restarts while a Human-in-the-Loop run is paused, the run resumes using the server's environment credentials. User-supplied keys are never persisted for later use.
