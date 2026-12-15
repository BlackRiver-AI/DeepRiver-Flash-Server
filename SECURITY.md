# Security policy

## Supported versions

| Version | Status |
| --- | --- |
| 0.2.x | Current development line; security fixes are applied here |
| 0.1.x | Unsupported; the `v0.1-baseline` tag is kept for reproducibility only |
| Earlier | Unsupported |

Only the current line receives security fixes. There is no long-term support
commitment and no guaranteed response time.

## Reporting a vulnerability

Report suspected vulnerabilities privately through GitHub's private
vulnerability reporting for this repository: open the **Security** tab and
choose **Report a vulnerability**. Do not open a public issue, a public pull
request or a discussion for a security problem.

Include:

- the affected version and the output of `bin/gufo --version`;
- the repository commit (`git rev-parse HEAD`);
- the relevant configuration with secrets and personal paths removed;
- the smallest reproduction you can construct;
- the impact you believe is possible, and any evidence (sanitized logs).

Do not attach model files, prompt caches, API keys, tokens or unredacted logs.
Maintainers will triage the report, ask for clarification if needed, and
coordinate disclosure. No bounty or fixed response deadline is offered.

If you are unsure whether an issue is security-relevant, report it privately
and let the maintainers decide.

## Deployment model

The server is a single-user local inference service.

- **Default bind:** `127.0.0.1:8091` (`HOST=127.0.0.1`, `PORT=8091`). The
  default configuration is loopback only.
- **No authentication and no authorization.** The OpenAI-compatible
  `/v1/*` endpoints and the Anthropic `/v1/messages` endpoint have no API key,
  no user identity and no per-request access control.
- **No TLS.** Traffic on the loopback interface is plain HTTP.
- **One session.** `--sessions 1` is the measured and supported shape. There is
  no multi-tenant isolation, no request quota and no per-user memory limit.
- **Not for exposure to untrusted networks.** Anyone who can reach the port can
  run inference, consume the machine's memory and GPU, read responses and keep
  a session busy. Do not bind `0.0.0.0` or `::` on a shared or untrusted
  network.

If remote access is required, put the server behind an authenticated,
TLS-terminating reverse proxy on a private network, restrict source addresses
with a firewall, and treat the proxy as the trust boundary. The proxy, not this
server, must enforce authentication and rate limits. The server still applies no
input sandbox of its own. Do not expose the server directly to the public
internet.

The `start.sh` coexistence gate refuses to start beside a substantial foreign
GPU workload unless `--allow-coexist` is passed. That gate protects model
memory; it is not a security boundary. The preflight checks are diagnostics,
not a sandbox.

The server does not sandbox model output. Native tool calls and generated code
are text returned to the client; executing them is the client's decision and
the client's risk.

The model files are treated as immutable. The server does not download,
requantize or modify them, and it does not load arbitrary remote models.

## Data written to disk

| Path | Contents | Retention |
| --- | --- | --- |
| `cache/` | Disk prompt cache: KV/continuation state derived from requests, plus cache metadata | Budget `CACHE_DISK_BYTES=34359738368` (32 GiB); entries are evicted by the engine |
| RAM prompt cache | Prefix cache held in process memory, not a file | Budget `CACHE_RAM_BYTES=4294967296` (4 GiB); lost on exit |
| `logs/` | Server log: startup configuration, load progress, errors, request metadata | Until rotated or deleted by the operator |
| `run/` | PID file, process identity (`starttime`, binary) and the last `preflight.json` | Until the next start or an explicit stop |
| `build/`, `bin/`, `deps/` | Build products and the project-local dependency sysroot | Not runtime data; never contains prompts |

The prompt cache is derived from user prompts. Treat `cache/` as sensitive:
it is not encrypted by the server, it is not access-controlled beyond the
filesystem permissions of the account that runs the server, and it survives a
restart. Use a dedicated account, a restrictive umask and disk encryption if
prompts are confidential. Delete `cache/` before handing the machine to
someone else.

`stop.sh` sends `SIGTERM` first so pending prompt-cache writes can finish, and
escalates only after `STOP_TIMEOUT` (120 seconds by default). It validates the
PID, the process start time and the recorded binary before signalling.

The server does not include telemetry or a usage-reporting component. It serves
the local checkpoint; any outbound network capability comes from the client or
from a separately configured tool, not from the model server's API surface.

## Secret handling

- Local operation needs no secret. Do not put API keys, Hugging Face tokens,
  passwords or private keys in `config/deepriver.env`,
  `config/deepriver.validation.env` or any file under version control.
- If a gateway in front of the server needs a key, keep the key in the gateway
  or the client, not in this repository. The server does not read an
  authentication token.
- Never commit `.env` files, shell history, logs, prompt caches, process
  identity files or model manifests that contain private paths.
- Before posting a log, issue, report or benchmark record, remove hostnames,
  usernames, absolute home paths, IP addresses, tokens and any prompt content.
  Use `<host>`, `<user>` and `<model-root>` placeholders.
- Benchmark records produced by `benchmarks/campaign.py` contain the server
  command line and hostname. Sanitize them before publishing; the harness is
  designed for local provenance, not for public release without review.
- If a secret is committed or pasted publicly, rotate it first. Removing the
  text from a later commit does not make the old value secret again.

## Dependency and model provenance

The engine is pinned in `vendor/UPSTREAM`; the checkpoint revision is pinned in
`config/model-manifest.json`. Verify both before reporting a build-specific
problem. Third-party components and their licences are listed in
`THIRD_PARTY_NOTICES.md`. A vulnerability in Gufo, ROCm, ICU, libwebp or the
model runtime should also be reported to the relevant upstream project.
