# Sandbox

Agent code can run inside a [Hozo](https://github.com/justyns/hozo) sandbox: the filesystem is limited to the workspace, network goes through a filtering proxy that only allows the domains you list, and the environment is cleared down to a safe set so agent code can't read the host's API keys or tokens from `os.environ` (use `pass_env` to expose specific non-secret vars).

On Linux it needs `bwrap` on the host. macOS uses the built-in `sandbox-exec`.

**Note**: Consider sandboxing experimental for now.  It may change in the future, but you could also achieve something similar with containers, vms, or [srt](https://github.com/anthropic-experimental/sandbox-runtime).

## CLI

Pass `--sandbox` to `tsu run`:

```bash
tsu run +default "task" --sandbox --allow-domain "github.com"
tsu run +default "task" --sandbox --no-network
tsu run +default "task" --sandbox --pass-env MY_TOOL_CONFIG   # expose a specific env var
tsu run +default "task" --sandbox --ro-bind ~/.config/foo --rw-bind ~/scratch
```

## Daemon

The daemon doesn't sandbox anything by default.  Turn it on in `daemon.yaml` with a `sandbox:` block.

```yaml
sandbox:
  enabled: true
  allow_domains: ["github.com", "pypi.org"]
  # no_network: true                  # cut network entirely instead
  # extra_ro_binds: ["~/.config/foo"] # extra read-only mounts
  # extra_rw_binds: []                # extra read-write mounts
  # pass_env: ["MY_TOOL_CONFIG"]      # extra env var NAMES to expose (values read from the
                                      # environment). The sandbox otherwise clears the env so
                                      # agent code can't read host secrets; reach secrets via
                                      # the get_secret tool, not pass_env.

default_workspace_dir: ~/work/research
default_agent_file: researcher
```

When sandboxing is on, the things the agent runs stay inside the sandbox:

- per-turn python code exec
- tools (except scheduling tools, see below)
- spawned agents and jobs
- pty sessions

The scheduling tools (`schedule_create`, `background_task`, `schedule_run`, and friends) are refused while sandboxed, because they set up work that runs later, outside the sandboxed turn.  Run the daemon unsandboxed if it needs to schedule.

## Behind a TLS-inspecting proxy

Corporate proxies (Netskope, Zscaler) re-sign TLS with their own CA, so the CA has to be visible to every client in the sandbox.

These CA variables are forwarded when set: `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`, `CURL_CA_BUNDLE`, `GIT_SSL_CAINFO`. The file each one points at is readable inside the sandbox, as is each directory listed in `SSL_CERT_DIR`.

Node reads only `NODE_EXTRA_CA_CERTS`, so set it to the corporate CA file on the host that runs the daemon.

In the Docker image, put the CA as a `.crt` file in `docker/ca-certificates/` before `docker build`. Both build stages add it to the system store and point their Node or Python clients at that bundle.

On macOS the CA lives in the System Keychain, which neither Python nor Node reads, and a container cannot see it. Export it to PEM and save it as `docker/ca-certificates/corp.crt`.
