# tsugite-computer

Adds `@computer` tools that drive a virtual Linux desktop: screenshots, mouse and
keyboard input through `xdotool`, and an accessibility tree (`computer_ui_tree`, `computer_ui_click`,
`computer_ui_set_text`) read over AT-SPI. Every action except start and stop runs through an exec prefix.

```json
{
  "plugins": {
    "computer": {
      "engine": "podman",
      "container": "tsugite-desktop",
      "image": "ghcr.io/justyns/tsugite-desktop:<plugin version>",
      "width": 1280,
      "height": 800,
      "vnc_port": 6080,
      "timeout": 60
    }
  }
}
```

`timeout` is the limit in seconds for each command run in the desktop.

The default `image` pulls the published desktop image for the installed plugin version. It includes Firefox with uBlock
Origin, and enterprise policies that skip its first-run pages. To use a local build, build it from
`plugins/tsugite-computer/docker/` in a source checkout (the wheel does not include `docker/`) and set `image` to the
local tag:

```bash
podman build -t tsugite-desktop plugins/tsugite-computer/docker
```

`computer_start()` runs the container with noVNC on `127.0.0.1:<vnc_port>` behind a random VNC password, which it
returns with the URL. `computer_stop()` removes the container.
Set `home_volume` to a volume name to mount it at `/home/desktop`, so the Firefox profile, logins and cookies
survive `computer_stop()`.
To use a desktop that runs elsewhere, set `exec` to the full command prefix instead:

```json
{"plugins": {"computer": {"exec": ["kubectl", "exec", "-n", "ns", "pod/desk", "--"]}}}
```

The prefix must pass its arguments to the container unchanged, as `podman exec`, `docker exec`, `docker -H ssh://`
and `kubectl exec` do. Plain `ssh host ...` re-parses them in a remote shell and is not supported.
With `exec` set, `computer_start` and `computer_stop` refuse to run. The desktop needs `xdotool`, `scrot`
and `python3-gi` with `gir1.2-atspi-2.0`, plus `DISPLAY` and `DBUS_SESSION_BUS_ADDRESS` set for
exec'd processes, as the bundled image does.

The Dockerfile and entrypoint are adapted from Anthropic's computer-use-demo under the MIT License. See [docker/NOTICE](docker/NOTICE).
