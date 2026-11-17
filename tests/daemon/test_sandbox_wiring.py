"""Tests for wiring daemon sandbox settings into agent execution.

Covers the two resolution helpers that route SandboxSettings into the single
ExecutionOptions chokepoint and fix the daemon workspace-bind:
  - base.resolve_sandbox_exec_options (config -> ExecutionOptions kwargs, with
    metadata inheritance override)
  - runner._resolve_workspace_dir (path_context fallback when no workspace object)
"""

from pathlib import Path

import pytest
from tsugite_daemon.adapters.base import resolve_sandbox_exec_options
from tsugite_daemon.config import DaemonConfig, SandboxSettings
from tsugite_sandbox import HozoSandbox

from tsugite.options import ExecutionOptions


class TestResolveSandboxExecOptions:
    def test_disabled_when_no_sandbox(self):
        opts = resolve_sandbox_exec_options(None, None)
        assert opts["sandbox"] is False
        assert opts["allow_domains"] == []
        assert opts["no_network"] is False
        # The resulting kwargs must construct a valid ExecutionOptions.
        ExecutionOptions(**opts)

    def test_from_agent_config(self):
        sb = SandboxSettings(enabled=True, no_network=True, allow_domains=["github.com"])
        opts = resolve_sandbox_exec_options(None, sb)
        assert opts["sandbox"] is True
        assert opts["no_network"] is True
        assert opts["allow_domains"] == ["github.com"]

    def test_extra_binds_passed_through(self):
        sb = SandboxSettings(
            enabled=True,
            extra_ro_binds=[Path("/etc/creds")],
            extra_rw_binds=[Path("/srv/scratch")],
        )
        opts = resolve_sandbox_exec_options(None, sb)
        assert opts["extra_ro_binds"] == [Path("/etc/creds")]
        assert opts["extra_rw_binds"] == [Path("/srv/scratch")]

    def test_metadata_override_wins_over_agent_config(self):
        # A spawning sandboxed agent stamps sandbox_override (a JSON dict) into
        # the message metadata; it must win over the target agent's own config so
        # the child stays sandboxed even if that agent isn't configured for it.
        agent_sb = SandboxSettings(enabled=False)
        meta = {"sandbox_override": {"enabled": True, "allow_domains": ["x.com"], "no_network": False}}
        opts = resolve_sandbox_exec_options(meta, agent_sb)
        assert opts["sandbox"] is True
        assert opts["allow_domains"] == ["x.com"]

    def test_metadata_override_accepts_settings_object(self):
        meta = {"sandbox_override": SandboxSettings(enabled=True, allow_domains=["y.com"])}
        opts = resolve_sandbox_exec_options(meta, None)
        assert opts["sandbox"] is True
        assert opts["allow_domains"] == ["y.com"]

    def test_non_dict_override_ignored_falls_back_to_config(self):
        # A tampered/stray override (e.g. a string written via session_metadata)
        # must not disable the sandbox or crash - it's ignored, so the agent's
        # configured policy wins (fail closed to the daemon config).
        agent_sb = SandboxSettings(enabled=True, allow_domains=["github.com"])
        opts = resolve_sandbox_exec_options({"sandbox_override": "off"}, agent_sb)
        assert opts["sandbox"] is True
        assert opts["allow_domains"] == ["github.com"]


class TestResolveEffectiveSandbox:
    """Tighten-only frontmatter overrides layered on the daemon ceiling."""

    def _resolve(self, **kw):
        from tsugite.agent_runner.runner import resolve_effective_sandbox

        base = dict(
            daemon_enabled=False,
            daemon_domains=[],
            daemon_no_network=False,
            fm_network=None,
            fm_sandbox=None,
        )
        base.update(kw)
        return resolve_effective_sandbox(**base)

    def test_no_config_no_frontmatter_disabled(self):
        assert self._resolve() == (False, [], False)

    def test_frontmatter_can_enable_when_daemon_off(self):
        enabled, _, _ = self._resolve(fm_sandbox={"enabled": True})
        assert enabled is True

    def test_frontmatter_cannot_disable(self):
        # daemon on + frontmatter enabled:false must stay enabled (no loosening).
        enabled, _, _ = self._resolve(daemon_enabled=True, fm_sandbox={"enabled": False})
        assert enabled is True

    def test_frontmatter_can_force_no_network(self):
        _, _, no_net = self._resolve(daemon_enabled=True, fm_sandbox={"no_network": True})
        assert no_net is True

    def test_frontmatter_narrows_domains_within_ceiling(self):
        _, domains, _ = self._resolve(
            daemon_enabled=True,
            daemon_domains=["github.com", "pypi.org"],
            fm_sandbox={"allow_domains": ["github.com"]},
        )
        assert domains == ["github.com"]

    def test_empty_ceiling_means_frontmatter_caps_from_all(self):
        _, domains, _ = self._resolve(daemon_enabled=True, fm_network={"domains": ["github.com"]})
        assert domains == ["github.com"]

    def test_cannot_widen_beyond_ceiling(self):
        # daemon allows only github; frontmatter asking for pypi can't add it.
        _, domains, no_net = self._resolve(
            daemon_enabled=True, daemon_domains=["github.com"], fm_network={"domains": ["pypi.org"]}
        )
        assert "pypi.org" not in domains
        # Nothing in-ceiling remained -> no network granted (not all-allowed).
        assert domains == []
        assert no_net is True

    def test_no_frontmatter_leaves_daemon_domains(self):
        _, domains, _ = self._resolve(daemon_enabled=True, daemon_domains=["github.com"])
        assert domains == ["github.com"]

    def test_glob_ceiling_allows_matching_subdomain(self):
        # Daemon ceiling is a glob; a more specific agent domain is within it.
        _, domains, no_net = self._resolve(
            daemon_enabled=True,
            daemon_domains=["*.github.com"],
            fm_sandbox={"allow_domains": ["api.github.com"]},
        )
        assert domains == ["api.github.com"]
        assert no_net is False

    def test_wildcard_ceiling_allows_any_requested(self):
        _, domains, _ = self._resolve(
            daemon_enabled=True, daemon_domains=["*"], fm_sandbox={"allow_domains": ["api.github.com"]}
        )
        assert domains == ["api.github.com"]

    def test_cannot_widen_glob_beyond_specific_ceiling(self):
        # Ceiling is specific; agent asking for the broader glob can't widen.
        _, domains, no_net = self._resolve(
            daemon_enabled=True,
            daemon_domains=["api.github.com"],
            fm_sandbox={"allow_domains": ["*.github.com"]},
        )
        assert domains == []
        assert no_net is True

    def test_cannot_widen_port_beyond_default_ceiling(self):
        # daemon "github.com" allows only default 80/443; agent can't add port 22.
        _, domains, no_net = self._resolve(
            daemon_enabled=True,
            daemon_domains=["github.com"],
            fm_sandbox={"allow_domains": ["github.com:22"]},
        )
        assert domains == []
        assert no_net is True

    def test_wildcard_domain_still_caps_nonstandard_port(self):
        # daemon "*" allows any domain but only on default ports; ":22" is out.
        _, domains, no_net = self._resolve(
            daemon_enabled=True, daemon_domains=["*"], fm_sandbox={"allow_domains": ["evil.com:22"]}
        )
        assert domains == []
        assert no_net is True

    def test_explicit_port_ceiling_allows_matching_port(self):
        _, domains, no_net = self._resolve(
            daemon_enabled=True,
            daemon_domains=["github.com:22"],
            fm_sandbox={"allow_domains": ["github.com:22"]},
        )
        assert domains == ["github.com:22"]
        assert no_net is False

    def test_all_ports_ceiling_allows_any_port(self):
        _, domains, _ = self._resolve(
            daemon_enabled=True, daemon_domains=["*:*"], fm_sandbox={"allow_domains": ["github.com:22"]}
        )
        assert domains == ["github.com:22"]

    @pytest.mark.parametrize("pattern", ["fd00::/8", "[fd00::/8]:443", "10.0.0.0/8:22"])
    def test_ip_pattern_within_identical_ceiling(self, pattern):
        _, domains, _ = self._resolve(
            daemon_enabled=True, daemon_domains=[pattern], fm_sandbox={"allow_domains": [pattern]}
        )
        assert domains == [pattern]

    def test_split_port_ceiling_union_covers_default(self):
        # The proxy unions the allowlist: :80 + :443 together == default ports, so
        # an agent requesting "github.com" (default 80/443) is within the ceiling.
        _, domains, no_net = self._resolve(
            daemon_enabled=True,
            daemon_domains=["github.com:80", "github.com:443"],
            fm_sandbox={"allow_domains": ["github.com"]},
        )
        assert domains == ["github.com"]
        assert no_net is False

    def test_split_domain_and_port_ceiling_union(self):
        # Ports come from different matching ceiling patterns; their union covers it.
        _, domains, _ = self._resolve(
            daemon_enabled=True,
            daemon_domains=["*.github.com:443", "api.github.com:80"],
            fm_sandbox={"allow_domains": ["api.github.com"]},
        )
        assert domains == ["api.github.com"]

    def test_all_ports_request_rejected_by_finite_split_ceiling(self):
        # Agent asks for ALL ports (":*"); the split ceiling's union is the finite
        # {80, 443}, so an all-ports request can't be granted -> no network. Documents
        # the empty-port-set ("all ports") semantic.
        _, domains, no_net = self._resolve(
            daemon_enabled=True,
            daemon_domains=["github.com:80", "github.com:443"],
            fm_sandbox={"allow_domains": ["github.com:*"]},
        )
        assert domains == []
        assert no_net is True


@pytest.mark.parametrize(
    "pattern, expected",
    [
        ("github.com", ("github.com", {80, 443})),
        ("github.com:22", ("github.com", {22})),
        ("*:*", ("*", set())),
        ("fd00::/8", ("fd00::/8", {80, 443})),
        ("[fd00::/8]", ("fd00::/8", {80, 443})),
        ("[fd00::/8]:443", ("fd00::/8", {443})),
    ],
)
def test_parse_pattern(pattern, expected):
    from tsugite.agent_runner.runner import _parse_pattern

    assert _parse_pattern(pattern) == expected


class TestResolveWorkspaceDir:
    def test_workspace_object_wins(self):
        from types import SimpleNamespace

        from tsugite.agent_runner.runner import _resolve_workspace_dir

        ws = SimpleNamespace(path=Path("/ws/from/object"))
        pc = SimpleNamespace(workspace_dir=Path("/ws/from/context"))
        assert _resolve_workspace_dir(ws, pc) == Path("/ws/from/object")

    def test_falls_back_to_path_context(self):
        from types import SimpleNamespace

        from tsugite.agent_runner.runner import _resolve_workspace_dir

        pc = SimpleNamespace(workspace_dir=Path("/ws/from/context"))
        assert _resolve_workspace_dir(None, pc) == Path("/ws/from/context")

    def test_none_when_neither(self):
        from tsugite.agent_runner.runner import _resolve_workspace_dir

        assert _resolve_workspace_dir(None, None) is None

    def test_none_when_path_context_has_no_workspace(self):
        from types import SimpleNamespace

        from tsugite.agent_runner.runner import _resolve_workspace_dir

        pc = SimpleNamespace(workspace_dir=None)
        assert _resolve_workspace_dir(None, pc) is None


class TestGatewaySessionSandboxResolver:
    """The terminal resolver must honor a session's inherited sandbox_override, not
    just the daemon's own config - else a terminal opened for a sandboxed child
    session would run on the host when the daemon default has sandbox off."""

    def _gateway(self, tmp_path, sandbox=None):
        from tsugite_daemon.config import DaemonConfig
        from tsugite_daemon.gateway import Gateway
        from tsugite_daemon.session_store import SessionStore

        gw = Gateway(
            DaemonConfig(
                state_dir=tmp_path,
                default_workspace_dir=tmp_path,
                default_agent_file="default",
                sandbox=sandbox,
            )
        )
        gw._session_store = SessionStore(tmp_path / "s.json")
        gw._session_store.agents.ensure_default(tmp_path, "default")
        return gw

    def test_inherited_override_wins_over_disabled_default(self, tmp_path):
        from tsugite_daemon.session_store import Session, SessionSource

        gw = self._gateway(tmp_path)
        gw._session_store.create_session(
            Session(
                id="child",
                # the daemon default has sandbox OFF
                source=SessionSource.SPAWNED.value,
                metadata={"sandbox_override": {"enabled": True, "allow_domains": ["github.com"], "no_network": False}},
            )
        )
        ctx = gw._resolve_session_sandbox("child")
        assert ctx is not None
        assert ctx.allow_domains == ["github.com"]

    def test_daemon_sandbox_used_when_no_override(self, tmp_path):
        from tsugite_daemon.session_store import Session, SessionSource

        gw = self._gateway(tmp_path, sandbox=SandboxSettings(enabled=True))
        gw._session_store.create_session(Session(id="s", source=SessionSource.BACKGROUND.value))
        assert gw._resolve_session_sandbox("s") is not None

    def test_none_when_neither(self, tmp_path):
        from tsugite_daemon.session_store import Session, SessionSource

        gw = self._gateway(tmp_path)
        gw._session_store.create_session(Session(id="s", source=SessionSource.BACKGROUND.value))
        assert gw._resolve_session_sandbox("s") is None


class TestSandboxStartupCheck:
    def _config(self, tmp_path, sandbox):
        return DaemonConfig(
            state_dir=tmp_path,
            default_workspace_dir=tmp_path,
            default_agent_file="default",
            sandbox=sandbox,
        )

    def test_raises_when_sandbox_enabled_and_backend_unavailable(self, tmp_path, monkeypatch):
        from tsugite_daemon.gateway import check_sandbox_prerequisites

        monkeypatch.setattr(HozoSandbox, "check_available", staticmethod(lambda: False))
        config = self._config(tmp_path, SandboxSettings(enabled=True))
        with pytest.raises(RuntimeError, match="no sandbox backend"):
            check_sandbox_prerequisites(config)

    def test_ok_when_backend_available(self, tmp_path, monkeypatch):
        from tsugite_daemon.gateway import check_sandbox_prerequisites

        monkeypatch.setattr(HozoSandbox, "check_available", staticmethod(lambda: True))
        config = self._config(tmp_path, SandboxSettings(enabled=True))
        check_sandbox_prerequisites(config)  # must not raise

    def test_ok_when_no_sandbox_enabled(self, tmp_path, monkeypatch):
        from tsugite_daemon.gateway import check_sandbox_prerequisites

        monkeypatch.setattr(HozoSandbox, "check_available", staticmethod(lambda: False))
        config = self._config(tmp_path, SandboxSettings(enabled=False))
        check_sandbox_prerequisites(config)  # disabled sandbox => no requirement


class TestContainerSocketWarning:
    def _config(self, tmp_path, sandbox=None):
        return DaemonConfig(state_dir=tmp_path, default_workspace_dir=tmp_path, sandbox=sandbox)

    def _host(self, monkeypatch, group_names=(), writable=(), gids=(1000,), egid=1001):
        from types import SimpleNamespace

        def getgrnam(name):
            if name not in group_names:
                raise KeyError(name)
            return SimpleNamespace(gr_name=name, gr_gid=1000)

        monkeypatch.setattr("os.getgroups", lambda: list(gids))
        monkeypatch.setattr("os.getegid", lambda: egid)
        monkeypatch.setattr("grp.getgrnam", getgrnam)
        monkeypatch.setattr("os.access", lambda path, mode: path in writable)

    @pytest.mark.parametrize(
        "group_names,writable,gids,egid",
        [
            (["docker"], (), (1000,), 1001),
            (["podman"], (), (1000,), 1001),
            (["docker"], (), (), 1000),
            ([], ["/run/docker.sock"], (1000,), 1001),
            ([], ["/run/podman/podman.sock"], (1000,), 1001),
        ],
    )
    def test_warns_when_user_reaches_container_socket(
        self, tmp_path, monkeypatch, caplog, group_names, writable, gids, egid
    ):
        from tsugite_daemon.gateway import warn_container_socket_access

        self._host(monkeypatch, group_names, writable, gids, egid)
        warn_container_socket_access(self._config(tmp_path))
        assert "equivalent to running as root" in caplog.text

    def test_silent_without_access(self, tmp_path, monkeypatch, caplog):
        from tsugite_daemon.gateway import warn_container_socket_access

        self._host(monkeypatch)
        warn_container_socket_access(self._config(tmp_path))
        assert caplog.text == ""

    @pytest.mark.parametrize("bind", ["/run", "/var/run"])
    def test_warns_when_extra_rw_binds_cover_run(self, tmp_path, monkeypatch, caplog, bind):
        from tsugite_daemon.gateway import warn_container_socket_access

        self._host(monkeypatch)
        warn_container_socket_access(self._config(tmp_path, SandboxSettings(enabled=True, extra_rw_binds=[Path(bind)])))
        assert "extra_rw_binds" in caplog.text

    def test_warns_when_rw_bind_reaches_socket_through_symlink(self, tmp_path, monkeypatch, caplog):
        import tsugite_daemon.gateway as gateway

        (tmp_path / "real" / "podman").mkdir(parents=True)
        (tmp_path / "var").mkdir()
        (tmp_path / "var" / "run").symlink_to(tmp_path / "real")
        monkeypatch.setattr(gateway, "CONTAINER_SOCKETS", (str(tmp_path / "real" / "podman" / "podman.sock"),))
        self._host(monkeypatch)
        bind = tmp_path / "var" / "run" / "podman"
        gateway.warn_container_socket_access(
            self._config(tmp_path, SandboxSettings(enabled=True, extra_rw_binds=[bind]))
        )
        assert "extra_rw_binds" in caplog.text

    def test_symlink_loop_in_socket_path_does_not_raise(self, tmp_path, monkeypatch):
        import tsugite_daemon.gateway as gateway

        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        monkeypatch.setattr(gateway, "CONTAINER_SOCKETS", (str(loop / "docker.sock"),))
        self._host(monkeypatch)
        gateway.warn_container_socket_access(
            self._config(tmp_path, SandboxSettings(enabled=True, extra_rw_binds=[loop]))
        )

    def test_silent_for_unrelated_rw_bind(self, tmp_path, monkeypatch, caplog):
        from tsugite_daemon.gateway import warn_container_socket_access

        self._host(monkeypatch)
        warn_container_socket_access(self._config(tmp_path, SandboxSettings(enabled=True, extra_rw_binds=[tmp_path])))
        assert caplog.text == ""

    def test_silent_for_run_bind_when_sandbox_disabled(self, tmp_path, monkeypatch, caplog):
        from tsugite_daemon.gateway import warn_container_socket_access

        self._host(monkeypatch)
        warn_container_socket_access(
            self._config(tmp_path, SandboxSettings(enabled=False, extra_rw_binds=[Path("/run")]))
        )
        assert caplog.text == ""
