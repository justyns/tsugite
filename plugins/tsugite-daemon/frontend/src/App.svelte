<script lang="ts">
  // App shell - top bar, nav rail, keystrip, the shared workspace, the command
  // palette, the settings drawer, and the first-run token gate. The shell owns the
  // SSE connection lifecycle + the conn indicator.
  //
  // View-host contract: chats/terminals/files are WORKSPACE views - a nav click
  // swaps the context rail (session list / pty list / file tree) while the shared
  // multiplexer keeps its docked surfaces. Selecting a rail item opens/focuses that
  // item as a surface tab in the focused pane. Every other view is a FULL view: it
  // replaces the workspace region entirely, and switching back restores the mux
  // exactly as it was (its layout is never touched while a full view shows).
  import { untrack } from 'svelte';
  import { TESTID } from '$lib/testids';
  import { auth } from '$lib/stores/auth.svelte';
  import { conn } from '$lib/stores/conn.svelte';
  import { theme } from '$lib/stores/theme.svelte';
  import { spaces } from '$lib/stores/spaces.svelte';
  import { shellView } from '$lib/stores/shellView.svelte';
  import { railPeek } from '$lib/stores/railPeek.svelte';
  import { router, initRouter, navigate } from '$lib/router.svelte';
  import { connectEvents, type SSEEvent } from '$lib/api/sse';
  import { routeShellEvent, type ShellEventSink } from '$lib/api/events';
  import { sessions } from '$lib/stores/sessions.svelte';
  import { rooms } from '$lib/stores/rooms.svelte';
  import { toasts } from '$lib/components/feedback/toast-store.svelte';
  import { pluginsMeta } from '$lib/stores/pluginsMeta.svelte';
  import { agentsMeta } from '$lib/stores/agentsMeta.svelte';
  import { jobs } from '$lib/stores/jobs.svelte';
  import { agents } from '$lib/stores/agents.svelte';
  import { activity } from '$lib/stores/activity.svelte';
  import { schedules } from '$lib/stores/schedules.svelte';
  import { terminals } from '$lib/stores/terminals.svelte';
  import { files } from '$lib/stores/files.svelte';
  import {
    artifacts,
    artifactSurfaceParams,
    type AgentArtifact,
  } from '$lib/stores/artifacts.svelte';
  import { usage } from '$lib/stores/usage.svelte';
  import { formatTokensCompact, formatUsd } from './views/usage/format';
  import { isEditableTarget } from '$lib/dom';
  import { allViews, dockedSurface, viewById } from './views';
  import { surfaceComponent } from './views/surfaces';
  import { workspacePhoneScreen } from '$lib/shell/phoneNav';
  import { dockedChatSessionId, focusedSurface } from '$lib/shell/shellNav';
  import type { SurfaceRef } from '$lib/shell/mux/layout';
  import { followSpaceNav } from '$lib/shell/spaceNav.svelte';
  import { resolveShellShortcut } from '$lib/shell/keymap';
  import {
    chatsNavBadge,
    jobsNavBadges,
    needsYouTotal,
    terminalsNavBadge,
  } from '$lib/shell/navBadges';
  import { pageTitle } from '$lib/shell/pageTitle';
  import {
    buildPaletteItems,
    buildSessionItems,
    buildViewItems,
    commandPaletteAction,
    runPaletteHref,
    type CommandLike,
    type PaletteContext,
  } from '$lib/shell/palette-sources';
  import { api } from '$lib/api/client';
  import {
    isFinishedSession,
    formatWhen,
    chatsNeedingAnswer,
    sessionTopic,
  } from './views/chats/sessionModel';
  import { neighborSession } from './views/chats/chatNav';
  import { resolveDefaultSession } from './views/chats/defaultSession';
  import { composerPrefill } from './views/chats/composerPrefill.svelte';
  import { modelPickerRequest } from './views/chats/modelPickerSignal.svelte';
  import SoloWindow from '$lib/shell/SoloWindow.svelte';
  import { SOLO_VIEW } from '$lib/shell/solo';
  import RunLauncher from './views/agents/RunLauncher.svelte';
  import { launcher } from './views/agents/launcher.svelte';
  import TopBar from '$lib/shell/TopBar.svelte';
  import NavRail from '$lib/shell/NavRail.svelte';
  import ContextRail from '$lib/shell/ContextRail.svelte';
  import { railWidth } from '$lib/stores/railWidth.svelte';
  import CollapsedRail from '$lib/shell/CollapsedRail.svelte';
  import TokenPane from '$lib/shell/TokenPane.svelte';
  import SettingsDrawer from '$lib/shell/SettingsDrawer.svelte';
  import Welcome from '$lib/shell/Welcome.svelte';
  import Mux from '$lib/shell/mux/Mux.svelte';
  import Palette from '$lib/components/palette/Palette.svelte';
  import HelpOverlay from '$lib/components/overlays/HelpOverlay.svelte';
  import Toasts from '$lib/components/feedback/Toasts.svelte';

  initRouter();

  let settingsOpen = $state(false);
  let paletteOpen = $state(false);
  let helpOpen = $state(false);
  let welcomeOpen = $state(false);

  const solo = $derived(router.view === SOLO_VIEW);
  const activeView = $derived(viewById(shellView.activeViewId));
  // The view registry owns which region an id gets, so a plugin surface can ask
  // for the workspace the same way the built-in chats/terminals/files views do.
  const mode = $derived(activeView.mode);
  const railCollapsed = $derived(shellView.isRailCollapsed());

  // Narrow (phone) shell. Every workspace view (chats/terminals/files) drills down:
  // the rail/list and one item's content are separate full screens driven by the
  // hash (see phoneScreen), not a rail drawer toggled over the content.
  let narrow = $state(false);
  $effect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const m = window.matchMedia('(max-width: 640px)');
    const sync = () => (narrow = m.matches);
    sync();
    m.addEventListener('change', sync);
    return () => m.removeEventListener('change', sync);
  });

  // Hover-to-peek is a desktop mouse affordance. A coarse pointer taps, and the
  // phone shell drills down rather than collapsing.
  $effect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const m = window.matchMedia('(hover: hover) and (pointer: fine)');
    const sync = () => {
      railPeek.hoverable = m.matches && !narrow;
      if (!railPeek.hoverable) railPeek.close();
    };
    sync();
    m.addEventListener('change', sync);
    return () => m.removeEventListener('change', sync);
  });

  function pinRail(): void {
    railPeek.close();
    shellView.toggleRail();
  }

  function pinNav(): void {
    railPeek.close();
    shellView.toggleNav();
  }

  // Phone drilldown screen for the active workspace view: 'list' (no content param
  // in the hash) or 'content' (a rail pick / deep link set it); null on desktop,
  // where the rail and content share the grid untouched.
  const phoneScreen = $derived(
    workspacePhoneScreen({
      narrow,
      view: router.view,
      workspaceView: shellView.workspaceView,
      params: router.params,
    }),
  );

  // The surface with focus in the mux, so the context rail can highlight the row
  // it belongs to and read its params.
  const focused = $derived(focusedSurface(spaces.active.layout));
  // The default space's chat tab carries no params, so a docked chat can name no
  // session at all. Resolve it the way the chat surface and the rail both do, or
  // an artifact stamped with a real session matches nothing on screen.
  const focusedSessionId = $derived(
    resolveDefaultSession(
      sessions.ordered.filter((r) => !r.superseded_by),
      dockedChatSessionId(spaces.active.layout),
    ),
  );
  const focusedTerminalId = $derived(
    focused?.kind === 'terminal' ? (focused.params.terminalId ?? null) : null,
  );
  const focusedFilePath = $derived(focused?.kind === 'file' ? (focused.params.path ?? null) : null);

  // Nav activation drives the hash router; the effect below reflects the change
  // back into the shell store (and opens any deep-linked surface).
  function openView(id: string): void {
    navigate(id);
  }

  // --- opening surfaces into the shared mux (from context-rail selection) ---
  // A rail click reuses the existing surface of that kind (retargets it in
  // place); new tabs come from dragging a rail item into the mux instead.
  function openSurface(ref: Parameters<typeof spaces.openReusing>[0]): void {
    spaces.openReusing(ref);
  }
  function chatRef(sessionId: string): SurfaceRef {
    const title = sessions.ordered.find((r) => r.id === sessionId)?.title ?? 'Chat';
    return { kind: 'chat', params: { sessionId }, title };
  }
  // A room's id is also its transcript session's id.
  async function openChat(sessionId: string): Promise<void> {
    try {
      openSurface((await rooms.surfaceRef(sessionId)) ?? chatRef(sessionId));
    } catch (err) {
      toasts.push('err', 'Could not open the chat', {
        body: `Rooms failed to load: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }
  function openTerminal(terminalId: string): void {
    const title = terminals.list.find((t) => t.id === terminalId)?.cmd ?? 'Terminal';
    openSurface({ kind: 'terminal', params: { terminalId }, title });
  }
  // Files open VSCode-style: a single-click previews into one reusable ephemeral
  // tab (the next click replaces it); double-clicking a file pins it (see
  // pinFilePreview). A rail pick on a chat or terminal keeps the retarget-in-place
  // openReusing path.
  function openFile(path: string): void {
    spaces.openPreview({
      kind: 'file',
      params: { path },
      title: path.split('/').pop() ?? path,
    });
  }

  // Rail selections route through the hash (not straight into the mux) so each
  // pick is a history entry - browser back/forward walks conversations,
  // terminals, and files again. The router effect below does the actual open.
  function selectChat(sessionId: string): void {
    navigate('chats', { sessionId });
  }
  function selectTerminal(terminalId: string): void {
    navigate('terminals', { terminalId });
  }
  function selectFile(path: string): void {
    navigate('files', { path });
  }
  // Route params carry neither the caller nor Shift, so this path docks the pick
  // itself and navigates for the history entry.
  function openChatFromPalette(sessionId: string, replace: boolean): void {
    const ref = chatRef(sessionId);
    if (replace) spaces.retargetFocusedTab(ref);
    // The default space docks a chat tab with no params, which the surface
    // resolves to the primary session, so surfaceKey matches no pick of it.
    else if (focusedSessionId === sessionId) spaces.openReusing(ref);
    else spaces.focusOrOpen(ref);
    navigate('chats', { sessionId });
  }
  // Double-clicking a file pins its preview (the single-clicks already opened it
  // as the focused pane's ephemeral tab). Not a navigation, so it hits the store
  // directly rather than the hash - it mutates an open surface, not history.
  function pinFilePreview(): void {
    spaces.pinPreviewInFocusedPane();
  }

  // Deep links - a shared #view URL, a PWA shortcut, browser back/forward - open
  // any surface the route names. Nav clicks route here too (they set the hash).
  // untrack keeps the store mutations out of the dep set.
  $effect(() => {
    const id = router.view;
    const params = router.params;
    untrack(() => {
      if (id === 'chats' && params.sessionId) void openChat(params.sessionId);
      else if (id === 'terminals' && params.terminalId) openTerminal(params.terminalId);
      else if (id === 'files' && params.path) openFile(params.path);
    });
  });

  // Selecting the route's view is kept apart from opening its surfaces, because
  // plugin views join the registry after boot: this has to re-run on that arrival,
  // and re-running the block above would re-open a surface under the user.
  $effect(() => {
    const id = router.view;
    const known = allViews().some((v) => v.id === id);
    untrack(() => {
      if (id && known) shellView.activate(id);
    });
  });

  $effect(() => followSpaceNav());

  // A plugin surface that declared workspace mode docks into the mux like a rail
  // pick instead of taking the region. Kept out of the deep-link effect above
  // because a surface's mode arrives with the registry, after boot.
  $effect(() => {
    const surface = dockedSurface(router.view);
    const params = router.params;
    if (!surface) return;
    untrack(() => openSurface({ kind: surface.kind, params, title: surface.label }));
  });

  // The Jobs badge and the chats rail's job markers render outside the view that
  // owns their data, so seed the jobs store at shell scope; the live `job_update`
  // broadcasts fold in from there.
  $effect(() => {
    if (auth.gated) return;
    void jobs.load({ state: 'open', limit: 200 });
  });
  // The sessions store is shared with the chats rail.
  $effect(() => {
    if (auth.gated) return;
    if (!sessions.loaded) void sessions.load();
  });
  // Feeds the Terminals nav badge before the Terminals view mounts.
  $effect(() => {
    if (auth.gated) return;
    void terminals.load();
  });

  const needsYouChats = $derived(chatsNeedingAnswer(sessions.rows));
  const navBadges = $derived({
    jobs: jobsNavBadges(jobs.counts),
    chats: chatsNavBadge(needsYouChats.length),
    terminals: terminalsNavBadge(terminals.list.filter((t) => terminals.isLive(t.id)).length),
  });
  $effect(() => {
    document.title = pageTitle(needsYouTotal(needsYouChats, jobs.jobs));
  });

  // Plugin metadata at shell scope: plugin-contributed UI surfaces seed the
  // surface registry (a persisted plugin tab needs its entry to render) and the
  // nav rail, both of which live outside the plugins view.
  $effect(() => {
    if (auth.gated) return;
    void pluginsMeta.load();
  });

  // --- command palette ---
  // Slash commands for the palette, fetched once at shell scope (best-effort - the
  // commands group is just omitted if it fails). The composer fetches its own copy
  // for the inline `/` menu; this list feeds the palette rows and the pick action
  // (commandPaletteAction: open the model picker / run / prefill).
  let commands = $state<CommandLike[]>([]);
  $effect(() => {
    if (auth.gated) return;
    api
      .get<{ commands: CommandLike[] }>('/api/commands')
      .then((res) => (commands = res.commands))
      .catch(() => (commands = []));
  });
  const paletteViewItems = $derived(buildViewItems(allViews()));
  const paletteItems = $derived(
    buildPaletteItems({
      surfaces: pluginsMeta.surfaces,
      narrow,
      themes: theme.list,
      currentTheme: theme.current,
      spaces: spaces.spaces.map((s) => ({ id: s.id, name: s.name })),
      activeSpaceId: spaces.activeSpaceId,
      commands,
    }),
  );
  // Sessions are a query-only palette pool: mapped from the already-loaded rail
  // rows (read-only), live-first, so ⌘K can jump to any chat by title/topic.
  const sessionItems = $derived(
    buildSessionItems(
      sessions.ordered.map((r) => ({
        id: r.id,
        title: r.title?.trim() || sessionTopic(r) || 'untitled chat',
        ended: isFinishedSession(r),
        when: formatWhen(r.last_active ?? r.created_at),
        topic: sessionTopic(r),
        superseded: !!r.superseded_by,
      })),
    ),
  );
  // A ⌘K command pick, decided by the command's arg hint (commandPaletteAction):
  // a `/model` opens that chat's header model picker; anything else runs now (every
  // param auto-injected, e.g. /status) or prefills `/name ` for the user to complete
  // - both routing through the target chat's composer (one path with the inline `/`
  // menu) via the prefill store, which survives the selectChat navigation. Target
  // the open chat if we're on one, else the most-recent live session, else a fresh
  // chat.
  async function runCommand(name: string): Promise<void> {
    const cmd = commands.find((c) => c.name === name);
    if (!cmd) return; // list still loading or unknown - no-op rather than guess
    const action = commandPaletteAction(cmd);
    const rows = sessions.ordered.filter((r) => !r.superseded_by);
    let targetId =
      router.view === 'chats' && router.params.sessionId
        ? router.params.sessionId
        : resolveDefaultSession(rows);
    if (targetId) {
      selectChat(targetId);
    } else {
      targetId = await sessions.newSession();
      await sessions.load();
      selectChat(targetId);
    }
    if (action.kind === 'model-picker') modelPickerRequest.request(targetId);
    else composerPrefill.request(targetId, action.text, action.kind === 'run');
  }

  const paletteCtx: PaletteContext = {
    openView,
    openSurface: (kind) => openSurface({ kind, title: pluginsMeta.byKind(kind)?.label }),
    setTheme: (t) => theme.set(t),
    setSpace: (id) => spaces.setActive(id),
    openSettings: () => (settingsOpen = true),
    openSession: (id, replace) => openChatFromPalette(id, replace),
    newChat: () => launcher.open(),
    showHelp: () => (helpOpen = true),
    runCommand: (name) => void runCommand(name),
  };

  // Alt+↑/↓ steps the chats rail. Operates on the same ordered+filtered list the
  // rail shows and moves via the hash, so it's just a keyboard-driven rail click.
  // Gated to the chats view, and never switches out from under an open overlay.
  function stepChat(dir: 1 | -1): void {
    if (paletteOpen || settingsOpen || helpOpen || router.view !== 'chats') return;
    const ids = sessions.ordered.filter((r) => !r.superseded_by).map((r) => r.id);
    const next = neighborSession(ids, router.params.sessionId ?? null, dir);
    if (next) selectChat(next);
  }

  function openPalette(): void {
    paletteOpen = true;
  }

  // SSE lifecycle. `connectEvents` already flips the auth gate on a 401 and
  // retries with replay; the shell needs only the connection status (for the conn
  // chips) and a hard reload when the daemon's epoch changes.
  $effect(() => {
    if (auth.gated) return;
    const handle = connectEvents(onShellEvent, (connected) => conn.setConnected(connected));
    const onVisible = () => {
      if (document.visibilityState === 'visible') handle.kick();
    };
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      document.removeEventListener('visibilitychange', onVisible);
      handle.close();
    };
  });

  const shellEventSink: ShellEventSink = {
    onReconnect: () => location.reload(),
    onSessionEvent: (data) => {
      sessions.applySessionEvent(data);
      // Carries the agent's file writes too, which open file tabs follow.
      files.applySessionEvent(data);
      openAgentArtifact(data);
    },
    onSessionUpdate: (data) => {
      sessions.applySessionUpdate(data);
      rooms.applySessionUpdate(data);
    },
    onCompactionStarted: (data) => sessions.applyCompaction(data, true),
    onCompactionFinished: (data) => sessions.applyCompaction(data, false),
    onJobUpdate: (data) => jobs.applyJobUpdate(data),
    onScheduleUpdate: (data) => schedules.applyScheduleUpdate(data),
    onTerminalState: (data) => terminals.applyTerminalState(data),
    onAgentsChanged: () => void agents.load(),
  };

  const artifactSignature = $derived(
    Object.values(artifacts.items)
      .map((item) => `${item.sessionId ?? ''}:${item.id}:${item.openedByAgent}:${item.rev}`)
      .join('|'),
  );

  $effect(() => {
    const sessionId = focusedSessionId;
    void artifactSignature;
    if (solo) return;
    untrack(() => syncAgentArtifactPane(sessionId));
  });

  function openArtifactPane(artifact: AgentArtifact) {
    spaces.openBeside(
      { kind: 'artifact', params: artifactSurfaceParams(artifact), title: artifact.title },
      artifact.placement === 'below' ? 'col' : 'row',
    );
  }

  function syncAgentArtifactPane(sessionId: string | null) {
    for (const artifact of artifacts.agentArtifacts()) {
      if (artifact.sessionId !== sessionId) {
        spaces.closeSurface({ kind: 'artifact', params: artifactSurfaceParams(artifact) });
      }
    }
    const current = artifacts.agentForSession(sessionId);
    if (current) openArtifactPane(current);
  }

  function openAgentArtifact(data: Record<string, unknown>) {
    const opened = artifacts.applySessionEvent(data);
    if (!opened || solo) return;
    if (!opened.openedByAgent || opened.sessionId === focusedSessionId) openArtifactPane(opened);
    else syncAgentArtifactPane(focusedSessionId);
  }

  // The shell holds the origin's one event stream for everyone on it, and the
  // shell's own handlers and the open plugin surfaces are independent consumers:
  // a surface hears every type its descriptor declared, whether or not a shell
  // handler acts on it too. Handing a frame to only one of the two would make a
  // plugin's reachable set depend on the shell's routing table.
  function onShellEvent(event: SSEEvent) {
    routeShellEvent(event, shellEventSink);
    pluginsMeta.applyPluginEvent(event);
    activity.applyEvent(event);
  }

  // Keystrip "today" cost/tokens: a real since-UTC-midnight fetch, kicked off once
  // at boot so the rail reads real numbers from the start.
  $effect(() => {
    if (auth.gated) return;
    usage.loadToday();
  });
  const keystripCost = $derived(usage.today ? formatUsd(usage.today.total_cost) : undefined);
  const keystripTokens = $derived(
    usage.today ? formatTokensCompact(usage.today.total_tokens) : undefined,
  );
  const keystripModel = $derived(
    sessions.ordered.find((r) => r.id === focusedSessionId)?.model ?? undefined,
  );

  function onKeydown(event: KeyboardEvent) {
    if (solo) return;
    if (event.key === 'Escape') {
      if (paletteOpen) paletteOpen = false;
      else if (settingsOpen) settingsOpen = false;
      else if (helpOpen) helpOpen = false;
      else if (railPeek.open) railPeek.close();
      return;
    }
    const action = resolveShellShortcut({
      key: event.key,
      metaKey: event.metaKey,
      ctrlKey: event.ctrlKey,
      shiftKey: event.shiftKey,
      altKey: event.altKey,
      typing: isEditableTarget(event.target),
    });
    if (!action) return;
    event.preventDefault();
    if (action === 'toggle-palette') paletteOpen = !paletteOpen;
    else if (action === 'open-palette') paletteOpen = true;
    else if (action === 'open-settings') settingsOpen = true;
    else if (action === 'new-chat') launcher.open();
    else if (action === 'show-help') helpOpen = !helpOpen;
    else if (action === 'next-chat') stepChat(1);
    else if (action === 'prev-chat') stepChat(-1);
    // Tab-switch is harmless over an overlay (the pane's under it), so it stays
    // unguarded, unlike stepChat.
    else if (action === 'next-tab') spaces.cycleTab(1);
    else if (action === 'prev-tab') spaces.cycleTab(-1);
  }
</script>

<svelte:window onkeydown={onKeydown} />

{#if auth.gated}
  <TokenPane />
{:else if solo}
  <SoloWindow params={router.params} />
{:else}
  <div class="app">
    <TopBar
      onOpenPalette={openPalette}
      onOpenSettings={() => (settingsOpen = true)}
      cost={keystripCost}
      tokens={keystripTokens}
    />
    <div class="app-shell">
      <NavRail
        views={allViews()}
        activeId={shellView.activeViewId}
        badges={navBadges}
        collapsed={shellView.navCollapsed}
        peeking={railPeek.open === 'nav'}
        {narrow}
        onActivate={openView}
        onToggleCollapsed={pinNav}
        onHoverStart={(viaFocus) => railPeek.enter('nav', viaFocus)}
        onHoverEnd={() => railPeek.leave()}
        onOpenSettings={() => (settingsOpen = true)}
        {keystripCost}
        {keystripTokens}
        {keystripModel}
      />
      <main class="app-main" id="app-main" data-testid={TESTID.viewHost} aria-label="Workspace">
        <!-- Workspace region: always mounted so terminals + docked surfaces survive
             a trip through a full view; hidden (not unmounted) while a full view shows. -->
        <section
          class="app-view work-view"
          data-testid={TESTID.view(shellView.workspaceView)}
          hidden={mode === 'full'}
        >
          <div
            class="work-shell"
            class:rail-collapsed={railCollapsed && !narrow}
            class:rail-sized={railWidth.px != null}
            style:--w-work={railWidth.px != null ? `${railWidth.px}px` : undefined}
            class:phone-list={phoneScreen === 'list'}
            class:phone-content={phoneScreen === 'content'}
          >
            {#if railCollapsed && !narrow}
              <CollapsedRail
                view={shellView.workspaceView}
                peeking={railPeek.open === 'rail'}
                onHoverStart={(viaFocus) => railPeek.enter('rail', viaFocus)}
                onHoverEnd={() => railPeek.leave()}
                onPin={pinRail}
                {focusedSessionId}
                {focusedTerminalId}
                {focusedFilePath}
                onOpenChat={selectChat}
                onOpenTerminal={selectTerminal}
                onOpenFile={selectFile}
                onPinFile={pinFilePreview}
              />
            {:else}
              <ContextRail
                view={shellView.workspaceView}
                onCollapse={pinRail}
                resizable
                {focusedSessionId}
                {focusedTerminalId}
                {focusedFilePath}
                onOpenChat={selectChat}
                onOpenTerminal={selectTerminal}
                onOpenFile={selectFile}
                onPinFile={pinFilePreview}
              />
            {/if}
            <div class="work-main">
              <Mux
                layout={spaces.active.layout}
                onDock={(paneId, ref) => spaces.dock(paneId, ref)}
                onSplit={(paneId, dir, ref, position) => spaces.split(paneId, dir, ref, position)}
                onMoveTab={(fromPaneId, tabId, toPaneId, position) =>
                  spaces.moveTab(fromPaneId, tabId, toPaneId, position)}
                onCloseTab={(paneId, tabId) => spaces.closeTab(paneId, tabId)}
                onCloseOtherTabs={(paneId, tabId) => spaces.closeOtherTabs(paneId, tabId)}
                onCloseAllTabs={(paneId) => spaces.closeAllTabs(paneId)}
                onSelectTab={(paneId, tabId) => spaces.selectTab(paneId, tabId)}
                onPinTab={(paneId, tabId) => spaces.pinTab(paneId, tabId)}
                onFocusPane={(paneId) => spaces.focusPane(paneId)}
                onResize={(splitId, dividerIndex, delta) =>
                  spaces.resize(splitId, dividerIndex, delta)}
                onNewTab={(paneId) => {
                  spaces.focusPane(paneId);
                  openPalette();
                }}
              >
                {#snippet content(tab, focusPane, dense)}
                  {@const Surface = surfaceComponent(tab.kind)}
                  <!-- Key by the tab's identity so two same-kind surfaces (e.g. two
                       chats on different sessions) mount distinct instances. -->
                  {#key tab.id}
                    {#if Surface}
                      <Surface
                        params={tab.params}
                        kind={tab.kind}
                        tabId={tab.id}
                        setTitle={(title) => spaces.retitleTab(tab.id, title)}
                        setParams={(params) => spaces.retargetTab(tab.id, params)}
                        focused={focused?.id === tab.id}
                        {focusPane}
                        {dense}
                      />
                    {/if}
                  {/key}
                {/snippet}
              </Mux>
            </div>
          </div>
        </section>

        {#if mode === 'full' && activeView.load}
          <section class="app-view" data-full-view={activeView.id}>
            {#await activeView.load() then mod}
              {@const Full = mod.default}
              <Full />
            {:catch}
              <p class="view-load-error">Failed to load this view. Try again.</p>
            {/await}
          </section>
        {/if}
      </main>
    </div>
    <SettingsDrawer
      open={settingsOpen}
      onclose={() => (settingsOpen = false)}
      onOpenWelcome={() => {
        settingsOpen = false;
        welcomeOpen = true;
      }}
    />
    <Welcome bind:open={welcomeOpen} />
  </div>
{/if}

{#if !solo}
  <Palette
    bind:open={paletteOpen}
    items={paletteItems}
    {sessionItems}
    viewItems={paletteViewItems}
    onSelect={(item, replace) => runPaletteHref(item.href, paletteCtx, replace)}
  />
  <RunLauncher
    open={launcher.isOpen}
    initialAgent={launcher.agent}
    initialAgentId={launcher.agentId}
    onOpen={(id) => selectChat(id)}
    onClose={() => launcher.close()}
  />
  <HelpOverlay bind:open={helpOpen} />
{/if}
<Toasts />
<div data-testid={TESTID.appReady} hidden></div>

<style>
  /* .app / .app-shell / .app-main. `.app` is the
     positioned frame the settings drawer slides over. */
  .app {
    position: relative;
    display: flex;
    flex-direction: column;
    /* dvh, not vh: on phones the nav rail is the last flex child (a bottom bar),
       and 100vh extends behind the browser toolbar, pushing it out of reach - so a
       full view like Jobs became impossible to leave. */
    height: 100vh;
    height: 100dvh;
    overflow: hidden;
  }
  .app-shell {
    flex: 1;
    display: flex;
    min-height: 0;
  }
  .app-main {
    flex: 1;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    position: relative;
    overflow: hidden;
  }
  /* Each screen fills the main region. The workspace screen stays mounted while a
     full view shows, so an explicit [hidden] rule (higher specificity than the
     flex default) actually hides it. */
  .app-view {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    position: relative;
  }
  .work-view[hidden] {
    display: none;
  }
  /* work-shell: context rail + mux. Collapsing the
     rail drops to a single column; the expand strip then rides the work-main edge. */
  .work-shell {
    --w-work: 262px;
    --w-work-max: 30%;
    flex: 1;
    display: grid;
    grid-template-columns: clamp(200px, var(--w-work), var(--w-work-max)) minmax(0, 1fr);
    min-height: 0;
    position: relative;
    background: var(--bg0);
  }
  .work-shell.rail-sized {
    --w-work-max: 60%;
  }
  .work-shell.rail-collapsed {
    grid-template-columns: minmax(0, 1fr);
  }
  .work-main {
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    position: relative;
  }
  .work-shell.rail-collapsed .work-main {
    margin-left: 20px;
  }
  /* Narrow: the nav rail becomes a bottom bar under the view, and every workspace
     view drills down. The list screen's rail fills the
     surface (overlaying the mux); the content screen drops the rail entirely so the
     content is full-bleed and the header's back control is the way back. */
  @media (max-width: 640px) {
    .app-shell {
      flex-direction: column;
    }
    .work-shell,
    .work-shell.rail-sized {
      grid-template-columns: minmax(0, 1fr);
    }
    .work-shell.phone-list > :global(.work-rail) {
      position: absolute;
      inset: 0;
      z-index: 20;
    }
    /* The content surface sits behind the list overlay; hide it from view + focus
       (visibility, not display, so a docked terminal's canvas keeps its size). */
    .work-shell.phone-list .work-main {
      visibility: hidden;
    }
    .work-shell.phone-content > :global(.work-rail) {
      display: none;
    }
  }
</style>
