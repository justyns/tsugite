<script lang="ts">
  // The document `open_artifact` asked the UI to show beside the chat, as an
  // ordinary mux surface. `params.id` is the daemon's artifact slot; the rest
  // lives in the artifacts store under that id. Watching the slot's `rev` rather
  // than its params is what reloads the pane on a re-open of the same path.
  //
  // Content comes from a workspace file read back through the authenticated API,
  // or from inline text the agent generated. Either way the agent chose it, so
  // rendered markdown and HTML alike go through the sandboxed preview frame the
  // file browser uses: raw HTML in the content never reaches the app document.
  import { untrack } from 'svelte';
  import { TESTID } from '$lib/testids';
  import Icon from '$lib/components/icon/Icon.svelte';
  import Seg from '$lib/components/inputs/Seg.svelte';
  import Button from '$lib/components/buttons/Button.svelte';
  import PaneState from '$lib/components/connstates/PaneState.svelte';
  import HtmlPreview from '$lib/components/media/HtmlPreview.svelte';
  import { toasts } from '$lib/components/feedback/toast-store.svelte';
  import { markdownDoc } from '$lib/media/markdownDoc';
  import { readDocTheme } from '$lib/media/docTheme';
  import { fetchWorkspaceBlob } from '$lib/media/workspaceImage';
  import { artifacts, type AgentArtifact } from '$lib/stores/artifacts.svelte';
  import { spaces } from '$lib/stores/spaces.svelte';
  import { theme } from '$lib/stores/theme.svelte';
  import { files, saveBlob } from '$lib/stores/files.svelte';
  import { renderMarkdown } from '../files/wiki';

  let {
    params,
    tabId,
    setTitle,
  }: {
    params?: Record<string, string>;
    tabId?: string;
    setTitle?: (title: string) => void;
  } = $props();

  const id = $derived(params?.id ?? '');
  const sessionId = $derived(params?.sessionId ?? null);
  const artifact = $derived(id ? artifacts.get(id, sessionId) : undefined);

  let body = $state<string | null>(null);
  let binary = $state(false);
  let error = $state<string | null>(null);
  let loading = $state(false);
  let mode = $state<string>('rendered');

  const renderable = $derived(
    artifact?.contentType === 'markdown' || artifact?.contentType === 'html',
  );
  const html = $derived(artifact?.contentType === 'html' && mode === 'rendered');
  const markdown = $derived(artifact?.contentType === 'markdown' && mode === 'rendered');
  const rendered = $derived(
    markdown && body != null ? markdownDoc(renderMarkdown(body, () => null)) : '',
  );
  const framed = $derived(html || markdown);
  const frameHtml = $derived(html ? (body ?? '') : rendered);
  // Only an HTML file someone wrote keeps its own design. Rendered markdown
  // reads its whole palette out of this sheet, so it is not optional there.
  const docTheme = $derived.by(() => {
    void theme.current; // the resolved literals change with it
    return markdown || artifact?.path === null ? readDocTheme(document.documentElement) : null;
  });

  // Re-run per (slot, revision): a second open of the same path still reloads,
  // and a replaced slot swaps content without remounting the tab.
  $effect(() => {
    const current = artifact;
    void current?.rev;
    untrack(() => {
      if (!current) return;
      mode = current.mode;
      setTitle?.(current.title);
      void load(current);
    });
  });

  // Sequence-guarded: a re-open lands while the previous read is still in flight,
  // and the reply that arrives late belongs to a document nobody is showing.
  let loadSeq = 0;

  // The raw route needs the Bearer header, so a PDF previews from a blob URL.
  let previewUrl = $state<string | null>(null);
  function setPreview(url: string | null) {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = url;
  }
  $effect(() => () => setPreview(null));

  async function load(doc: AgentArtifact) {
    const seq = ++loadSeq;
    error = null;
    binary = false;
    if (doc.contentType !== 'pdf') setPreview(null);
    if (doc.path === null) {
      body = doc.content;
      return;
    }
    loading = true;
    try {
      if (doc.contentType === 'pdf') {
        const blob = await fetchWorkspaceBlob(doc.path, doc.sessionId);
        if (seq !== loadSeq) return;
        // A blob URL is same-origin, so the unsandboxed frame only ever gets a PDF.
        if (blob.type !== 'application/pdf')
          throw new Error(`not a PDF (${blob.type || 'no type'})`);
        setPreview(URL.createObjectURL(blob));
        body = '';
        binary = true;
      } else {
        const file = await files.read(doc.path, doc.sessionId);
        if (seq !== loadSeq) return;
        body = file.content ?? '';
        binary = !file.is_text;
      }
    } catch (err) {
      if (seq !== loadSeq) return;
      body = null;
      error = err instanceof Error ? err.message : String(err);
    }
    loading = false;
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(body!);
      toasts.push('ok', 'Copied');
    } catch {
      toasts.push('err', 'Could not copy');
    }
  }

  const EXTENSIONS: Record<string, string> = { markdown: '.md', html: '.html' };

  async function download() {
    const art = artifact!;
    try {
      if (art.path !== null) {
        await files.download(art.path);
        return;
      }
      const ext = EXTENSIONS[art.contentType] ?? '.txt';
      const name = art.title.endsWith(ext) ? art.title : art.title + ext;
      saveBlob(new Blob([body!]), name);
    } catch {
      toasts.push('err', 'Could not download');
    }
  }

  function dismiss() {
    if (!tabId) return;
    spaces.closeSurfaceTab(tabId);
  }
</script>

<section class="art-shell" data-testid={TESTID.artifactPane} aria-label="Agent artifact">
  <header class="art-bar">
    {#if artifact?.openedByAgent}
      <span class="art-by" data-testid={TESTID.artifactAgentBadge}>
        <Icon name="agent" />
        <span>opened by the agent</span>
      </span>
    {/if}
    <span class="art-title" title={artifact?.path}>{artifact?.title ?? 'Artifact'}</span>
    <div class="grow"></div>
    {#if renderable}
      <span data-testid={TESTID.artifactModeSeg}>
        <Seg options={['rendered', 'source']} bind:value={mode} ariaLabel="Artifact view" />
      </span>
    {/if}
    <Button
      size="sm"
      disabled={body === null || binary}
      data-testid={TESTID.artifactCopy}
      onclick={copy}>Copy</Button
    >
    <Button
      size="sm"
      disabled={body === null}
      data-testid={TESTID.artifactDownload}
      onclick={download}>Download</Button
    >
    <button
      type="button"
      class="art-x"
      aria-label="Close artifact"
      data-testid={TESTID.artifactClose}
      onclick={dismiss}
    >
      <Icon name="x" />
    </button>
  </header>

  <div class="art-body" class:is-frame={framed || previewUrl}>
    {#if !artifact}
      <!-- The slot is gone: an ephemeral artifact does not survive a reload, and
           there is nothing to re-read without a path. -->
      <PaneState kind="empty" title="This artifact is no longer open">
        {#snippet icon()}<Icon name="file" />{/snippet}
        {#snippet hint()}
          <span>Ask the agent to open it again.</span>
        {/snippet}
      </PaneState>
    {:else if error}
      <PaneState kind="error" title="Could not read this artifact">
        {#snippet hint()}<span class="mono">{error}</span>{/snippet}
        {#snippet actions()}
          <Button size="sm" onclick={() => load(artifact)}>Retry</Button>
        {/snippet}
      </PaneState>
    {:else if loading && body === null}
      <PaneState kind="loading" lines={7} />
    {:else if previewUrl}
      <iframe class="art-pdf" src={previewUrl} title={`Preview ${artifact.title}`}></iframe>
    {:else if binary}
      <PaneState kind="empty" title="No preview for this file">
        {#snippet icon()}<Icon name="file" />{/snippet}
        {#snippet hint()}<span>Download it to open it.</span>{/snippet}
      </PaneState>
    {:else if framed}
      <HtmlPreview
        html={frameHtml}
        docPath={artifact.path ?? ''}
        sessionId={artifact.sessionId}
        {docTheme}
        title={`Rendered ${artifact.title}`}
        testid={TESTID.artifactHtmlFrame}
      />
    {:else}
      <pre class="art-raw">{body ?? ''}</pre>
    {/if}
  </div>
</section>

<style>
  .art-shell {
    display: flex;
    flex-direction: column;
    flex: 1;
    min-width: 0;
    min-height: 0;
    background: var(--bg1);
  }
  .art-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--sp-2);
    padding: 7px 10px;
    border-bottom: 1px solid var(--bd0);
    background: var(--bg2);
    flex: none;
  }
  .grow {
    flex: 1;
  }
  /* State is never signaled by color alone: the badge carries an icon + words. */
  .art-by {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    flex: none;
    padding: 2px 7px;
    border: 1px solid var(--bd1);
    border-radius: var(--r-full);
    background: var(--bg3);
    color: var(--tx2);
    font: 500 var(--fs-xs) / 1.4 var(--font-ui);
  }
  .art-title {
    min-width: 0;
    color: var(--tx0);
    font: 600 var(--fs-sm) / 1.3 var(--font-ui);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .art-x {
    flex: none;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border: 1px solid transparent;
    border-radius: var(--r-md);
    background: transparent;
    color: var(--tx2);
    cursor: pointer;
  }
  .art-x:hover {
    background: var(--bg4);
    color: var(--tx0);
  }
  .art-x:focus-visible {
    outline: 2px solid var(--acc);
    outline-offset: 1px;
  }
  .art-body {
    flex: 1;
    min-height: 0;
    overflow: auto;
    padding: 16px 20px 30px;
  }
  /* The sandboxed frame is full-bleed and scrolls inside itself. */
  .art-body.is-frame {
    display: flex;
    padding: 0;
    overflow: hidden;
  }
  .art-pdf {
    flex: 1;
    border: 0;
    width: 100%;
  }
  .art-raw {
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
    font: var(--fs-sm) / 1.55 var(--font-mono);
    color: var(--tx1);
  }
  .mono {
    font-family: var(--font-mono);
  }
</style>
