/// <reference types="@vitest/browser/context" />
import { page, userEvent } from '@vitest/browser/context';
import { render } from 'vitest-browser-svelte';
import { expect, test, vi, beforeEach } from 'vitest';
import { WORKSPACE } from './__fixtures__/workspace';
import { buildTree } from './wiki';

vi.mock('$lib/api/client', () => ({ authHeaders: () => ({}), api: WORKSPACE.api }));
vi.mock('../chats/attachRecord', () => ({ copyReference: vi.fn() }));

beforeEach(async () => {
  WORKSPACE.reset();
  await page.viewport(1440, 900);
  const { filesShowIgnored } = await import('$lib/stores/filesShowIgnored.svelte');
  filesShowIgnored.set(false);
  const { agentsMeta } = await import('$lib/stores/agentsMeta.svelte');
  agentsMeta.runtime = null;
  const { filesWorkspace } = await import('./workspace.svelte');
  filesWorkspace.ws = null;
  filesWorkspace.loading = false;
  filesWorkspace.error = null;
  filesWorkspace.indexState = 'none';
});

async function mountRail() {
  const { default: FilesRail } = await import('./FilesRail.svelte');
  render(FilesRail, {
    props: { focusedFilePath: null, onOpenFile: () => {}, onPinFile: () => {} },
  });
}

async function openDir(name: string) {
  await page.getByRole('button', { name, exact: true }).click();
}

test('lists the workspace tree with directories collapsed', async () => {
  await mountRail();
  await expect.element(page.getByTestId('file-node-index.md')).toBeInTheDocument();
  expect(page.getByTestId('file-node-ops/alpha.md').elements()).toHaveLength(0);

  await openDir('ops');
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();
});

test('regaining window focus lists new files and keeps open directories expanded', async () => {
  await mountRail();
  await openDir('ops');
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();

  WORKSPACE.addOpsFile('gamma.md');
  window.dispatchEvent(new Event('focus'));

  await expect.element(page.getByTestId('file-node-ops/gamma.md')).toBeInTheDocument();
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();
});

test('focusing a file expands its parent directories', async () => {
  const { default: FilesRail } = await import('./FilesRail.svelte');
  const { rerender } = await render(FilesRail, {
    props: { focusedFilePath: null, onOpenFile: () => {}, onPinFile: () => {} },
  });
  await expect.element(page.getByTestId('file-node-index.md')).toBeInTheDocument();
  expect(page.getByTestId('file-node-ops/alpha.md').elements()).toHaveLength(0);

  await rerender({ focusedFilePath: 'ops/alpha.md' });
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();
});

test('a #tag search kicks the on-demand index scan and filters to notes carrying that tag', async () => {
  await mountRail();
  await expect.element(page.getByTestId('file-node-index.md')).toBeInTheDocument();

  await page.getByRole('searchbox', { name: 'Search workspace' }).fill('#x');
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();
  await expect.element(page.getByTestId('file-node-ops/beta.md')).toBeInTheDocument();
  await expect.element(page.getByTestId('file-node-index.md')).not.toBeInTheDocument();
});

test('a file click asks the shell to open it as a surface', async () => {
  const opened: string[] = [];
  const { default: FilesRail } = await import('./FilesRail.svelte');
  render(FilesRail, {
    props: {
      focusedFilePath: null,
      onOpenFile: (path: string) => opened.push(path),
      onPinFile: () => {},
    },
  });
  await openDir('ops');
  await page.getByTestId('file-node-ops/alpha.md').click();
  expect(opened).toContain('ops/alpha.md');
});

test('a file double-click asks the shell to pin it (preview-tab keep)', async () => {
  const pinned: string[] = [];
  const { default: FilesRail } = await import('./FilesRail.svelte');
  render(FilesRail, {
    props: {
      focusedFilePath: null,
      onOpenFile: () => {},
      onPinFile: (path: string) => pinned.push(path),
    },
  });
  await openDir('ops');
  await userEvent.dblClick(page.getByTestId('file-node-ops/alpha.md'));
  expect(pinned).toContain('ops/alpha.md');
});

test('a workspace reload keeps an expanded directory expanded', async () => {
  await mountRail();
  await openDir('ops');
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();

  const { filesWorkspace } = await import('./workspace.svelte');
  const before = filesWorkspace.ws!;
  const dir = before.entries.find((e) => e.is_dir)!;
  const file = before.entries.find((e) => !e.is_dir)!;
  const entries = [
    ...before.entries,
    { ...dir, path: 'notes', name: 'notes' },
    { ...file, path: 'notes/todo.md', name: 'todo.md' },
  ];
  filesWorkspace.ws = { ...before, entries, tree: buildTree(entries) };

  await expect
    .element(page.getByRole('button', { name: 'notes', exact: true }))
    .toBeInTheDocument();
  expect(page.getByTestId('file-node-notes/todo.md').elements()).toHaveLength(0);
  await expect.element(page.getByTestId('file-node-ops/alpha.md')).toBeInTheDocument();
});

test('the Show ignored files switch reloads the tree with ignored entries, dimmed', async () => {
  await mountRail();
  await expect.element(page.getByTestId('file-node-index.md')).toBeInTheDocument();
  expect(page.getByTestId('file-node-debug.log').elements()).toHaveLength(0);

  await page.getByRole('switch', { name: 'Show ignored files' }).click();

  const node = page.getByTestId('file-node-debug.log');
  await expect.element(node).toBeInTheDocument();
  await expect.element(node).toHaveClass('is-ignored');
  await expect.element(page.getByTestId('file-node-index.md')).not.toHaveClass('is-ignored');
  const { filesShowIgnored } = await import('$lib/stores/filesShowIgnored.svelte');
  expect(filesShowIgnored.enabled).toBe(true);

  await page.getByRole('switch', { name: 'Show ignored files' }).click();
  await expect.element(page.getByTestId('file-node-debug.log')).not.toBeInTheDocument();
});

test('right-click Download on a file saves it through the files store', async () => {
  const { files } = await import('$lib/stores/files.svelte');
  const download = vi.spyOn(files, 'download').mockResolvedValue();
  await mountRail();
  await openDir('ops');
  await page.getByTestId('file-node-ops/alpha.md').click({ button: 'right' });
  await page.getByRole('menuitem', { name: 'Download' }).click();

  expect(download).toHaveBeenCalledWith('ops/alpha.md');
  download.mockRestore();
});

test('a directory row has no file menu', async () => {
  await mountRail();
  await expect.element(page.getByRole('button', { name: 'ops', exact: true })).toBeInTheDocument();
  await page.getByRole('button', { name: 'ops', exact: true }).click({ button: 'right' });
  expect(page.getByRole('menuitem', { name: 'Download' }).elements()).toHaveLength(0);
});

test('a tree row shows its full path on hover', async () => {
  await mountRail();
  await expect.element(page.getByTestId('file-node-index.md')).toHaveAttribute('title', 'index.md');
  await expect
    .element(page.getByRole('button', { name: 'ops', exact: true }))
    .toHaveAttribute('title', 'ops');
});

test('right-click Copy reference copies a file reference', async () => {
  const { copyReference } = await import('../chats/attachRecord');
  await mountRail();
  await page.getByTestId('file-node-index.md').click({ button: 'right' });
  await page.getByRole('menuitem', { name: 'Copy reference' }).click();
  expect(copyReference).toHaveBeenCalledWith('file', 'index.md');
});

test('creating a note at an existing path is refused without writing', async () => {
  const put = vi.spyOn(WORKSPACE.api, 'put');
  const { toasts } = await import('$lib/components/feedback/toast-store.svelte');
  const push = vi.spyOn(toasts, 'push');
  await mountRail();
  await expect.element(page.getByTestId('file-node-index.md')).toBeInTheDocument();

  await page.getByRole('button', { name: 'New note' }).click();
  await page.getByRole('textbox', { name: 'Note name' }).fill('index.md');
  await page.getByRole('button', { name: 'Create' }).click();

  await vi.waitFor(() =>
    expect(push).toHaveBeenCalledWith('err', 'Could not create note', {
      body: 'index.md already exists',
    }),
  );
  expect(put).not.toHaveBeenCalled();
});
