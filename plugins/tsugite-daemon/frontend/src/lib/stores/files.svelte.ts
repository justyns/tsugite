/**
 * Files store: the workspace tree (GET /api/workspace), text read/write,
 * attach-into-chat and download. The listing is gitignore-filtered and lists
 * every regular file; a binary read comes back {content:null, is_text:false}.
 * Exported as a class instance.
 */
import { api } from '$lib/api/client';
import { writtenPath } from './fileWrites';

export interface WorkspaceEntry {
  path: string;
  name: string;
  is_dir: boolean;
  /** Files only. */
  size?: number;
  modified?: string;
  /** Set only when the listing was asked to include gitignored paths. */
  ignored?: boolean;
}

export interface WorkspaceFile {
  path: string;
  content: string | null;
  is_text: boolean;
  size?: number;
}

export interface AttachedFile {
  name: string;
  content_type: string;
  mime_type: string;
  size: number;
  context_attach: boolean;
}

export class FilesStore {
  subdir = $state('');
  workspaceDir = $state('');
  entries = $state<WorkspaceEntry[]>([]);
  loading = $state(false);
  error = $state<string | null>(null);
  /** Revision counter, so a second write to the same file is still a fresh signal. */
  lastWrite = $state<{ path: string; rev: number } | null>(null);

  applySessionEvent(data: Record<string, unknown>): void {
    const path = writtenPath(data);
    if (path) this.lastWrite = { path, rev: (this.lastWrite?.rev ?? 0) + 1 };
  }

  async list(subdir = ''): Promise<void> {
    this.loading = true;
    this.error = null;
    try {
      const qs = subdir ? `?${new URLSearchParams({ subdir }).toString()}` : '';
      const res = await api.get<{
        entries: WorkspaceEntry[];
        subdir: string;
        workspace_dir: string;
      }>(`/api/workspace${qs}`);
      this.entries = res.entries;
      this.subdir = res.subdir;
      this.workspaceDir = res.workspace_dir;
    } catch (err) {
      this.error = err instanceof Error ? err.message : String(err);
    } finally {
      this.loading = false;
    }
  }

  /** `sessionId` scopes the read to that session's workspace, which for a job
   *  worker is its provisioned worktree. */
  async read(path: string, sessionId?: string | null): Promise<WorkspaceFile> {
    const qs = new URLSearchParams({ path, ...(sessionId ? { session_id: sessionId } : {}) });
    return api.get<WorkspaceFile>(`/api/workspace/content?${qs.toString()}`);
  }

  async write(path: string, content: string): Promise<void> {
    await api.put('/api/workspace/content', { path, content });
  }

  /** Copy a workspace file into uploads/ so it can be attached to a chat turn. */
  async attach(path: string): Promise<AttachedFile[]> {
    const qs = new URLSearchParams({ path }).toString();
    const res = await api.post<{ files: AttachedFile[] }>(`/api/workspace/attach?${qs}`);
    return res.files;
  }

  /** Save a workspace file to the person's machine under its own name. The raw
   *  route's auth is a Bearer header, which a plain `<a download>` cannot send,
   *  so the bytes go through fetch and a blob URL. */
  async download(path: string): Promise<void> {
    const qs = new URLSearchParams({ path, download: '1' });
    const resp = await api.getRaw(`/api/workspace/raw?${qs.toString()}`);
    saveBlob(await resp.blob(), path.split('/').pop() ?? path);
  }
}

export function saveBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

export const files = new FilesStore();
