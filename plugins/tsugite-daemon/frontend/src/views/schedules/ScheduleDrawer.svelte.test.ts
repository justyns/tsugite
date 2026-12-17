/// <reference types="@vitest/browser/context" />
import { page } from '@vitest/browser/context';
import { render } from 'vitest-browser-svelte';
import { expect, test } from 'vitest';
import ScheduleDrawer from './ScheduleDrawer.svelte';
import { TESTID } from '$lib/testids';
import type { Schedule } from '$lib/stores/schedules.svelte';

test('create mode picks the first agent once the roster loads', async () => {
  const { rerender } = await render(ScheduleDrawer, { open: true, schedule: null, agents: [] });
  await page.getByRole('textbox', { name: 'name' }).fill('nightly-backup');
  await page.getByRole('textbox', { name: 'cadence (cron)' }).fill('0 3 * * *');
  await page.getByLabelText('task prompt required').fill('sweep the logs');

  const create = page.getByTestId(TESTID.scheduleSave);
  await expect.element(create).toBeDisabled();

  await rerender({ agents: ['coder', 'ops'] });
  await expect.element(create).toBeEnabled();
  await expect.element(page.getByRole('textbox', { name: 'name' })).toHaveValue('nightly-backup');
});

test('editing a manual schedule keeps the manual type and needs no cadence', async () => {
  const schedule = {
    id: 'ad-hoc',
    agent: 'coder',
    prompt: 'run it',
    schedule_type: 'manual',
    execution_type: 'agent',
    enabled: true,
    timezone: 'UTC',
  } as unknown as Schedule;
  await render(ScheduleDrawer, { open: true, schedule, agents: ['coder'] });
  await expect
    .element(page.getByRole('button', { name: 'manual' }))
    .toHaveAttribute('aria-pressed', 'true');
  await expect
    .element(page.getByRole('textbox', { name: 'cadence (cron)' }))
    .not.toBeInTheDocument();
  await expect.element(page.getByTestId(TESTID.scheduleSave)).toBeEnabled();
});
