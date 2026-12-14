// xs-245 / cl-1340 · Paul asked for a move and a trim from two writers to follow the same shot.
// Two YAML drafts share a rev. Check both arrival orders and keep ambiguous drafts for resolution.
const { readFileSync, writeFileSync } = require('fs');
const { test, expect } = require('./fixtures');

test('collaborative-edits', async ({ cli }) => {
  const crosscurrent = { clip: '<crosscurrent>', out: 360 };
  const resonance = { clip: '<resonance>', out: 360 };
  const shorter = { ...crosscurrent, out: 348 };
  const repeated = { ...crosscurrent, out: 180 };
  const cut = (clips) => ({ 'cozy/edit': { timeline: { tracks: [{ clips }] } } });
  const file = test.info().outputPath('draft.yaml');
  writeFileSync(file, JSON.stringify({
    crosscurrent: { kind: 'video' },
    resonance: { kind: 'video' },
    move_first: cut([crosscurrent, resonance]),
    trim_first: cut([crosscurrent, resonance]),
    repeated: cut([crosscurrent, resonance, repeated]),
  }));
  expect((await cli.json('apply', '-f', file)).applied).toBe(true);

  const read = async (name) => (await cli.json('get', name)).nodes[name];
  const draft = (name, rev, clips) => `${name}:\n  rev: "${rev}"\n  cozy/edit:\n    timeline:\n      tracks:\n        - clips: ${JSON.stringify(clips)}\n`;
  const moved = [resonance, crosscurrent];
  const trimmed = [shorter, resonance];
  for (const [name, first, second] of [['move_first', moved, trimmed], ['trim_first', trimmed, moved]]) {
    const { rev } = await read(name);
    writeFileSync(file, draft(name, rev, first));
    expect((await cli.json('apply', '-f', file)).applied).toBe(true);
    writeFileSync(file, draft(name, rev, second));
    const diff = await cli('--json', 'diff', '-f', file);
    expect(diff.code, diff.stdout).toBe(1);
    const applied = await cli.json('apply', '-f', file);
    expect(applied.applied).toBe(true);
    expect(applied.changes).toEqual(JSON.parse(diff.stdout).changes);
    expect(await read(name)).toMatchObject(cut([resonance, shorter]));
  }

  const { rev } = await read('repeated');
  writeFileSync(file, draft('repeated', rev, [...moved, repeated]));
  expect((await cli.json('apply', '-f', file)).applied).toBe(true);
  const before = await read('repeated');
  const stale = draft('repeated', rev, [...trimmed, repeated]);
  writeFileSync(file, stale);
  const refused = await cli('--json', 'apply', '-f', file);
  expect(refused.code, refused.stdout).toBe(1);
  const answer = JSON.parse(refused.stdout);
  expect(answer.applied).toBe(false);
  expect(answer.conflicts[0].path).toBe('repeated.timeline');
  expect(answer.warnings[0].message).toContain('cozy get repeated');
  expect(await read('repeated')).toEqual(before);
  expect(readFileSync(file, 'utf8')).toBe(stale);
});
