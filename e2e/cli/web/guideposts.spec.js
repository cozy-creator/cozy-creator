// cl-1348 · The annotation lives on the canvas. It never becomes a model input or a media node.
const { test, expect, canvasIdle, canvasPoint, canvasVisible, middle, openPoint } = require('./fixtures');
const { carry, drag } = require('./geometry');

test('guideposts', async ({ page, project, api, context, signIn }) => {
  const canvas = () => api.get(project.at('/canvas'));
  for (const [name, x] of [['entry', 0], ['exit', 400]]) {
    await project.add({ name, kind: 'text', fields: { text: name }, at: { x, y: 10, w: 230 } });
    await expect.poll(() => canvasVisible(page, name)).toBe(true);
  }
  await page.keyboard.press('Shift+Digit1');
  await canvasIdle(page);
  const before = (await canvas()).cards;
  const tools = page.locator('[data-add-guidepost]');
  await carry(page, tools, await canvasPoint(page, 'entry'));
  const post = page.locator('.guidepost');
  const input = post.getByRole('textbox', { name: 'Guidepost text' });
  await expect(input).toBeFocused();
  await input.press('Escape');
  await expect(post).toHaveAttribute('data-host', 'entry');
  const attached = (await canvas()).cards;
  expect(attached.entry).toEqual(before.entry);
  expect(attached.exit).not.toEqual(before.exit);
  const history = page.locator('.top .history');
  await history.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(post).toHaveCount(0);
  await canvasIdle(page);
  expect((await canvas()).cards).toEqual(before);
  await history.getByRole('button', { name: 'Redo', exact: true }).click();
  await expect(post).toBeVisible();
  await canvasIdle(page);
  expect((await canvas()).cards).toEqual(attached);

  const words = 'Start at <entry>.\nCheck the light before moving to <exit>.';
  await post.getByLabel('Edit guidepost').click();
  await input.fill(words);
  await input.press('Control+Enter');
  await expect(post.locator('.guidepost-text')).toHaveText(words);
  const other = await context.newPage();
  await signIn(other, project.url());
  await expect(other.locator('.guidepost-text')).toHaveText(words);
  await post.getByLabel('Collapse guidepost').click();
  await expect(other.locator('.guidepost')).toHaveAttribute('data-expanded', 'false');
  await page.reload();
  await expect(post).toHaveAttribute('data-expanded', 'false');
  await post.getByLabel('Expand guidepost').click();
  await expect(other.locator('.guidepost-text')).toHaveText(words);
  await other.close();

  const origin = await canvasPoint(page, 'entry');
  const start = await post.boundingBox();
  await drag(page, origin, { x: origin.x - 45, y: origin.y + 32 });
  await canvasIdle(page);
  const finish = await post.boundingBox();
  expect(Math.abs(finish.x - start.x + 45)).toBeLessThan(2);
  expect(Math.abs(finish.y - start.y - 32)).toBeLessThan(2);
  const saved = (await canvas()).cards;
  await post.getByLabel('Detach guidepost').click();
  await expect(post).not.toHaveAttribute('data-host', 'entry');
  expect((await canvas()).cards).toEqual(saved);
  await drag(page, await middle(post.locator('.guidepost-grip')), await canvasPoint(page, 'exit'));
  await expect(post).toHaveAttribute('data-host', 'exit');
  await expect(post.locator('.guidepost-text')).toHaveText(words);
  await carry(page, tools, await openPoint(page));
  await expect(page.locator('.guidepost:not([data-host]) textarea')).toBeFocused();
  expect((await project.assets()).map(item => item.name).sort()).toEqual(['entry', 'exit']);
  await expect(page.locator('.focus-viewport')).toHaveCount(0);
});
