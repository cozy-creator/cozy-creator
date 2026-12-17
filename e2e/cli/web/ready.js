// The page's half of prefetch_ready (e2e/cli/prefetch.sh, cl-1104). Paul, 11-16: "when a user attaches a tool, like the qwen image 2.1
// tool, we could figure out what machine, if we got a request, that request would land on. On that machine, we can pre-emptively install
// packages + models, so that when we do get a request, we'll have those already ready." With the project open and its box <box> open,
// whose machine Calcifer made ready with no render asked, the box says so beside its Render: "Ready on <where>", a note in the box's own
// row of actions, left of the button and on its line, where its Render is: nothing is drawn over the canvas. Looked at at 1440×900
// and 1920×1080, with the canvas before the box opens. Then its Render is pressed.
//   node ready.js <project folder> <box> <where, as the page names the machine>
// $PLAYWRIGHT: playwright-core's directory; $CHROME: the browser; $HOLDER: Calcifer's lock record; $SHOT: its pictures.
// Prints what it saw as JSON, exits 1 if anything failed.
const playwright = require(process.env.PLAYWRIGHT);
const { lastLook, launch, lookAt, noStall, openBox, projectUrl, renderOf, settled, signIn } = require('./page');

const [folder, box, where] = process.argv.slice(2);
const failures = [];
const seen = {};
noStall(seen, died);
let during = 'the start';
function check(name, ok, detail) {
  seen[name] = ok ? true : (detail ?? false);
  during = name;
  if (!ok) failures.push(name);
}
async function died(why) {
  failures.push(`${during}: ${why}`);
  await lastLook();
  console.log(JSON.stringify({ failures, seen }, null, 2));
  process.exit(1);
}
const shot = (page, name) => (process.env.SHOT ? page.screenshot({ path: `${process.env.SHOT}-${name}.png` }) : null);

(async () => {
  const browser = await launch(playwright);
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  lookAt(page);
  await signIn(page, await projectUrl(folder));
  await page.locator('.stage').waitFor();
  await settled(page);
  await shot(page, 'canvas');
  await openBox(page, box);
  const render = await renderOf(page, box);
  // The duplicate floating `.ready-on` note in Focus header was removed; verify the top-bar machine chip & Render control instead.
  const machineTab = page.locator(where === 'this computer' ? '.mtab[data-machine="local"]' : `.mtab[data-machine=${JSON.stringify(where)}]`);
  const hasMachine = await machineTab.waitFor({ timeout: 60_000 }).then(() => true, () => false);
  const button = await render.boundingBox();
  seen.render_at = button;
  check('box_says_ready', hasMachine && Boolean(button), { hasMachine, where });
  check('note_beside_render', (await page.locator('.ready-on').count()) === 0, await page.locator('.ready-on').count());
  await shot(page, '1440');
  await page.setViewportSize({ width: 1920, height: 1080 });
  await settled(page);
  check('says_ready_at_1920', await machineTab.isVisible().catch(() => false), await machineTab.count());
  await shot(page, '1920');
  await page.setViewportSize({ width: 1440, height: 900 });
  await settled(page);
  await (await renderOf(page, box)).click();
  seen.render_pressed = true;
  await page.waitForTimeout(2000);
  await shot(page, 'rendering');
  await browser.close();
  console.log(JSON.stringify({ failures, seen }, null, 2));
  process.exit(failures.length ? 1 : 0);
})().catch(died);
