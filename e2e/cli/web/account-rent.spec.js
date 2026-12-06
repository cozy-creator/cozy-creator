// account-rent (cl-973 core cell 24, solo): the account and renting, as a person does them in the page. On the stand-in too, render-time
// (cl-1004): beside Render, how long a box takes where it would go, from 15 s (a slow box once it ran, none for a fast one), and Slow here
// on an H3 shot this computer, which has no GPU, would run on its CPU: its release's benchmark of the stand-in's rtx-4090, what a render
// there costs, and Render on a new one (cl-1066, Paul: "`--on new`: `run` first, then `render`"): its price for this render on the
// button that agrees to it, in place, one rental ordered, and the shot sent there. Signed out by Account's inline
// confirm, Rent says to sign in; a wrong code stays in the form in plain words, the code the isolated Hub logs signs in, and nothing of
// the Hub's is in the browser. On localfit's GPU stand-in (a proxy in front of the isolated Hub that sells an rtx-4090 and places runs on
// it), a box this computer would render poorly renders here at once, asking nothing (cl-1066: Slow here already offers the rental),
// canceled as it waits on its fresh install, that install ending with it, and the next Render installs again. Then the docker provider's cpu, rented from Machines at its quoted price, listed as the CLI lists it, made the
// project's machine and ended: nothing of it left running. Never paid: that provider starts a container here that never gets ready
// (e2e/cli/rental.sh). In a dev home whose packages checkout holds H3 (an RC build), the checkout's H3 is timed by its source's
// benchmarks.json before any run (cl-1024).
// $E2E_HUB_EMAIL and $E2E_HUB_LOG (e2e/isolated.sh): the suite's account, and the isolated Hub's log of the codes it would mail.
const { execFile, spawn } = require('child_process');
const { appendFileSync, mkdirSync, readFileSync, readdirSync, writeFileSync } = require('fs');
const http = require('http');
const { dirname, join } = require('path');
const { promisify } = require('util');
const { test, expect, themed, canvasCard, canvasIdle, focus, canvasVisible, openPoint } = require('./fixtures');

const need = (name) => process.env[name] || (() => { throw new Error(`$${name} is not set: web.sh's web_suite runs where e2e/isolated.sh sets it`); })();
const run = promisify(execFile);
const escaped = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
/** A tool that composes a GPU function loading BiRefNet (heavy.py): local code, so the Hub places no card for it. */
const HEAVY = `${join(__dirname, 'heavy.py')}/heavy`;
/** Weightless local code that takes `seconds`, never run on this job's machine before (render-time's slow box), and one the setup warmed. */
const WAITS = `${join(__dirname, '..', 'project', 'waits.py')}/wait`;
const DRAW = `${join(__dirname, '..', 'project', 'draw.py')}/draw`;
/** What the isolated Hub's docker provider runs, here on this runner. */
const CONTAINERS = ['ps', '-aq', '--filter', 'label=com.cozy.tensorhub.provider=docker'];

// The isolated Hub sells no GPU (its docker provider offers CPU machines alone) and so places no GPU tool. The stand-in sells one card as a
// provider would: listed in its catalog, and the pick of a placement that found none. An order of it (its status, quote and rental) is the
// Hub's cpu's, so Render on a new one (cl-1066) rents a container here that never gets ready. Everything else is the Hub's own answer, passed through.
/** What the stand-in fills an order of its card with: the isolated Hub's docker cpu. */
const FILLED_BY = 'cpu';
const CARD = {
  name: 'rtx-4090', accelerator_model: 'NVIDIA GeForce RTX 4090', base_worker_profile: '', compute_capability: '8.9', vram_gb: 24,
  python_provisionable_minors: ['3.12'], python_interpreters: [],
  widths: [{ accelerator_count: 1, price_usd_micros_per_hour: 690_000, container_disk_gb: 100,
    expected_price: { hours: 1, download_gb: 0, gpu_usd_micros: 690_000, disk_usd_micros: 0, download_usd_micros: 0, total_usd_micros: 690_000 } }],
};

/** localfit's stand-in in front of `upstream`, on a port of its own: `{origin, asked, close}`. */
function standIn(upstream) {
  const to = new URL(upstream);
  const asked = [];
  const server = http.createServer((request, response) => {
    const { pathname } = new URL(request.url, 'http://hub');
    const sold = request.method === 'GET' && pathname === '/v1/rental-skus';
    const placing = request.method === 'POST' && pathname === '/v1/rental-placements';
    // Its card's order: the product's status, a quote of it and the rental itself, each the Hub's cpu's.
    const status = request.method === 'GET' && pathname === `/v1/rental-skus/${CARD.name}`;
    const ordering = request.method === 'POST' && ['/v1/rental-quotes', '/v1/rentals'].includes(pathname);
    const path = status ? request.url.replace(`/v1/rental-skus/${CARD.name}`, `/v1/rental-skus/${FILLED_BY}`) : request.url;
    const ask = http.request({ host: to.hostname, port: to.port, method: request.method, path, headers: { ...request.headers, host: to.host } }, (answer) => {
      if (status || ordering) asked.push(`${request.method} ${pathname} ${answer.statusCode}${request.filled ? ` ${CARD.name} as ${FILLED_BY}` : ''}`);
      if (!sold && !placing) {
        response.writeHead(answer.statusCode, answer.headers);
        answer.pipe(response);
        return;
      }
      const chunks = [];
      answer.on('data', (chunk) => chunks.push(chunk));
      answer.on('end', () => {
        const text = Buffer.concat(chunks).toString();
        let body = {};
        try { body = JSON.parse(text || '{}'); } catch { body = {}; }
        asked.push(`${request.method} ${pathname} ${answer.statusCode}`);
        // The Hub lists its catalog as a bare array (api::hub::Client::list_rental_skus).
        if (sold) body = [...(Array.isArray(body) ? body : []).filter((sku) => sku.name !== CARD.name), CARD];
        if (placing && !(body.machines ?? []).length) {
          const width = CARD.widths[0];
          body = { weight_bytes: 0, accelerator: true, weights: [], excluded: [], warnings: [], ...(answer.statusCode < 300 ? body : {}),
            machines: [{ name: CARD.name, accelerator_model: CARD.accelerator_model, vram_gb: CARD.vram_gb, accelerator_count: width.accelerator_count,
              price_usd_micros_per_hour: width.price_usd_micros_per_hour, container_disk_gb: width.container_disk_gb }] };
        }
        const said = JSON.stringify(body);
        response.writeHead(200, { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(said) });
        response.end(said);
      });
    });
    ask.on('error', (error) => {
      response.writeHead(502);
      response.end(String(error));
    });
    if (!ordering) return void request.pipe(ask);
    const chunks = [];
    request.on('data', (chunk) => chunks.push(chunk));
    request.on('end', () => {
      let body = Buffer.concat(chunks);
      try {
        const asked = JSON.parse(body.toString() || '{}');
        if (asked.sku === CARD.name) {
          request.filled = true;
          body = Buffer.from(JSON.stringify({ ...asked, sku: FILLED_BY }));
        }
      } catch {}
      ask.setHeader('Content-Length', body.length);
      ask.end(body);
    });
  });
  return new Promise((done) => server.listen(0, '127.0.0.1', () => done({
    origin: `http://127.0.0.1:${server.address().port}`,
    asked,
    close: () => new Promise((closed) => {
      server.closeAllConnections();
      server.close(() => closed());
    }),
  })));
}

/** Each code the isolated Hub logged for `email`, oldest first: what it would have mailed (AuthKit logsender / legacy email.go). */
const codesFor = (email) => readFileSync(need('E2E_HUB_LOG'), 'utf8').split('\n')
  .filter((line) => (line.includes('development device enrollment code') || line.includes('authkit: message (development log sender)')) && line.includes(`"email":${JSON.stringify(email)}`))
  .map((line) => /"code":"([^"]+)"/.exec(line)?.[1])
  .filter(Boolean);

/** `cozy --json login <email>` in `cwd`, answered with the code the Hub logs after it asks, as rental.sh's signin does. Refused as too soon,
 *  asked again after the wait the Hub states. What it said. */
async function cliSignIn(email, cwd, hub) {
  for (let tries = 1; ; tries += 1) {
    const before = codesFor(email).length;
    if (process.env.ARGV_LOG) appendFileSync(process.env.ARGV_LOG, `--json\x1flogin\x1f${email}\x1f\x1e`);
    // `hub`: signed in at that Hub, as a person whose cozy names it is (its key is that origin's).
    const env = hub ? { ...process.env, COZY_HUB_URL: hub } : process.env;
    const child = spawn(need('COZY'), ['--json', 'login', email], { cwd, env, stdio: ['pipe', 'pipe', 'pipe'] });
    const said = { out: '', err: '', exit: null };
    child.stdout.on('data', (chunk) => { said.out += chunk; });
    child.stderr.on('data', (chunk) => { said.err += chunk; });
    // Its stdin closes with it: a write that finds it gone is told by its exit.
    child.stdin.on('error', (error) => { said.err += `stdin: ${error.message}`; });
    const exited = new Promise((done) => child.on('close', (code) => done((said.exit = code ?? 1))));
    await expect.poll(() => said.exit !== null || codesFor(email).length > before, { message: `cozy login ${email}: a code logged, or its exit`, timeout: 90_000 }).toBe(true);
    const code = codesFor(email).slice(before).at(-1);
    if (said.exit === null) child.stdin.end(code ? `${code}\n` : '');
    const exit = await exited;
    if (exit === 0) return JSON.parse(said.out);
    const wait = /"retry_after_s":\s*(\d+)/.exec(said.out)?.[1];
    if (!wait || tries === 3) throw new Error(`cozy --json login ${email}: exit ${exit}: ${said.out.slice(-400)} ${said.err.slice(-300)}`);
    // The Hub spaces codes to one email, and says how long: that long, and once more.
    await new Promise((done) => setTimeout(done, (Number(wait) + 1) * 1000));
  }
}

/** The Hub bearers Calcifer keeps beside its Hub keys (`~/.cozy/keys/*.bearer.json`, api::hub::device::Bearer): what must never reach the
 *  page. Never said in a failure: only where one was found is. */
function hubTokens() {
  const keys = join(dirname(dirname(need('HOLDER'))), 'keys');
  return readdirSync(keys)
    .filter((file) => file.endsWith('.bearer.json'))
    .map((file) => JSON.parse(readFileSync(join(keys, file), 'utf8')).token)
    .filter(Boolean);
}

/** This project's calls of function `fn`, as `GET …/runs` lists them: not the warm run that installs its local code (`install local/heavy`). */
const runsOf = async (project, fn) => ((await project.api.get(project.at('/runs?limit=100'))).runs ?? []).filter((one) => one.kind === 'call' && new RegExp(`/${fn}(@\\S+)?$`).test(one.target ?? ''));
/** This project's warm runs that install heavy.py's code on a machine (`install local/heavy`), as `GET …/runs` lists them, oldest first. */
const installsOf = async (project) => ((await project.api.get(project.at('/runs?limit=100'))).runs ?? [])
  .filter((one) => one.kind === 'warm' && /^(install|sync) local\/heavy\b/.test(one.target ?? '')).sort((a, b) => a.number - b.number);

async function zoomToFit(page) {
  await page.getByRole('button', { name: /more zoom options$/ }).click();
  await page.getByRole('menuitem', { name: /^Zoom to fit/ }).click();
  await canvasIdle(page);
}

test('account-rent', { tag: '@solo' }, async ({ page, project, api, cli, calciferControl, guards }, testInfo) => {
  // Render on a new RTX 4090 signs in at the stand-in, orders one rental and ends it, looked at in six pictures (cl-1066).
  test.setTimeout(480_000);
  const email = need('E2E_HUB_EMAIL');
  const seeded = JSON.parse(readFileSync(join(need('OUT'), 'web', 'fixtures.json'), 'utf8')).hub;
  // Qwen Image 2 from the Hub, which the Hub places on a card: by the stand-in, its rtx-4090.
  const kite = (seeded['qwen-image-2'] ?? []).find((id) => /\/image$/.test(id));
  expect(kite, `the seed's Qwen Image 2 tool among ${JSON.stringify(seeded['qwen-image-2'])}`).toBeDefined();
  const drawer = page.locator('aside.drawer');
  const rent = drawer.locator('section').filter({ has: page.getByRole('heading', { name: 'Rent a machine', exact: true }) });
  const account = (text) => drawer.getByRole('definition').filter({ hasText: new RegExp(`^${escaped(text)}$`) });
  const menu = async (item) => {
    await page.getByLabel('Menu', { exact: true }).click();
    await page.locator('details.main-menu nav').getByRole('link', { name: item, exact: true }).click();
  };
  // Every render the page asks for: its boxes and machines.
  const asked = [];
  const renders = `/v1/projects/${encodeURIComponent(project.id)}/runs`;
  page.on('request', (request) => {
    if (request.method() === 'POST' && new URL(request.url()).pathname === renders) asked.push(request.postDataJSON());
  });
  const renderOf = (name) => (request) => request.method() === 'POST' && new URL(request.url()).pathname === renders && request.postDataJSON()?.names?.includes(name);
  let stand = null;
  let rental = null;
  /** The rental Render on a new RTX 4090 ordered (cl-1066). */
  let renting = null;
  let failure = null;
  // Two boxes this computer would render poorly, on the open canvas.
  await project.add({ name: 'heavy', tool: HEAVY, kind: 'image', fields: { instructions: 'a lantern in fog', seconds: 8 }, at: { x: 0, y: 0 } });
  await project.add({ name: 'kite', tool: kite, kind: 'image', fields: { instructions: 'a red kite over dunes' }, at: { x: 420, y: 0 } });
  // render-time's: a slow box, a fast one, and a 15 s H3 shot from the Hub.
  const shotTool = (seeded['minimax-h3'] ?? []).find((id) => /\/generate$/.test(id));
  expect(shotTool, `the seed's H3 shot among ${JSON.stringify(seeded['minimax-h3'])}`).toBeDefined();
  await project.add({ name: 'slow', tool: WAITS, kind: 'image', fields: { instructions: 'a slow lamp', seconds: 24 }, at: { x: 840, y: 0 } });
  await project.add({ name: 'quick', tool: DRAW, kind: 'image', fields: { instructions: 'a quick lamp' }, at: { x: 0, y: 460 } });
  await project.add({ name: 'shot', tool: shotTool, kind: 'video', fields: { beats: [{ description: 'Waves roll onto a beach at dusk.', duration: 15 }], turbo: true }, at: { x: 420, y: 460 } });
  await expect.poll(() => canvasVisible(page, 'heavy')).toBe(true);
  await expect.poll(() => canvasVisible(page, 'kite')).toBe(true);

  try {
    await test.step('Account › Sign out, an inline confirm; signed in again, a wrong code first, then the code the Hub logs', async () => {
      // The suite starts signed out (e2e/isolated.sh): signed in first, as this computer's terminal signs in.
      await cliSignIn(email, project.path);
      const who = await cli.json('whoami');
      expect(who, 'cozy login signed this computer in').toMatchObject({ logged_in: true, email });
      // On purpose, and Chrome says it: the wrong code (400 `code_wrong`). A second code asked inside the Hub's 30 s spacing is no
      // refusal on the wire (th-374): the console stays clean of it.
      guards.allow(/status of 400 \(Bad Request\) http:\/\/\S+\/v1\/account\/codes\/code-[0-9a-f]+$/);

      await menu('Account');
      await expect(account(email), 'the account, signed in').toBeVisible();
      await drawer.getByRole('button', { name: 'Sign out', exact: true }).click();
      const confirm = drawer.locator('.confirm');
      await expect(confirm, 'Sign out asks in the drawer').toBeVisible();
      await expect.soft(confirm.locator('.says')).toHaveText(`Sign this computer out of ${email}? The Hub revokes this computer's key, and Cozy deletes it here. Your rentals keep running and costing money until they end, and you can't rent or end one from this computer until you sign in again.`);
      await confirm.getByRole('button', { name: 'Sign out', exact: true }).click();
      const address = drawer.getByLabel('Email', { exact: true });
      await expect(address, "AuthKit's form, signed out").toBeVisible();
      await expect.poll(async () => (await cli.json('whoami')).logged_in, { message: 'cozy whoami, signed out' }).toBe(false);

      await menu('Machines');
      await expect.soft(rent.getByText('Sign in to rent.', { exact: true }), 'signed out, Rent says so').toBeVisible();
      for (const button of await rent.getByRole('button', { name: 'Rent', exact: true }).all()) await expect.soft(button).toBeDisabled();
      await rent.getByRole('link', { name: 'Sign in', exact: true }).click();
      await address.fill(email);
      const asked = page.waitForResponse((answer) => answer.request().method() === 'POST' && new URL(answer.url()).pathname === '/v1/account/codes');
      await drawer.getByRole('button', { name: 'Continue', exact: true }).click();
      // Too soon is an answer, the Hub's wait to count down: nothing sent, and when it will (th-374; run 43401337115 answered 503).
      const early = await asked;
      const said = await early.json();
      expect.soft({ status: early.status(), id: said.id ?? null, wait: said.retry_after_s > 0 }, 'a code asked for too soon').toEqual({ status: 200, id: null, wait: true });
      const field = drawer.getByLabel('Verification code', { exact: true });
      await expect(field).toBeVisible();
      // cozy login's code went out moments ago, and the Hub spaces codes to one email: the page says how long, and Resend opens once it
      // may ask again.
      await expect.soft(drawer.getByText(/^Check your email\. You can ask for another code in \d+s\.$/), 'the wait, said in words').toBeVisible();
      const resend = drawer.getByRole('button', { name: 'Resend', exact: true });
      await expect(resend).toBeEnabled({ timeout: 75_000 });
      const before = codesFor(email).length;
      await resend.click();
      await expect.poll(() => codesFor(email).length, { message: `a code the Hub logged for ${email}`, timeout: 30_000 }).toBeGreaterThan(before);
      const code = codesFor(email).at(-1);

      await expect(field).toBeEnabled();
      await field.pressSequentially(code === '000000' ? '000001' : '000000');
      await expect.soft(drawer.getByText("That code isn't right. Use the code from your latest email, or ask for another.", { exact: true }), 'a wrong code, said in plain words').toBeVisible();
      await expect.soft(field, 'it stays in the form').toBeVisible();
      await expect.soft(address, 'not back at the email').toHaveCount(0);
      await expect.soft(page.getByRole('heading', { name: 'No project open here' }), 'Calcifer still answers the page as its own').toHaveCount(0);

      await expect(field).toBeEnabled();
      await field.pressSequentially(code);
      await expect(account(email), 'the logged code signs in: the account shows').toBeVisible({ timeout: 30_000 });
      await expect.soft(account(who.account ?? '(unnamed)'), "the account's name").toBeVisible();
      await expect.poll(async () => (await cli.json('whoami')).logged_in, { message: 'cozy whoami, signed in from the page' }).toBe(true);
      const tokens = hubTokens();
      expect.soft(tokens.length, 'a Hub bearer Calcifer keeps for this sign-in').toBeGreaterThan(0);
      const stored = await page.evaluate(() => [localStorage, sessionStorage].flatMap((store) => Object.keys(store).map((key) => [key, store.getItem(key) ?? ''])));
      expect.soft(stored.filter(([key, value]) => tokens.some((token) => key.includes(token) || value.includes(token))).map(([key]) => key), 'Web Storage holding a Hub token').toEqual([]);
      expect.soft(stored.map(([key]) => key).filter((key) => /authkit/i.test(key)), "AuthKit's keys in Web Storage").toEqual([]);
      expect.soft(await page.context().cookies(), 'cookies').toEqual([]);
    });

    await test.step("Calcifer restarted on localfit's GPU stand-in", async () => {
      stand = await standIn(need('COZY_HUB_URL'));
      // Away while it restarts: the page's own reconnect is the offline cell's.
      await page.goto('about:blank');
      await calciferControl.hub(stand.origin);
      expect.soft((await api.get('/v1/rental-skus')).rental_skus.map((sku) => sku.name), 'the stand-in sells a GPU').toContain(CARD.name);
      // Calcifer keeps a key per Hub origin: signed in at the stand-in too, which Render on a new RTX 4090 orders through (cl-1066).
      await cliSignIn(email, project.path, stand.origin);
      // A machine that hasn't said what it has isn't judged: this one has said it has no GPU.
      await expect.poll(async () => (await api.get('/v1/machines/local')).status?.gpus, { message: "local's GPUs", timeout: 60_000 }).toEqual([]);
    });

    await test.step('Render time: a slow box says how long beside Render, a fast one nothing; Slow here on an H3 shot renders on a new one of its card', async () => {
      const fits = `/v1/projects/${encodeURIComponent(project.id)}/fit`;
      /** The next estimate the page asks for `name`, as Calcifer answers it. */
      const estimated = async (name) => {
        const answer = await page.waitForResponse((one) => one.request().method() === 'POST' && new URL(one.url()).pathname === fits && one.request().postDataJSON()?.names?.[0] === name, { timeout: 60_000 });
        return (await answer.json()).estimates?.[0];
      };
      const shots = join(need('OUT'), 'web', 'render-time');
      mkdirSync(shots, { recursive: true });
      /** The page at 1440×900 and 1920×1080, on paper and dark (each a reload, as the page's own switch keeps it), for a person to look
       *  at (look-at-your-own-ui); `again` puts back what's looked at after each reload. */
      const look = async (what, again) => {
        for (const theme of ['dark', 'paper']) {
          await project.look(theme);
          await page.reload();
          await themed(page, theme);
          await again();
          for (const [width, height] of [[1440, 900], [1920, 1080]]) {
            await page.setViewportSize({ width, height });
            await canvasIdle(page);
            await page.screenshot({ path: join(shots, `${what}-${width}x${height}-${theme}.png`) });
          }
        }
        await page.setViewportSize({ width: 1600, height: 1000 });
      };
      await page.goto(project.url());
      await expect.poll(() => canvasVisible(page, 'slow')).toBe(true);
      await zoomToFit(page);
      const leave = async () => {
        await page.getByRole('region', { name: 'Focused asset' }).getByRole('button', { name: 'Back to canvas' }).click();
        await expect(page.getByRole('region', { name: 'Focused asset' })).toHaveCount(0);
        await canvasIdle(page);
      };

      // Never run here: nothing to say. Once rendered, it says about how long beside Render.
      let answered = estimated('slow');
      let region = await focus(page, 'slow');
      const time = region.getByRole('note', { name: 'Render time' });
      expect.soft(await answered, 'the slow box before it ran: nothing measured').toMatchObject({ machine: 'local', run_ms: 0, basis: 'none' });
      await expect.soft(time, 'no time before it ran').toHaveCount(0);
      await region.getByRole('button', { name: 'Render', exact: true }).click();
      await expect.poll(async () => (await project.asset('slow')).versions ?? 0, { message: "slow's first take", timeout: 240_000 }).toBe(1);
      await expect.soft(time, 'beside Render once it ran, about how long').toHaveText(/^about (2\d|3\d) s$/, { timeout: 30_000 });
      const timed = async () => {
        await expect(await focus(page, 'slow')).toBeVisible();
        await expect.soft(page.getByRole('region', { name: 'Focused asset' }).getByRole('note', { name: 'Render time' })).toBeVisible({ timeout: 30_000 });
      };
      // This computer's runs are its project's own (xs-160), so its machine times none of them: the estimate stands on the
      // project's run here, a measurement of this machine all the same (`measured`, cl-1047).
      const ran = (await api.post(project.at('/fit'), { names: ['slow'] })).estimates?.[0];
      expect.soft(ran, "by this project's run here").toMatchObject({ machine: 'local', basis: 'measured' });
      expect.soft(ran?.run_ms, 'its run here, about its 24 s').toBeGreaterThanOrEqual(20_000);
      await look('slow', timed);
      await leave();

      // Fast: once rendered here, under 15 s, so nothing is said.
      region = await focus(page, 'quick');
      await region.getByRole('button', { name: 'Render', exact: true }).click();
      await expect.poll(async () => (await project.asset('quick')).versions ?? 0, { message: "quick's first take", timeout: 120_000 }).toBe(1);
      const quick = (await api.post(project.at('/fit'), { names: ['quick'] })).estimates?.[0];
      expect.soft({ basis: quick?.basis, fast: (quick?.run_ms ?? 0) > 0 && (quick?.run_ms ?? 0) < 15_000 }, 'the fast box, timed and short').toEqual({ basis: 'measured', fast: true });
      await expect.soft(region.getByRole('note', { name: 'Render time' }), 'a short render says no time').toHaveCount(0);
      await expect.soft(region.getByRole('button', { name: 'Slow here' })).toHaveCount(0);
      await leave();

      // An H3 shot: this computer has no GPU, and the stand-in's rtx-4090, the Hub's pick, takes our measurement of it there.
      answered = estimated('shot');
      region = await focus(page, 'shot');
      const shot = await answered;
      expect.soft(shot, 'H3 on this computer, which has no GPU').toMatchObject({ machine: 'local', card: '', faster: { rent: { sku: CARD.name, card: 'RTX 4090' } } });
      // release-gate 43211705140: 335.1 s for the 15 s shot on one RTX 4090, its release's benchmark as the isolated Hub serves it.
      expect.soft(shot?.faster?.run_ms, 'the 15 s shot on a rented RTX 4090, as we measured it').toBe(335_100);
      const slowHere = region.getByRole('button', { name: 'Slow here', exact: true });
      await expect(slowHere, 'Slow here beside Render').toBeVisible();
      await expect.soft(region.getByRole('note', { name: 'Render time' }), 'no time on a CPU nothing measured').toHaveCount(0);
      const shown = async () => {
        await focus(page, 'shot');
        await expect(slowHere).toBeVisible({ timeout: 30_000 });
      };
      await look('shot', shown);
      const notice = page.getByRole('group', { name: 'Slow here', exact: true });
      const opened = async () => {
        await shown();
        if (!(await notice.count())) await slowHere.click();
        await expect(notice).toBeVisible();
        await notice.scrollIntoViewIfNeeded();
      };
      await slowHere.click();
      await expect(notice, 'it opens under the box').toBeVisible();
      await expect.soft(notice, 'in view, next to Render').toBeInViewport();
      // Its release's benchmark of the RTX 4090 (benchmarks-seed.json, published with it by isolated.sh), at the stand-in's $0.69/h.
      await expect.soft(notice.locator('p').first()).toHaveText('This computer has no GPU, so this would run on its CPU, slowly. On a rented RTX 4090, about 6 min and about $0.06 a render.');
      await expect.soft(notice.locator('p').nth(1)).toHaveText('A rented RTX 4090 runs it for $0.69/h.');
      await look('shot-notice', opened);
      // A press that begins inside and ends outside leaves it open; a click outside closes it; Slow here opens it again.
      const inside = await notice.locator('p').first().boundingBox();
      await page.mouse.move(inside.x + 4, inside.y + inside.height / 2);
      await page.mouse.down();
      await page.mouse.move(inside.x + 4, inside.y - 120, { steps: 4 });
      await page.mouse.up();
      await expect.soft(notice, 'a drag out of it leaves it open').toBeVisible();
      await page.keyboard.press('Escape');
      await expect.soft(notice, 'Escape closes it').toHaveCount(0);
      await expect(page.getByRole('region', { name: 'Focused asset' }), 'and only it').toHaveAttribute('data-focused-asset', 'shot');
      await slowHere.click();
      await expect(notice).toBeVisible();

      // cl-1066 ("`--on new`: `run` first, then `render`"): Slow here renders on a new RTX 4090, in place. Its price for this render
      // (`render-quotes`), asked as it opens, is on the button that agrees to it; one press orders one rental, and the shot goes there.
      const agree = notice.getByRole('button', { name: /^Render on a new 1× RTX-4090 at \$\d+\.\d{2}\/h$/ });
      await expect(agree, 'its price for this render, on the button that agrees to it').toBeEnabled({ timeout: 60_000 });
      await expect.soft(notice.getByText('You pay for it until you end it. It also ends by itself after 15 minutes idle.', { exact: true }), 'what renting costs').toBeVisible();
      expect.soft(asked.filter((one) => one.names?.includes('shot')), 'its price renders nothing').toEqual([]);
      const priced = async () => {
        await opened();
        await expect(agree).toBeEnabled({ timeout: 60_000 });
      };
      // Looked at where Paul looks: 1280×800, 1920×1080 and a phone's 390×844, paper and dark.
      for (const theme of ['dark', 'paper']) {
        await project.look(theme);
        await page.reload();
        await themed(page, theme);
        await priced();
        for (const [width, height] of [[1280, 800], [1920, 1080], [390, 844]]) {
          await page.setViewportSize({ width, height });
          await agree.scrollIntoViewIfNeeded();
          await canvasIdle(page);
          await page.screenshot({ path: join(shots, `render-on-new-${width}x${height}-${theme}.png`) });
        }
      }
      await page.setViewportSize({ width: 1600, height: 1000 });
      await priced();
      const machines = async () => (await cli.json('machine', 'ls')).machines.filter((one) => one.kind === 'rental' && one.state !== 'ended');
      expect(await machines(), 'no rental before it').toEqual([]);
      const ordered = stand.asked.length;
      const sent = page.waitForRequest(renderOf('shot'));
      await agree.click();
      const render = await sent;
      expect.soft(render.postDataJSON(), 'the render: on a new RTX 4090, at the price agreed').toMatchObject({ names: ['shot'], on: [`new:${CARD.name}`], agreed: { usd_micros_per_hour: expect.any(Number) } });
      const said = await (await render.response())?.json();
      expect.soft(said?.said?.map((one) => one.message), 'it says what it rented').toContainEqual(expect.stringMatching(/^Renting .+ for this render: it renders there once it's up\.$/));
      await expect.soft(notice, 'agreed, it closes').toHaveCount(0);
      await expect.poll(async () => (await machines()).length, { message: 'one rental ordered', timeout: 60_000 }).toBe(1);
      const [rented] = await machines();
      renting = rented.rental_id;
      const orders = stand.asked.slice(ordered).filter((one) => one.startsWith('POST /v1/rentals '));
      expect.soft(orders, 'one order at the Hub').toEqual([expect.stringMatching(new RegExp(`^POST /v1/rentals 2\\d\\d ${CARD.name} as ${FILLED_BY}$`))]);
      // Where the render goes: the walk waits on that rental, by its handle or its host's name.
      const names = [rented.name, rented.alias].filter(Boolean);
      let job = null;
      await expect.poll(async () => {
        job = ((await project.state()).board?.jobs ?? []).find((one) => one.asset === 'shot' && ['waiting', 'running'].includes(one.state));
        return names.some((name) => job?.machine === name || (job?.why ?? '').includes(name));
      }, { message: `the shot's render waits on ${names.join(' or ')}`, timeout: 60_000 }).toBe(true);
      console.log(`render-on-new: ${renting} (${names.join(', ')}), the shot ${JSON.stringify({ state: job?.state, machine: job?.machine, why: job?.why })}`);
      // Nothing of it left: the render canceled first (an ended rental's work goes elsewhere), then the rental, its container gone.
      await api.post(project.at('/cancel'), { names: ['shot'] });
      const ended = await cli('machine', 'end', renting, '--force', '-y');
      expect.soft(ended.code, `machine end ${renting}: ${`${ended.stdout}${ended.stderr}`.slice(-300)}`).toBe(0);
      await expect.poll(async () => (await run('docker', CONTAINERS)).stdout.trim(), { message: "the rental's container", timeout: 90_000 }).toBe('');
    });

    await test.step("Render time from source: a packages checkout's H3 is timed by its own benchmarks.json before any run", async () => {
      // A dev home (`dev = true`, an RC build) runs first-party packages from its checkout (`[calcifer] packages`, xs-195); unpublished,
      // their benchmarks are their source's `benchmarks.json`, the file `cozy package publish` attaches (cl-1024). Its RTX 4090 row here
      // (300 s) isn't the release's (335.1 s): the estimate stands on the source's.
      const version = (await run(need('COZY'), ['--version'])).stdout;
      if (!/-dev\+g/.test(version) || !process.env.E2E_PACKAGES) {
        testInfo.annotations.push({ type: 'skipped', description: `from source: ${version.trim()} ${process.env.E2E_PACKAGES ? 'is no RC build' : 'and no $E2E_PACKAGES'}` });
        return;
      }
      const co = join(need('OUT'), 'web', 'packages-rc');
      await run('rm', ['-rf', co]);
      mkdirSync(co, { recursive: true });
      await run('cp', ['-r', join(process.env.E2E_PACKAGES, 'minimax-h3'), join(co, 'minimax-h3')]);
      const row = { function: 'generate', gpu: 'NVIDIA GeForce RTX 4090', gpus: 1, request: { refs: 0, seconds: 15 }, warm_ms: 300_000, note: 'account-rent: the source' };
      writeFileSync(join(co, 'minimax-h3', 'benchmarks.json'), JSON.stringify([row], null, 2));
      await run('git', ['-C', co, 'init', '-q', '-b', 'rc/e2e']);
      await run('git', ['-C', co, 'add', '-A']);
      await run('git', ['-C', co, '-c', 'user.name=e2e', '-c', 'user.email=e2e@localhost', 'commit', '-qm', 'checkout']);
      // local stays on the candidates the suite put on it by hand (e2e/lib.sh's `candidates`), which hold it: a dev home's local would
      // otherwise follow the RC's builds at rest.
      const config = calciferControl.config;
      const before = readFileSync(config, 'utf8');
      const lines = before.split('\n').filter((line) => !/^dev\s*=/.test(line));
      const table = lines.findIndex((line) => /^\[calcifer\]\s*$/.test(line));
      if (table < 0) lines.push('', '[calcifer]', `packages = "${co}"`);
      else lines.splice(table + 1, 0, `packages = "${co}"`);
      writeFileSync(config, ['dev = true', ...lines].join('\n'));
      try {
        await page.goto('about:blank');
        await calciferControl.stop();
        await calciferControl.start();
        await project.add({ name: 'source_shot', tool: 'minimax-h3/generate', kind: 'video', fields: { beats: [{ description: 'Waves roll onto a beach at dusk.', duration: 15 }], turbo: true }, at: { x: 840, y: 460 } });
        let sourced = null;
        await expect.poll(async () => {
          sourced = (await api.post(project.at('/fit'), { names: ['source_shot'] })).estimates?.[0] ?? null;
          return sourced?.faster?.run_ms ?? 0;
        }, { message: "the checkout's H3 on a rented RTX 4090, by its source's benchmark", timeout: 240_000, intervals: [5_000] }).toBe(300_000);
        expect.soft(sourced, 'H3 from source on this computer, which has no GPU').toMatchObject({ machine: 'local', card: '', faster: { rent: { sku: CARD.name, card: 'RTX 4090' } } });
        expect.soft(sourced?.faster?.line).toBe('This computer has no GPU, so this would run on its CPU, slowly. On a rented RTX 4090, about 5 min and about $0.06 a render.');
      } finally {
        await api.delete(project.at('/assets/source_shot')).catch(() => {});
        writeFileSync(config, before);
        await calciferControl.stop();
        await calciferControl.start();
      }
    });

    await test.step('A heavy box renders here at once, asking nothing; then Cancel; Render again, and again after a reload', async () => {
      await page.goto(project.url());
      await expect.poll(() => canvasVisible(page, 'heavy')).toBe(true);
      await zoomToFit(page);
      let region = await focus(page, 'heavy');
      const asking = page.getByRole('group', { name: 'Render here?' });
      const first = page.waitForRequest(renderOf('heavy'), { timeout: 30_000 });
      await region.getByRole('button', { name: 'Render', exact: true }).click();
      const sent = await first;
      expect((await sent.response())?.ok(), 'its render asked at once').toBe(true);
      await expect.soft(asking, 'nothing asked first (cl-1066)').toHaveCount(0);
      // Cancel as a person presses it, as soon as its face offers it. Run 43401337115: pressed 80 ms after its 202, Calcifer answered
      // {"dropped":["heavy"]}, and the run went on to complete with its take. Since #3259 a job dropped as it's sent is never sent (no
      // run), and a run it was making is canceled at its machine: settled once nothing is asked, queued or running.
      await region.getByRole('status', { name: "heavy's render" }).getByRole('button', { name: "Cancel heavy's render", exact: true }).click();
      const ended = ['completed', 'failed', 'canceled'];
      await expect.poll(async () => {
        const { busy, queue } = await project.state();
        return !busy && !queue?.length && (await runsOf(project, 'heavy')).every((one) => ended.includes(one.status));
      }, { message: "heavy's render settled", timeout: 60_000 }).toBe(true);
      const canceled = await runsOf(project, 'heavy');
      const takes = (await project.asset('heavy')).versions ?? 0;
      expect.soft({ runs: canceled.filter((one) => one.status !== 'canceled').map((one) => `#${one.number} ${one.status}`), takes }, 'Cancel stops its render: no run of it but canceled, no take').toEqual({ runs: [], takes: 0 });
      // Canceled before its call (the Hub switched, so heavy.py is locked and installed anew): no call of it is made. Its fresh install
      // is either the render's own, which no other run or job waited on and which ends with it (cl-973) rather than running on for no
      // one, or, as heavy's guess carries its code ahead and prepares it (cl-1123), the guess's: no run of this project, and shared
      // work a cancel leaves alone.
      expect.soft(canceled.map((one) => `#${one.number} ${one.status}`), 'no call of heavy made').toEqual([]);
      await expect.poll(async () => (await installsOf(project)).every((one) => ended.includes(one.status)), { message: "heavy's install settled", timeout: 60_000 }).toBe(true);
      const dropped = await installsOf(project);
      expect.soft(dropped.filter((one) => one.status !== 'canceled').map((one) => `${one.target}: ${one.status}`), "an install of its own, which only the canceled render waited on, canceled with it (none: its guess installed it ahead)").toEqual([]);

      /** Render, asking nothing: sent to this computer, and one more take lands. */
      const again = async (what) => {
        const had = (await project.asset('heavy')).versions ?? 0;
        const next = page.waitForRequest(renderOf('heavy'));
        await region.getByRole('button', { name: 'Render', exact: true }).click();
        await next;
        await expect.soft(asking, `${what} asks nothing`).toHaveCount(0);
        await expect.poll(async () => (await project.asset('heavy')).versions ?? 0, { message: `${what}: heavy's take ${had + 1}`, timeout: 120_000 }).toBe(had + 1);
      };
      await again('Render again');
      const installed = (await installsOf(project)).filter((one) => !dropped.some((was) => was.number === one.number));
      expect.soft(installed.map((one) => `${one.status} on ${one.machine}`), 'Render again installs heavy again, and that install completes').toEqual(['completed on local']);
      await page.reload();
      region = page.getByRole('region', { name: 'Focused asset' });
      await expect(region).toHaveAttribute('data-focused-asset', 'heavy');
      await canvasIdle(page);
      await again('Render after a reload');
      const later = (await runsOf(project, 'heavy')).filter((one) => !canceled.some((was) => was.number === one.number));
      expect.soft(later.map((one) => `${one.status} on ${one.machine}`), 'the later renders, each on this computer').toEqual(['completed on local', 'completed on local']);
    });

    await test.step('Machines › Rent a machine › cpu › Rent, then Rent 1× CPU at its price', async () => {
      // The Hub restored now, not after: Calcifer keeps a key per Hub origin, and the account signed in is the isolated Hub's own.
      await page.goto('about:blank');
      await calciferControl.hub();
      await page.goto(project.url('machines'));
      const cpu = (await api.get('/v1/rental-skus')).rental_skus.find((sku) => sku.name === 'cpu');
      expect(cpu, "the docker provider's cpu, listed").toBeDefined();
      const [width] = cpu.widths;
      const row = rent.getByRole('listitem').filter({ has: page.getByText('cpu', { exact: true }) });
      // Runs 43405964751, 43415541836: tensorhub's docker provider left its shape off the offer it lists (internal/provider/docker.go,
      // Inventory), and the row said "? vCPU".
      expect.soft(width.vcpu_count, 'its vCPUs, as the Hub lists them').toBeGreaterThan(0);
      await expect.soft(row.locator('small'), 'its vCPUs').toHaveText(`${width.vcpu_count} vCPU, no GPU`);
      await expect.soft(row.locator('.price'), 'its price').toHaveText(`$${(width.price_usd_micros_per_hour / 1e6).toFixed(2)}/h`);
      await row.getByRole('button', { name: 'Rent', exact: true }).click();
      await expect.soft(rent.getByText('You pay for it until you end it. It also ends by itself after 15 minutes idle.', { exact: true }), 'what the quote costs').toBeVisible();
      const order = rent.getByRole('button', { name: /^Rent 1× CPU at \$\d+\.\d{2}\/h$/ });
      await expect(order, 'one click on its stated price').toBeEnabled();
      const placed = page.waitForResponse((answer) => answer.request().method() === 'POST' && new URL(answer.url()).pathname === '/v1/machines');
      await order.click();
      const answer = await placed;
      expect(answer.ok(), `POST /v1/machines: ${answer.status()}`).toBe(true);
      const rented = await answer.json();
      rental = rented.machine.rental_id;
      expect(rental, 'a rental placed').toBeTruthy();
      expect.soft(rented.replay, 'a new order').toBe(false);
      expect.soft(rented.machine.placeholder, 'named by what it rents').toBe('Renting a CPU…');
      await expect(page, 'its own drawer').toHaveURL(project.url(`machines/${encodeURIComponent(rental)}`));
      const live = (await cli.json('machine', 'ls')).machines.filter((one) => one.kind === 'rental' && one.state !== 'ended');
      expect.soft(live.map((one) => one.rental_id), 'one rental, the same in cozy machine ls').toEqual([rental]);
      const title = drawer.locator('.drawer-head b');
      await expect(async () => {
        const listed = (await cli.json('machine', 'ls')).machines.find((one) => one.rental_id === rental);
        expect(await title.textContent()).toBe(listed.placeholder ?? listed.name);
      }, 'called as cozy machine ls calls it: what it rents until its host is known').toPass({ timeout: 30_000 });
      await expect.soft(title, 'never its rent- handle').not.toHaveText(/^rent-/);
    });

    await test.step('Render here checked, then End › End it', async () => {
      const here = drawer.getByRole('checkbox', { name: /^Render on / });
      await expect(here).toBeEnabled();
      // The press shows with the click itself (run 43405964751: its box sprang back until the project's cache told its readers).
      await here.check();
      await expect.soft(here).toBeChecked();
      await expect.poll(async () => {
        const machine = (await api.get('/v1/machines')).machines.find((one) => one.rental_id === rental);
        const chosen = (await project.state()).machines ?? [];
        return chosen.length === 1 && [machine?.name, machine?.alias, machine?.rental_id].includes(chosen[0]);
      }, { message: "the project's machines: the rental alone" }).toBe(true);

      await drawer.getByRole('button', { name: 'End', exact: true }).click();
      const confirm = drawer.locator('.confirm');
      await expect.soft(confirm.locator('.says'), 'End asks in the drawer').toHaveText(/^End (this rental|\S+)\? Cozy downloads any results still on it first, then shuts it down and deletes its files\./);
      await confirm.getByRole('button', { name: 'End rental', exact: true }).click();
      await expect.soft(drawer.getByText(/^Shutting down\./), 'ending').toBeVisible();
      await expect(drawer.getByText('Ended. It costs nothing more, and results already downloaded stay on this computer.', { exact: true }), 'ended').toBeVisible({ timeout: 90_000 });
      const record = (await cli.json('machine', 'ls', '--history')).rentals.find((one) => one.rental_id === rental);
      expect.soft(record?.ended_at_ms, "ended once its Hub says it's gone").toBeGreaterThan(0);
      await expect.poll(async () => (await run('docker', CONTAINERS)).stdout.trim(), { message: "the docker provider's containers", timeout: 90_000 }).toBe('');
      expect.soft((await cli.json('machine', 'ls')).machines.filter((one) => one.rental_id === rental && one.state !== 'ended'), 'machine ls: no live rental').toEqual([]);
    });
  } catch (error) {
    failure = error;
    throw error;
  } finally {
    // Whatever happened, nothing it rendered, rented or ran is left (calciferControl puts the Hub back).
    const left = [];
    const attempt = async (what, act) => {
      try {
        await act();
      } catch (error) {
        left.push(`${what}: ${error.message}`);
      }
    };
    if (failure) await attempt('its renders canceled', () => api.post(project.at('/cancel'), { names: ['heavy', 'kite', 'shot'] }));
    for (const one of [renting, rental].filter(Boolean)) {
      await attempt(`${one} ended`, async () => {
        if (!(await cli.json('machine', 'ls')).machines.some((machine) => machine.rental_id === one && machine.state !== 'ended')) return;
        const said = await cli('machine', 'end', one, '--force', '-y');
        if (said.code !== 0) throw new Error(`exit ${said.code}: ${`${said.stdout}${said.stderr}`.slice(-300)}`);
      });
    }
    await attempt("the docker provider's containers removed", async () => {
      const ids = (await run('docker', CONTAINERS)).stdout.split(/\s+/).filter(Boolean);
      if (ids.length) await run('docker', ['rm', '-f', ...ids]);
    });
    if (stand) await attempt('the stand-in closed', () => stand.close());
    if (left.length) testInfo.annotations.push({ type: 'cleanup', description: left.join('; ') });
    if (left.length && !failure) throw new Error(`account-rent left something behind: ${left.join('; ')}`);
  }
});
