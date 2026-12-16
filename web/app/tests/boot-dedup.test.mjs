import assert from "node:assert/strict"
import test from "node:test"
import { createTsLoader } from "./_ts_loader.mjs"

const { loadTs } = createTsLoader({
  transform: (rel, src) => (rel === "app/Connection.tsx" ? `${src}\nexport { Bridge };\n` : src),
})

const { sameOrigin } = await loadTs("api/transport.ts")
const { Bridge } = await loadTs("app/Connection.tsx")

test("sameOrigin reuses opening /v1/status without duplicate fetch and preserves secret_other_account check", async () => {
  const realFetch = globalThis.fetch
  const calls = []
  let activeOsUser = "1000"
  let statusCode = 200
  globalThis.fetch = async (url, init = {}) => {
    const pathname = url instanceof URL ? url.pathname : new URL(String(url), location.origin).pathname
    calls.push({ method: init.method ?? "GET", pathname, cache: init.cache ?? null })
    if (pathname === "/v1/status") {
      if (statusCode !== 200) return new Response(JSON.stringify({ error: { kind: "unavailable", code: "starting", message: "wait" } }), { status: statusCode })
      return new Response(JSON.stringify({ version: "0.29.0", os: "linux", local_usable: true, signed_in: true, heap_bytes: 0, home: "/tmp", os_user: activeOsUser }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    }
    return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } })
  }
  try {
    // Constructing sameOrigin must NOT eagerly fetch /v1/status.
    const transport = sameOrigin()
    assert.equal(calls.length, 0)

    // First failed /v1/status (503) must allow the retry to capture os_user.
    statusCode = 503
    const first = await transport.fetch("/v1/status")
    assert.equal(first.status, 503)
    assert.equal(calls.length, 1)

    // Opening /v1/status succeeds in one fetch and captures os_user = "1000".
    statusCode = 200
    const opened = await transport.fetch("/v1/status")
    assert.equal(opened.status, 200)
    const body = await opened.json()
    assert.equal(body.os_user, "1000")
    assert.equal(calls.length, 2)
    assert.equal(calls[1].cache, "no-store")

    // Secret-carrying request under the same OS account verifies /v1/status live and proceeds.
    const okRes = await transport.fetch("/v1/projects", { method: "POST", body: JSON.stringify({ path: "/tmp/p", passphrase: "secret" }) })
    assert.equal(okRes.status, 200)
    assert.deepEqual(calls.slice(2).map((c) => `${c.method} ${c.pathname}`), ["GET /v1/status", "POST /v1/projects"])

    // If another OS account squats on the port, secret-carrying request is refused without posting the secret.
    activeOsUser = "1001"
    const blocked = await transport.fetch("/v1/projects", { method: "POST", body: JSON.stringify({ path: "/tmp/p2", passphrase: "secret" }) })
    assert.equal(blocked.status, 403)
    const blockedBody = await blocked.json()
    assert.equal(blockedBody.error.code, "secret_other_account")
    assert.deepEqual(calls.slice(4).map((c) => `${c.method} ${c.pathname}`), ["GET /v1/status"])

    // Fresh transport with no prior /v1/status fails closed on secret-carrying request.
    const fresh = sameOrigin()
    const freshBefore = calls.length
    const closed = await fresh.fetch("/v1/projects", { method: "POST", body: JSON.stringify({ path: "/tmp/p3", passphrase: "secret" }) })
    assert.equal(closed.status, 403)
    assert.equal((await closed.json()).error.code, "secret_other_account")
    assert.equal(calls.length, freshBefore)
  } finally {
    globalThis.fetch = realFetch
  }
})

function makeBridge(awaitingInitialHello) {
  let invalidations = 0
  let rechecks = 0
  const queries = {
    getQueryCache: () => ({
      find: () => null,
      findAll: () => [],
    }),
    invalidateQueries: async () => {
      invalidations++
    },
  }
  const client = { allowProject() {}, retireProject() {} }
  const bridge = awaitingInitialHello === undefined
    ? new Bridge(queries, client, (_id, state) => { if (state === "recheck") rechecks++ })
    : new Bridge(queries, client, (_id, state) => { if (state === "recheck") rechecks++ }, awaitingInitialHello)
  return { bridge, counts: () => ({ invalidations, rechecks }) }
}

test("Bridge skips readAll on initial cold-boot hello and refreshes on reconnect or established follower hello", () => {
  // Cold boot: 1st hello skips readAll/recheck while still checking version; 2nd hello refreshes.
  const boot = makeBridge(true)
  boot.bridge.setVersion("0.29.0")
  boot.bridge.handle({ type: "hello", stream: "s1", version: "0.29.0" })
  assert.deepEqual(boot.counts(), { invalidations: 0, rechecks: 0 })
  assert.equal(boot.bridge.newVersion.get(), null)

  boot.bridge.handle({ type: "hello", stream: "s2", version: "0.30.0" })
  assert.deepEqual(boot.counts(), { invalidations: 1, rechecks: 1 })
  assert.equal(boot.bridge.newVersion.get(), "0.30.0")

  // Initial hello with a newer Calcifer version still triggers newVersion immediately.
  const upgraded = makeBridge(true)
  upgraded.bridge.setVersion("0.29.0")
  upgraded.bridge.handle({ type: "hello", stream: "s1", version: "0.29.1" })
  assert.deepEqual(upgraded.counts(), { invalidations: 0, rechecks: 0 })
  assert.equal(upgraded.bridge.newVersion.get(), "0.29.1")

  // Follower tab or reconnect before first hello marks stream established -> 1st hello refreshes.
  const follower = makeBridge(true)
  follower.bridge.noteStreamEstablished()
  follower.bridge.handle({ type: "hello", stream: "s2", version: "0.29.0" })
  assert.deepEqual(follower.counts(), { invalidations: 1, rechecks: 1 })

  // Default 3-argument constructor keeps refreshing on first hello (project-presence.mjs compatibility).
  const legacy = makeBridge(undefined)
  legacy.bridge.handle({ type: "hello", stream: "s1", version: "0.29.0" })
  assert.deepEqual(legacy.counts(), { invalidations: 1, rechecks: 1 })
})
