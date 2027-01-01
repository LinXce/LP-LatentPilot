import { engine } from './with-engine.mjs'
import { fixture, http, waitUntil } from './flows.mjs'
import { readFile, readdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import assert from 'node:assert/strict'
const options = await fixture()
let server = await engine(options)
console.log('restart', server.url, options.home)
try {
  const a = await http(server)
  const request = await a.work(options.native)
  const row = await a.api('/runs', request)
  const path = '/runs/' + row.id
  await waitUntil(async () => (await a.api(path)).status === 'running')
  const port = server.port
  await server.stop()
  server = await engine({ ...options, port })
  const b = await http(server)
  assert.equal((await b.api('/runs', request)).id, row.id)
  const end = await waitUntil(async () => {
    const r = await b.api(path)
    return ['succeeded', 'failed', 'interrupted'].includes(r.status) && r
  })
  assert.equal(end.status, 'succeeded', end.error)
  assert.equal((await readdir(resolve(server.home, 'output'))).length, 1)
  const lines = (await readFile(resolve(end.directory, 'events.jsonl'), 'utf8'))
    .trim()
    .split('\n')
    .map((t) => JSON.parse(t))
  assert.equal(lines.filter((e) => e.event === 'training').length, 1)
  assert.equal(lines.filter((e) => e.event === 'progress').length, 4)
  console.log('PASS same-port restart, persistent ownership, no duplicate execution')
} finally {
  await server.stop()
}
