// Run only on Windows, with the packaged service interpreter supplied by LP_PYTHON.
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { localPort } from './with-engine.mjs'
import { resolve } from 'node:path'
import { mkdir, mkdtemp } from 'node:fs/promises'
import assert from 'node:assert/strict'
import { waitUntil } from './flows.mjs'
const python = process.env.LP_PYTHON
assert.ok(python && process.platform === 'win32')
const script = resolve(process.env.LP_CANVAS_DIST || 'dist', '..', 'Start-Canvas.ps1')
await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', '启动 验证-'))
async function run(port, folder = home) {
  const cmd = spawn(
    process.env.LP_POWERSHELL || 'pwsh.exe',
    [
      '-NoLogo',
      '-NonInteractive',
      '-File',
      script,
      '-NoOpen',
      '-NoPicker',
      '-ServiceHome',
      folder,
      ...(process.env.LP_USE_ADJACENT === '1' ? [] : ['-Python', python]),
      '-Port',
      String(port),
    ],
    { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, HF_HUB_OFFLINE: '1' } },
  )
  let log = ''
  cmd.stdout.on('data', (c) => (log += c))
  cmd.stderr.on('data', (c) => (log += c))
  const [exit] = await once(cmd, 'exit')
  cmd.stdout.destroy()
  cmd.stderr.destroy()
  return { exit, log }
}
const port = await localPort(),
  url = 'http://127.0.0.1:' + port
const info = async () =>
  await (await fetch(url + '/api/v1/session', { headers: { 'X-LP-Canvas': '1' } })).json()
const initial = await run(port)
assert.equal(initial.exit, 0, initial.log)
const { token } = await info()
const headers = { 'X-LP-Session': token, 'Content-Type': 'application/json' }
const resources = await (await fetch(url + '/api/v1/resources', { headers })).json()
assert.ok(
  resources.roots.some((r) => r.path === resolve(home, 'output')),
  'Only shut down the test service',
)
try {
  assert.ok(initial.log.includes(url))
  assert.equal((await fetch(url)).status, 200)
  assert.notEqual((await run(port, resolve(home, 'other'))).exit, 0, 'port conflict must fail')
  assert.notEqual((await run(await localPort())).exit, 0, 'home lock must fail')
  assert.equal((await info()).token, token)
  assert.equal((await (await fetch(url + '/api/v1/runs', { headers })).json()).total, 0)
} finally {
  const r = await fetch(url + '/api/v1/service/shutdown', {
    method: 'POST',
    headers,
    body: JSON.stringify({ confirm: true, ids: [] }),
  })
  assert.equal(r.status, 202)
  await waitUntil(async () => {
    try {
      await info()
      return false
    } catch {
      return true
    }
  }, 18000)
}
console.log(
  'PASS Windows launcher, Unicode path, fresh API, port and home collisions, explicit shutdown',
  port,
)
