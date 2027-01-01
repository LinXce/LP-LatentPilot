import { resolve } from 'node:path'
import { readFile, mkdir, mkdtemp } from 'node:fs/promises'
import assert from 'node:assert/strict'
const wait = (ms) => new Promise((done) => setTimeout(done, ms))
export async function waitUntil(fn, timeout = 120000) {
  const end = Date.now() + timeout
  let value
  while (Date.now() < end) {
    value = await fn()
    if (value) return value
    await wait(200)
  }
  throw Error('Timed out waiting for run')
}
export async function tinyConfig(dir = process.env.LP_FIXTURE) {
  if (!dir) throw Error('Set LP_FIXTURE to a generated tiny_pipeline test directory')
  const cfg = await readFile(resolve(dir, 'run.toml'), 'utf8')
  if (!cfg.includes('device = "cpu"') || !cfg.includes('parent = "runs"'))
    throw Error('Expected an isolated tiny CPU fixture')
  return cfg
}
export async function fixture() {
  const dir = process.env.LP_FIXTURE
  const cfg = await tinyConfig(dir)
  const home = await mkdtemp(resolve('local', 'qa-run-'))
  const output = resolve(home, 'output')
  await mkdir(output)
  const args = ['--imports', dir, '--models', resolve(dir, 'model'), '--data', resolve(dir, 'data')]
  const native = cfg.replace('parent = "runs"', 'parent = "' + output.replaceAll('\\', '/') + '"')
  return { native, home, args }
}
// Pre-revision engines expose their actual field tables only via /catalog.
export async function legacyCatalog(page, ...missing) {
  const caps = '**/api/v1/capabilities'
  const catalog = '**/api/v1/catalog?*'
  const fetched = new Set()
  let advertised
  const oldCapabilities = async (route) => {
    const response = await route.fetch()
    const json = await response.json()
    delete json.catalog_revisions
    advertised = new Set(json.components.compatibility.map((p) => p.base_model + '/' + p.adapter))
    await route.fulfill({ response, json })
  }
  const oldCatalog = async (route) => {
    const response = await route.fetch()
    const json = await response.json()
    fetched.add(json.base_model + '/' + json.adapter)
    for (const key of missing) delete json.fields[key]
    await route.fulfill({ response, json })
  }
  await page.route(caps, oldCapabilities)
  await page.route(catalog, oldCatalog)
  return async () => {
    await page.unroute(caps, oldCapabilities)
    await page.unroute(catalog, oldCatalog)
    assert.deepEqual(fetched, advertised)
  }
}
export async function http(server) {
  const url = server.url + '/api/v1'
  const { token } = await (await fetch(url + '/session', { headers: { 'X-LP-Canvas': '1' } })).json()
  async function api(path, body = undefined, expected = undefined) {
    const r = await fetch(url + path, {
      headers: { 'X-LP-Session': token, 'Content-Type': 'application/json' },
      method: body === undefined ? 'GET' : 'POST',
      body: JSON.stringify(body),
    })
    const t = await r.text()
    if (expected ? expected !== r.status : !r.ok) throw Error(r.status + ' ' + path + ' ' + t.slice(0, 260))
    return JSON.parse(t)
  }
  async function work(native) {
    const base = (await api('/resources')).roots.find((x) => x.role === 'imports')?.ref
    const flow = await api('/workflows/import', { native, base })
    const target = flow.target
    const id = (await api('/checks', { flow, target })).id
    const item = await waitUntil(async () => {
      const x = await api('/checks/' + id)
      return x.state !== 'checking' && x
    })
    assert.equal(item.state, 'ready', JSON.stringify(item.error))
    return { request_id: crypto.randomUUID(), check_id: id, flow, target, allow_download: false }
  }
  return { api, work }
}
export async function loadNative(page, native, relative = true) {
  await page.locator('.flowname').click()
  await page.getByText('导入原生配置', { exact: true }).click()
  await page.getByLabel('原生配置', { exact: true }).fill(native)
  if (relative) {
    await page.locator('[id=in-imports]').click()
    await page.locator('.path-list button').first().click()
    await page.getByRole('button', { name: '选用当前目录', exact: true }).click()
  }
  await page.getByText('转为工作流').click()
  await page.locator('[data-node=runtime]').waitFor()
}
export async function submitNative(page, native, relative = true) {
  const button = page.getByRole('button', { name: '排队运行', exact: true })
  await loadNative(page, native, relative)
  await page.locator('.topbar .primary').click()
  await button.waitFor({ timeout: 120000 })
  await button.click()
  await page.locator('.run-body').waitFor()
}
