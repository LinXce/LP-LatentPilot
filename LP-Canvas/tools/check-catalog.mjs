// A disposable entry imports the same JSON with the real app's Vite config.
// No service, model files, production dist directory or network access needed.
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { build, createServer } from 'vite'
import { browser } from './chrome.mjs'
import { localPort } from './with-engine.mjs'

const project = fileURLToPath(new URL('../', import.meta.url))
const source = await readFile(resolve(project, 'src/catalog.json'), 'utf8')
const original = JSON.parse(source)
const sourceBytes = Buffer.byteLength(source)
await mkdir('local', { recursive: true })
const root = await mkdtemp(resolve('local', 'catalog-check-'))
const target = resolve(root, 'src/catalog.json')
const options = {
  root,
  configFile: resolve(project, 'vite.config.ts'),
  cacheDir: resolve(root, 'cache'),
  logLevel: 'error',
  optimizeDeps: { noDiscovery: true },
}
await mkdir(resolve(root, 'src'))
await writeFile(target, source)
await writeFile(
  resolve(root, 'index.html'),
  '<meta charset="utf-8"><script type="module" src="./src/probe.js"></script>',
)
await writeFile(
  resolve(root, 'src/probe.js'),
  `
  import data, * as named from './catalog.json' with { type: 'json' }
  const rows = Object.values(data.catalogs)
  window.probe = {
    text: JSON.stringify(data),
    sameExports: Object.keys(data).every(k => named[k] === data[k]),
    isolated: new Set(rows.map(row => row.fields.schema_version)).size === rows.length,
  }
`,
)

const outDir = resolve(root, 'site')
const built = await build({ ...options, build: { outDir } })
const scripts = built.output.filter((x) => x.type === 'chunk')
assert.equal(scripts.length, 1)
const bundleBytes = Buffer.byteLength(scripts[0].code)
assert.ok(bundleBytes < sourceBytes)
const chrome = await browser()
let site
try {
  const page = await chrome.newPage()
  page.setDefaultTimeout(8000)
  async function verify(url, expected) {
    await page.goto(url)
    const probe = await page.evaluate(() => window.probe)
    assert.ok(probe.sameExports && probe.isolated)
    const actual = JSON.parse(probe.text)
    for (const [key, catalog] of Object.entries(expected.catalogs)) {
      assert.deepEqual(actual.catalogs[key], catalog, key)
    }
    assert.ok(probe.text === JSON.stringify(expected), 'Snapshot content or key order differs')
  }

  await verify(pathToFileURL(resolve(outDir, 'index.html')).href, original)
  const port = await localPort()
  site = await createServer({
    ...options,
    server: { host: '127.0.0.1', port, strictPort: true, hmr: false, watch: null },
  })
  await site.listen()
  const url = 'http://127.0.0.1:' + port
  const request = page.waitForResponse((r) => new URL(r.url()).pathname === '/src/catalog.json')
  await verify(url, original)
  const devBytes = (await (await request).body()).length
  assert.ok(devBytes < sourceBytes)

  const modified = structuredClone(original)
  modified.capabilities.note = '中文\n引号 " 和反斜线 \\，分隔符 ":"，对象 ":{"，换行 \u2028 及 \u2029'
  for (const version of [modified, { ...modified, future: 'extra top-level export' }]) {
    await writeFile(target, JSON.stringify(version))
    site.moduleGraph.invalidateAll()
    await verify(url, version)
  }
  console.log(
    'PASS file:// and Vite development, ordered JSON, named exports, independent fields, escapes, unknown shape',
  )
  console.log({ pairs: Object.keys(original.catalogs).length, sourceBytes, bundleBytes, devBytes })
} finally {
  await chrome.close()
  await site?.close()
}
