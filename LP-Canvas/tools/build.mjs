import { parseArgs } from 'node:util'
import { createHash } from 'node:crypto'
import { readdir, readFile, writeFile } from 'node:fs/promises'
import { join, relative } from 'node:path'
import { build } from 'vite'

// Keep each entry self-contained. A shared module graph would break the
// offline file:// editor and could pull the editor runtime into the monitor.
const {
  values: { outDir },
} = parseArgs({ options: { outDir: { type: 'string', default: 'dist' } } })

// This receipt stays on the build host. Both packagers compare file contents,
// so copying the checkout or restoring timestamps cannot mask a stale editor.
async function list(root) {
  const entries = await readdir(root, { recursive: true, withFileTypes: true })
  return entries
    .filter((entry) => entry.isFile())
    .map((entry) => join(entry.parentPath, entry.name).replaceAll('\\', '/'))
}
async function checksums(names) {
  const rows = {}
  for (const name of names.sort()) {
    rows[name] = createHash('sha256')
      .update(await readFile(name))
      .digest('hex')
  }
  return rows
}
async function inputs() {
  const files = [
    ...(await list('src')),
    ...(await list('public')),
    'index.html',
    'monitor.html',
    'package.json',
    'package-lock.json',
    'tools/build.mjs',
    'tools/catalogPlugin.ts',
    'vite.config.ts',
  ]
  return createHash('sha256')
    .update(JSON.stringify(await checksums(files)))
    .digest('hex')
}
const source = await inputs()
await build({ build: { outDir } })
await build({
  build: {
    outDir,
    emptyOutDir: false,
    copyPublicDir: false,
    rollupOptions: { input: 'monitor.html' },
  },
})
if (source !== (await inputs())) throw Error('Canvas sources changed during the build. Build again.')
const entries = await checksums(await list(outDir))
const files = Object.fromEntries(
  Object.entries(entries).map(([path, hash]) => [relative(outDir, path).replaceAll('\\', '/'), hash]),
)
await writeFile(join(outDir, '.lp-build.json'), JSON.stringify({ source, files }) + '\n')
