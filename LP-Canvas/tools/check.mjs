import { spawnSync } from 'node:child_process'
import { mkdir, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'

// Synthetic CPU fixtures only. Real model tests require their own explicit manifest.
const checks = [
  'check-editor',
  'check-parameters',
  'check-muon',
  'check-operators',
  'check-low-vram',
  'check-parameter-panel',
  'check-node-actions',
  'check-close',
  'check-prepare',
  'check-results',
  'check-menu',
  'check-catalog',
  'check-models',
  'check-manual',
  'check-wires',
  'check-checks',
  'check-offline',
  'check-queue',
  'check-monitor',
  'check-stop',
  'check-stages',
  'check-restart',
  'check-shutdown',
  'check-artifacts',
  'check-history',
  'check-branches',
  'check-workspace',
  'check-modules',
  'check-megapixels',
  'check-library',
  'check-resource-form',
  'check-library-order',
  'check-agent',
  'check-collections',
  'check-lora',
  'check-groups',
  'check-budget',
  'check-experiments',
  'check-dense',
  'check-layout',
  'check-file',
  'check-compat',
  'check-logpages',
]
if (process.platform === 'win32') checks.push('check-launcher')
const pick = process.argv.slice(2)
if (pick.some((name) => !checks.includes(name))) throw Error('Unknown check')
const suite = pick.length ? pick : checks
await mkdir('local', { recursive: true })
if (suite.some((name) => !['check-file', 'check-catalog'].includes(name)) && !process.env.LP_PYTHON)
  throw Error('Set LP_PYTHON to a service interpreter')
if (
  !pick.length ||
  suite.includes('check-parameters') ||
  suite.includes('check-muon') ||
  suite.includes('check-operators') ||
  suite.includes('check-low-vram') ||
  suite.includes('check-prepare') ||
  suite.includes('check-results') ||
  suite.includes('check-monitor') ||
  suite.includes('check-logpages') ||
  suite.includes('check-modules') ||
  suite.includes('check-megapixels') ||
  suite.includes('check-library') ||
  suite.includes('check-resource-form') ||
  suite.includes('check-agent') ||
  suite.includes('check-collections') ||
  suite.includes('check-budget') ||
  suite.includes('check-experiments') ||
  suite.includes('check-groups') ||
  suite.includes('check-lora')
) {
  if (!process.env.LP_FIXTURE) throw Error('Set LP_FIXTURE to a tiny CPU fixture directory')
  const cfg = await readFile(resolve(process.env.LP_FIXTURE, 'run.toml'), 'utf8')
  if (!cfg.includes('device = "cpu"') || !cfg.includes('parent = "runs"'))
    throw Error('Expected an isolated tiny CPU fixture')
}
for (const name of suite) {
  console.log('Running ' + name)
  const result = spawnSync(process.execPath, [resolve('tools', name + '.mjs')], {
    windowsHide: true,
    stdio: 'inherit',
  })
  if (result.error) throw result.error
  if (result.status !== 0) process.exit(result.status || 1)
}
console.log('Passed ' + suite.length + ' checks')
