import { spawnSync } from 'node:child_process'
import { mkdir, readFile } from 'node:fs/promises'
import { resolve } from 'node:path'

// Synthetic CPU fixtures only. Real model tests require their own explicit manifest.
const checks = [
  'check-editor',
  'check-resizing',
  'check-parameters',
  'check-parameter-modes',
  'check-card-details',
  'check-muon',
  'check-optimizers',
  'check-operators',
  'check-acceleration',
  'check-operator-families',
  'check-low-vram',
  'check-parameter-panel',
  'check-node-actions',
  'check-close',
  'check-prepare',
  'check-results',
  'check-menu',
  'check-workflow-picker',
  'check-workflow-pages',
  'check-workflow-menu',
  'check-workflow-files',
  'check-workflow-location',
  'check-catalog',
  'check-models',
  'check-manual',
  'check-wires',
  'check-checks',
  'check-quick-run',
  'check-input-guards',
  'check-retry',
  'check-engine-version',
  'check-progress',
  'check-offline',
  'check-queue-order',
  'check-queue',
  'check-monitor',
  'check-stop',
  'check-stages',
  'check-restart',
  'check-shutdown',
  'check-artifacts',
  'check-history',
  'check-live',
  'check-presets',
  'check-forecast',
  'check-trials',
  'check-sampling',
  'check-weights',
  'check-recovery',
  'check-extend',
  'check-branches',
  'check-workspace',
  'check-modules',
  'check-megapixels',
  'check-library',
  'check-gallery',
  'check-storage',
  'check-tuning',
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
  'check-insights',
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
  suite.includes('check-parameter-modes') ||
  suite.includes('check-tuning') ||
  suite.includes('check-card-details') ||
  suite.includes('check-muon') ||
  suite.includes('check-optimizers') ||
  suite.includes('check-operators') ||
  suite.includes('check-acceleration') ||
  suite.includes('check-operator-families') ||
  suite.includes('check-low-vram') ||
  suite.includes('check-prepare') ||
  suite.includes('check-quick-run') ||
  suite.includes('check-input-guards') ||
  suite.includes('check-retry') ||
  suite.includes('check-engine-version') ||
  suite.includes('check-results') ||
  suite.includes('check-monitor') ||
  suite.includes('check-live') ||
  suite.includes('check-presets') ||
  suite.includes('check-forecast') ||
  suite.includes('check-trials') ||
  suite.includes('check-sampling') ||
  suite.includes('check-weights') ||
  suite.includes('check-recovery') ||
  suite.includes('check-extend') ||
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
