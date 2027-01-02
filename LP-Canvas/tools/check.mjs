import { spawnSync } from 'node:child_process'
import { mkdir } from 'node:fs/promises'
import { tinyConfig } from './flows.mjs'
import { resolve } from 'node:path'

// Synthetic CPU fixtures only. Real model tests require their own explicit manifest.
const checks = [
  'check-editor',
  'check-gestures',
  'check-inspector',
  'check-simple-config',
  'check-resizing',
  'check-parameters',
  'check-parameter-modes',
  'check-card-details',
  'check-muon',
  'check-optimizers',
  'check-operators',
  'check-moss-options',
  'check-fp8',
  'check-storage',
  'check-acceleration',
  'check-tuning-policy',
  'check-batch-choices',
  'check-batch-advice',
  'check-host-memory',
  'check-operator-families',
  'check-slider',
  'check-training-stages',
  'check-dora',
  'check-structured',
  'check-low-vram',
  'check-parameter-panel',
  'check-node-actions',
  'check-close',
  'check-updates',
  'check-prepare',
  'check-conflict-focus',
  'check-training-choices',
  'check-training-choice-source',
  'check-projection-fix',
  'check-batch-training',
  'check-trial',
  'check-results',
  'check-metric-switches',
  'check-menu',
  'check-workflow-picker',
  'check-workflow-pages',
  'check-workflow-menu',
  'check-workflow-versions',
  'check-workflow-files',
  'check-workflow-links',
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
  'check-language',
  'check-queue-order',
  'check-queue',
  'check-monitor',
  'check-stop',
  'check-stages',
  'check-restart',
  'check-shutdown',
  'check-artifacts',
  'check-output-files',
  'check-history-delete',
  'check-workflow-tools',
  'check-history',
  'check-live',
  'check-presets',
  'check-prompts',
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
  'check-multiresolution',
  'check-data-schedule',
  'check-library',
  'check-gallery',
  'check-adjustments',
  'check-tuning',
  'check-resource-form',
  'check-library-order',
  'check-agent',
  'check-collections',
  'check-model-manager',
  'check-model-quantize',
  'check-lora',
  'check-groups',
  'check-rank-budget',
  'check-budget',
  'check-experiments',
  'check-dense',
  'check-layout',
  'check-file',
  'check-compat',
  'check-logpages',
  'check-curves-reuse',
  'check-insights',
]
if (process.platform === 'win32') checks.push('check-launcher')
const pick = process.argv.slice(2)
if (pick.some((name) => !checks.includes(name))) throw Error('Unknown check')
const suite = pick.length ? pick : checks
await mkdir('local', { recursive: true })
if (
  suite.some(
    (name) =>
      !['check-file', 'check-gestures', 'check-inspector', 'check-simple-config', 'check-catalog'].includes(
        name,
      ),
  ) &&
  !process.env.LP_PYTHON
)
  throw Error('Set LP_PYTHON to a service interpreter')
// Fail early on a full run. Direct and partial runs check the same input in fixture().
if (!pick.length) await tinyConfig()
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
