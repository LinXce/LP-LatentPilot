import { useMessages, type Locale, type Messages } from './core.ts'
import { useDiagnostics } from './engine.ts'
import nodes from './en/nodes.json' with { type: 'json' }
import parameters from './en/parameters.json' with { type: 'json' }
import help from './en/help.json' with { type: 'json' }
import monitor from './en/monitor.json' with { type: 'json' }
import common from './en/common.json' with { type: 'json' }
import flow from './en/flow.json' with { type: 'json' }
import ui from './en/ui.json' with { type: 'json' }
import prompts from './en/prompts.json' with { type: 'json' }
import weights from './en/weights.json' with { type: 'json' }
import library from './en/library.json' with { type: 'json' }
import run from './en/run.json' with { type: 'json' }
import service from './en/service.json' with { type: 'json' }
import validation from './en/validation.json' with { type: 'json' }

// Shared by the canvas, handbook generator and language coverage tests.
export const english: Messages = Object.assign(
  Object.create(null),
  nodes,
  parameters,
  help,
  monitor,
  common,
  flow,
  ui,
  prompts,
  weights,
  library,
  run,
  service,
  validation,
)

export function useEnglish(read: () => Locale) {
  useMessages(read, english)
  useDiagnostics(service, validation)
}
