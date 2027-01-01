import type { Progress } from './protocol.ts'

// Streams, sparse traces and paged graph history share the same window.
export const metricWindowSize = 1000

export type Mark = Pick<Progress, 'seq' | 'step' | 'gradient_layers'>
export type Traces = { validation: Progress[]; gradients: Mark[]; latest?: Progress }
export function emptyTraces(): Traces {
  return { validation: [], gradients: [] }
}

export function compactPoint<T extends Progress>(row: T): Omit<T, 'gradients'> {
  if (!row.gradients) return row
  const { gradients, ...info } = row
  return { ...info, gradient_layers: gradients.layers.length }
}

export function appendTraces(previous: Traces, rows: Progress[]): Traces {
  const valid = rows.filter((p) => p.validation_loss != null)
  const grad = rows.filter((p) => p.gradients?.layers.length || p.gradient_layers)
  if (!valid.length && !grad.length) return previous
  return {
    validation: valid.length
      ? [...previous.validation, ...valid.map(compactPoint)].slice(-metricWindowSize)
      : previous.validation,
    gradients: grad.length
      ? [
          ...previous.gradients,
          ...grad.map((p) => ({
            step: p.step,
            seq: p.seq,
            gradient_layers: p.gradient_layers ?? p.gradients!.layers.length,
          })),
        ].slice(-metricWindowSize)
      : previous.gradients,
    latest: grad.at(-1) ?? previous.latest,
  }
}

export function historyWindow(result: { events: Progress[]; previous?: Partial<Traces> }) {
  const rows = result.events
  const traces = appendTraces({ ...emptyTraces(), ...result.previous }, rows)
  return { points: rows.map(compactPoint), traces }
}
