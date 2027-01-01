import { createElement as el, memo } from 'react'
import { createRoot } from 'react-dom/client'
import { flushSync } from 'react-dom'
import { ReactFlow, Handle, Position } from '@xyflow/react'
import '@xyflow/react/dist/style.css'

const box = memo(({ id }) =>
  el(
    'div',
    { className: 'tile' },
    el(Handle, { type: 'target', position: Position.Left }),
    el('strong', null, '训练组件 ' + id),
    ...Array.from({ length: 5 }, (_, i) =>
      el('div', { className: 'row', key: i }, el('span', null, '参数 ' + i), el('output', null, i + 10)),
    ),
    el(Handle, { type: 'source', position: Position.Right }),
  ),
)
const nodeTypes = { tile: box }
export function react(nodes, edges, culling) {
  const app = createRoot(document.getElementById('app'))
  function paint(viewport) {
    flushSync(() =>
      app.render(
        el(
          'main',
          null,
          el(ReactFlow, {
            nodeTypes,
            nodes,
            edges,
            viewport,
            minZoom: 0.1,
            maxZoom: 3,
            onlyRenderVisibleElements: culling,
          }),
        ),
      ),
    )
  }
  return { paint, unmount: () => app.unmount() }
}
