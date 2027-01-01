import { createApp, defineComponent, h, markRaw, ref, nextTick } from 'vue'
import { VueFlow, Handle, Position } from '@xyflow/vue'
import '@xyflow/vue/dist/style.css'
import { createLayer } from './canvas.js'
import { react } from './react.js'
import './style.css'
const tick = () => new Promise((resolve) => requestAnimationFrame(resolve))
const shape = (i, full = true) => [
  h('strong', '训练组件 ' + i),
  ...(full
    ? Array.from({ length: 5 }, (_, k) =>
        h('div', { class: 'row' }, [h('span', '参数 ' + k), h('output', k + 10)]),
      )
    : []),
]
const Box = markRaw(
  defineComponent({
    props: ['id'],
    setup: (p) => () =>
      h('div', { class: 'tile' }, [
        h(Handle, { type: 'target', position: Position.Left }),
        ...shape(p.id),
        h(Handle, { type: 'source', position: Position.Right }),
      ]),
  }),
)
const types = { tile: Box }
window.measure = async function (count, mode, z) {
  const start = performance.now()
  const nodes = Array.from({ length: count }, (_, i) => ({
    id: String(i),
    position: { x: (i % 10) * 346, y: Math.floor(i / 10) * 220 },
    width: 222,
    height: 172,
    type: 'tile',
    data: {},
  }))
  const edges = nodes.flatMap((n, i) =>
    i % 10 ? [{ id: 'e' + i, source: String(i - 1), target: n.id }] : [],
  )
  const view = ref({ x: 0, y: 0, zoom: z })
  const mount = ref(true)
  let frame = 0
  function stage() {
    const { x, y, zoom } = view.value
    const small = mode === 'visible-dom' && zoom < 0.48
    const visible = nodes.filter(
      (n) =>
        n.position.x * zoom + x < innerWidth + 120 &&
        n.position.y * zoom + y < innerHeight + 120 &&
        (n.position.x + 222) * zoom + x > -120 &&
        (n.position.y + 172) * zoom + y > -120,
    )
    const kids = visible.map(({ position: p, id }) =>
      h(
        'div',
        {
          class: 'tile absolute',
          key: id,
          style: {
            transform: 'translate(' + p.x + 'px,' + p.y + 'px)',
          },
        },
        [h('i'), ...shape(id, !small), h('i')],
      ),
    )
    const paths = visible
      .filter((n) => Number(n.id) % 10)
      .map(({ position: p, id }) =>
        h('path', {
          key: id,
          d: 'M' + (p.x - 124) + ' ' + (p.y + 86) + 'c62 0 62 0 124 0',
          stroke: '#73beba',
          fill: 'none',
        }),
      )
    return h(
      'div',
      {
        style: {
          transformOrigin: '0 0',
          transform: 'translate(' + x + 'px,' + y + 'px) scale(' + zoom + ')',
        },
      },
      [h('svg', { style: 'position:absolute;overflow:visible;width:1px;height:1px' }, paths), ...kids],
    )
  }
  const other =
    mode === 'canvas'
      ? createLayer(nodes)
      : mode.startsWith('react')
        ? react(nodes, edges, mode === 'react-cull')
        : null
  const app =
    other ??
    createApp({
      render: () =>
        h(
          'main',
          mount.value
            ? [
                mode.startsWith('visible')
                  ? stage()
                  : h(VueFlow, {
                      nodes,
                      edges,
                      nodeTypes: types,
                      onlyRenderVisibleElements: mode === 'flow-cull',
                      viewport: view.value,
                      minZoom: 0.1,
                      maxZoom: 3,
                      defaultViewport: view.value,
                    }),
              ]
            : [],
        ),
    })
  if (other) other.paint(view.value)
  else app.mount('#app')
  await nextTick()
  await tick()
  await tick()
  await tick()
  const init = performance.now() - start
  const tiles = other?.visible?.().length ?? document.querySelectorAll('.tile').length
  if (!tiles) throw Error('no nodes')
  const samples = []
  let before = performance.now()
  for (; frame < 55; frame++) {
    view.value = { x: -frame * 3, y: Math.sin(frame / 10) * 44, zoom: z }
    if (other) other.paint(view.value)
    await nextTick()
    await tick()
    const now = performance.now()
    if (frame >= 5) samples.push(now - before)
    before = now
  }
  const p =
    mode === 'canvas'
      ? { left: view.value.x, top: view.value.y, width: z * 222 }
      : document.querySelector('.tile').getBoundingClientRect()
  const number =
    mode === 'canvas' ? 0 : Number(document.querySelector('.tile strong').textContent.split(' ').at(-1))
  const first = nodes[number].position
  if (Math.abs(p.left - view.value.x - first.x * z) > 2 || Math.abs(p.top - view.value.y - first.y * z) > 2)
    throw Error('pan mismatch ' + mode + ' ' + p.left + ' / ' + view.value.x)
  if (Math.abs(p.width - z * 222) > 2) throw Error('scale mismatch ' + mode + ' ' + p.width + ' / ' + z)
  const endView = [p.left, p.top, p.width].map(Math.round)
  const dom = document.querySelectorAll('*').length
  samples.sort((a, b) => a - b)
  window.cleanup = () => app.unmount()
  return {
    count,
    z,
    mode,
    tiles,
    dom,
    init: Math.round(init),
    median: +samples[25].toFixed(2),
    p95: +samples[47].toFixed(2),
    endView,
  }
}
