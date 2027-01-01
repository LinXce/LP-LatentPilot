// A redraw-on-pan Canvas2D baseline. Includes wires and five rows per node,
// without an editable widget overlay, accessibility tree, input or hit testing.
export function createLayer(nodes) {
  const layer = document.createElement('canvas')
  layer.width = innerWidth
  layer.height = innerHeight
  document.querySelector('#app').append(layer)
  const c = layer.getContext('2d')
  let visible = []
  function paint({ x, y, zoom: z }) {
    c.resetTransform()
    c.clearRect(0, 0, layer.width, layer.height)
    c.translate(x, y)
    c.scale(z, z)
    c.font = '13px Segoe UI'
    visible = nodes.filter(
      ({ position: p }) =>
        p.x * z + x < innerWidth + 120 &&
        p.y * z + y < innerHeight + 120 &&
        (p.x + 222) * z + x > -120 &&
        (p.y + 172) * z + y > -120,
    )
    for (const { position: p, id } of visible) {
      if (Number(id) % 10) {
        c.beginPath()
        c.moveTo(p.x - 124, p.y + 86)
        c.bezierCurveTo(p.x - 62, p.y + 86, p.x - 62, p.y + 86, p.x, p.y + 86)
        c.strokeStyle = '#73beba'
        c.stroke()
      }
      c.beginPath()
      c.roundRect(p.x, p.y, 222, 172, 10)
      c.fillStyle = '#262b36'
      c.fill()
      c.strokeStyle = '#404552'
      c.stroke()
      c.fillStyle = '#eee'
      c.fillText('训练组件 ' + id, p.x + 10, p.y + 22)
      for (const delta of [0, 222]) {
        c.beginPath()
        c.arc(p.x + delta, p.y + 86, 3, 0, 2 * Math.PI)
        c.fill()
      }
      if (z >= 0.48)
        for (let k = 0; k < 5; k++) {
          const top = p.y + 32 + k * 26
          c.fillStyle = '#1c2029'
          c.fillRect(p.x + 10, top, 202, 22)
          c.fillStyle = '#eee'
          c.fillText('参数 ' + k, p.x + 14, top + 15)
          c.fillText(String(k + 10), p.x + 192, top + 15)
        }
    }
  }
  return { paint, visible: () => visible, unmount: () => layer.remove() }
}
