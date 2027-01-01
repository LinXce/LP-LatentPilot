import assert from 'node:assert/strict'
import { withPage } from './with-engine.mjs'
await withPage(async (page) => {
  const check = async (tag) => {
    await page.waitForTimeout(140)
    const result = await page.locator('.stage').evaluate((stage) => {
      const cards = [...stage.querySelectorAll('.block')].map((el) => ({
        id: el.dataset.node,
        box: el.getBoundingClientRect(),
      }))
      const hits = new Set()
      for (const el of stage.querySelectorAll(
        '.block.output,.block.new_lora,.block.statistics,.block.plan_preview,.block.comparison',
      )) {
        const props = el.querySelector('.properties')?.getBoundingClientRect()
        if (!props) continue
        for (const label of el.querySelectorAll('.pin.in:not(.part) span')) {
          const b = label.getBoundingClientRect()
          if (b.width && b.bottom > props.top && b.right > props.left)
            hits.add(el.dataset.node + ' ' + label.textContent + ' overlaps controls')
        }
      }
      for (const edge of stage.querySelectorAll('g[data-edge]')) {
        const [u, , v] = edge.dataset.edge.split(':')
        const path = edge.querySelector('path')
        const length = path.getTotalLength(),
          matrix = path.getScreenCTM()
        for (let i = 0; i <= 100; i++) {
          const { x, y } = path.getPointAtLength((i * length) / 100).matrixTransform(matrix)
          for (const { id, box: b } of cards) {
            if (id !== u && id !== v && x >= b.left && x <= b.right && y >= b.top && y <= b.bottom)
              hits.add(u + '→' + v + ' intersects ' + id)
          }
        }
      }
      return { count: cards.length, hits: [...hits] }
    })
    await page.screenshot({ path: 'local/layout-' + tag + '.png' })
    console.log(tag, JSON.stringify(result))
    return result
  }
  const errors = []
  for (const [name, tag] of [
    ['MOSS · 训练中采样', '16gb'],
    ['Anima Base · 分层 LoRA', 'anima'],
    ['Krea 2 RAW · 分层 LoRA', 'krea2'],
    ['MOSS · 50 轮', 'muon'],
    ['MOSS · 512 试训', 'ultra-vram'],
    ['MOSS SFT · 50 轮', 'sft'],
    ['MOSS · INT8 测速', 'speed'],
    ['从已有保存点继续', 'resume'],
    ['LoRA 与 LoKr 对照', 'compare'],
    ['MOSS 分件训练', 'components'],
    ['数据处理与预览', 'preview'],
    ['MOSS 损失与时间步', 'strategy'],
    ['新建 LoRA · 分层训练', 'new-lora'],
    ['分组 LoRA · ATTN 与 FFN', 'groups'],
    ['批次规划 · Token 预算', 'budget'],
    ['实验对比 · Rank 与验证集', 'experiments'],
  ]) {
    await page.locator('.flowname').click()
    await page.locator('.file-menu').getByRole('button', { name, exact: true }).click()
    await page.locator('.page-tab[aria-selected=true]').getByText(name, { exact: true }).waitFor()
    if (['anima', 'krea2', 'muon', 'sft'].includes(tag)) {
      const select = page.locator('.block.runtime .vram-select')
      for (const id of ['g24', 'g16', 'g8', 'g4']) {
        await select.selectOption(id)
        assert.equal(await select.inputValue(), id)
        errors.push(...(await check(tag + '-' + id)).hits)
      }
      await select.selectOption('restore')
    }
    const value = await check(tag)
    assert.ok(value.count >= (tag === 'preview' ? 6 : 7))
    errors.push(...value.hits)
    if (tag === '16gb') {
      await page.locator('[title=自动排布]').click()
      errors.push(...(await check('auto')).hits)
    }
  }
  assert.deepEqual(errors, [])
  console.log(
    'PASS template connections, four runtime tiers per family and auto-arranged sampling workflow',
  )
})
