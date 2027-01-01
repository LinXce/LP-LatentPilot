import assert from 'node:assert/strict'

export async function splitOperatorNodes(page) {
  const button = (name) => page.getByRole('button', { name, exact: true })
  const block = (kind) => page.locator('.block.' + kind)
  const pick = (kind) => block(kind).locator('header strong').click()
  const field = (k) => page.locator('[id="in-' + k + '"]')
  const openParts = async () => {
    const panel = page.locator('.module-bar [aria-expanded]')
    if ((await panel.getAttribute('aria-expanded')) === 'false') await panel.click()
  }
  const split = async (kind) => {
    await openParts()
    await page.locator('[data-module="' + kind + '"]').click()
    await block(kind).waitFor()
  }
  await pick('runtime')
  await button('拆出融合算子').click()
  await block('kernels').waitFor()
  if ((await field('runtime.kernel_profile').getAttribute('aria-checked')) !== 'true')
    await field('runtime.kernel_profile').click()
  assert.equal(await field('runtime.kernel_profile').getAttribute('aria-checked'), 'true')
  await button('全部拆分').click()
  for (const kind of ['lora_kernel', 'int8_kernel', 'attention_kernel', 'ffn_kernel', 'norm_kernel'])
    await block(kind).waitFor()
  await pick('runtime')
  await split('transfer')
  await pick('optimizer')
  await split('muon_kernel')
}
