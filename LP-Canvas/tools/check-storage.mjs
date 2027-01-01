import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'

await withPage(async (page, server) => {
  const root = resolve(server.home, 'cache', 'encoding')
  execFileSync(
    process.env.LP_PYTHON,
    [
      '-I',
      '-B',
      '-X',
      'utf8',
      '-c',
      String.raw`
import numpy as np
import sys, os, time
from pathlib import Path
from safetensors.numpy import save_file
from lp_trainer.files import sha256,write_json
base=Path(sys.argv[1])
for i,kind in enumerate(("latents","text","mask"),1):
    path=base/kind
    path.mkdir(parents=True,exist_ok=True)
    key=str(i)*64
    file=path/(key+".safetensors")
    arr=np.ones((2**(18-i),),dtype=np.float32)
    save_file({kind:arr},file,metadata={"key": key})
    meta=file.with_suffix(".json")
    write_json(meta,{"key":key,"run_id":"shared","shape":list(arr.shape),
        "dtype":"torch.float32","sha256":sha256(file)})
    old=time.time()-45*86400
    if i!=3:
        os.utime(file,(old,old))
        os.utime(meta,(old,old))
(base.parent/"models").mkdir()
(base.parent/"models"/"keep").write_bytes(b"x"*100000)
`,
      root,
    ],
    { windowsHide: true },
  )
  const file = (kind, i) => resolve(root, kind, String(i).repeat(64) + '.safetensors')
  const button = (name) => page.getByRole('button', { name, exact: true })
  let scans = 0
  page.on('request', (r) => {
    if (r.url().endsWith('/storage')) scans++
  })
  await button('设置').click()
  assert.equal(scans, 0)
  await page.getByRole('tab', { name: '存储空间' }).click()
  await button('预览清理').waitFor()
  assert.equal(scans, 1)
  await page.screenshot({ path: 'local/storage.png' })
  await button('预览清理').click()
  const review = page.getByRole('dialog', { name: '清理预览' })
  await review.getByText(/2 组缓存/).waitFor()
  await page.keyboard.press('Escape')
  await review.waitFor({ state: 'hidden' })
  assert.ok(existsSync(file('latents', 1)))
  await page.getByRole('checkbox', { name: '文本编码' }).uncheck()
  await button('预览清理').click()
  await review.getByText(/1 组缓存/).waitFor()
  await button('确认清理').click()
  await page.getByText(/已清理 1 组缓存/).waitFor()
  assert.ok(!existsSync(file('latents', 1)))
  assert.ok(existsSync(file('text', 2)) && existsSync(file('mask', 3)))
  assert.ok(existsSync(resolve(root, '../models/keep')))
  await page.getByRole('tab', { name: '外观' }).click()
  await button('深色主题').click()
  await page.locator('html[data-theme="dark"]').waitFor()
  await page.getByRole('tab', { name: '存储空间' }).click()
  await button('预览清理').waitFor()
  await page.setViewportSize({ width: 360, height: 720 })
  await page.screenshot({ path: 'local/storage-dark.png' })
  for (const selector of ['.menu-tabs', '.settings-panel', '.storage']) {
    assert.ok(
      await page
        .locator('.settings-dialog ' + selector)
        .evaluate((e) => e.scrollWidth <= e.clientWidth + 1),
      selector,
    )
  }
  console.log('PASS storage totals, cancel, selected encodings only, age protection and compact settings')
})
