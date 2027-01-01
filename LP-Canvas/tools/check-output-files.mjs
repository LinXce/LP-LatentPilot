// Only temporary records and placeholder files. No worker, model or shell action.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, rename, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { withPage } from './with-engine.mjs'
import { http } from './flows.mjs'

await mkdir('local', { recursive: true })
const home = await mkdtemp(resolve('local', 'output-files-'))
const script = String.raw`
import json,sys
from pathlib import Path
from PIL import Image, PngImagePlugin
from lp_service.store import Store, status
from lp_trainer import __version__
from lp_trainer.checkpoint import STATE_VERSION, payloads
from lp_trainer.identity import EXECUTION
from lp_trainer.files import sha256,write_json
store=Store(Path(sys.argv[1]))
store.pause(True)
ids=[]
for n in (1,2):
    cfg=dict(output=dict(name='同名测试',parent=str(store.home)),components=dict(base_model='moss_image_base',adapter='lora'),
             runtime=dict(device='cpu'),training=dict(batch_size=1),sample=dict(enabled=False))
    record=dict(target='train',documents=1,identity=dict(engine=__version__,data='test',config='test'),
                flow=dict(id='demo',name='工作流 '+str(n),revision=1,nodes=[],edges=[]),config=cfg,
                native='[training]',sources={},plan=dict(total_steps=12,steps_per_epoch=4,total_epochs=3),start_step=0)
    k=store.enqueue('fixture'+str(n),'test',record)
    ids.append(k)
    folder=store.home/('output-'+str(n))
    write_json(folder/'resolved.json',dict(run_id=k))
    (folder/'exports').mkdir()
    (folder/'config.toml').write_text(record['native'])
    (folder/'workflow.lpflow.json').write_text('{}')
    report=dict(status='stopped',issues=[],warnings=[],integrity='verified',documents=['config.toml','workflow.lpflow.json'],
                exports=[],checkpoints=[],samples=[dict(id='missing',step=2,path='samples/2.png',bytes=3,sha256='demo')])
    sample=folder/'samples/step_4-1-seed_42.png'
    sample.parent.mkdir()
    meta=PngImagePlugin.PngInfo()
    meta.add_text('lp_trainer',json.dumps(dict(run_id=k,step=4,seed=42,width=8,height=8)))
    Image.new('RGB',(8,8)).save(sample,pnginfo=meta)
    report['samples'].append(dict(id='preview',path='samples/'+sample.name,step=4,seed=42,index=0,
                                  bytes=sample.stat().st_size,sha256=sha256(sample)))
    for step in (4,8):
        out=folder/'exports'/f'weights-{step}.safetensors'
        out.write_bytes(b'test')
        report['exports'].append(dict(path='exports/'+out.name,id=f'weight{step}',step=step,sha256=sha256(out),bytes=4))
        point=folder/'checkpoints'/f'step_{step}'
        identity=dict(base_model='moss_image_base',adapter='lora',contract=dict(schema=1,model=1,adapter=1))
        values=dict(state_version=STATE_VERSION,step=step,ema=False,optimizer_name='adamw',run_id=k)
        meta=dict(**identity,version='test',environment={'torch':'test'},components={'dit':'test'},
                  execution=EXECUTION,settings='0'*64,data='1'*64)
        write_json(point/'state.json',dict(**values,identity=meta))
        files={}
        for name in payloads('adamw',False):
            file=point/name
            if name!='state.json':
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_bytes(b'test')
            files[name]=dict(size=file.stat().st_size,sha256=sha256(file))
        manifest=point/'manifest.json'
        write_json(manifest,dict(**identity,**values,files=files))
        report['checkpoints'].append(dict(path=f'checkpoints/step_{step}',id=f'state{step}',step=step,
                bytes=manifest.stat().st_size,sha256=sha256(manifest)))
    with store.connection(True) as db:
        status(db,k,'stopped',directory=str(folder),result=report)
print(json.dumps(ids))
`
const [first, second] = JSON.parse(
  execFileSync(process.env.LP_PYTHON, ['-I', '-B', '-X', 'utf8', '-c', script, home], {
    windowsHide: true,
    encoding: 'utf8',
  }),
)
const dir = resolve(home, 'output-1')
const moved = resolve(home, 'moved')
const state = resolve(dir, 'checkpoints/step_8/optimizer/adamw.safetensors')
await rename(dir, moved)
await withPage(
  async (page, server) => {
    const { api } = await http(server)
    const panel = page.locator('.run-panel')
    const body = panel.locator('.run-body')
    const choose = async (id) => {
      await panel.locator('[data-run="' + id + '"]').click()
      await body.and(page.locator('[data-current="' + id + '"]')).waitFor()
    }
    const tab = (name) => panel.locator('.run-head').getByRole('button', { name, exact: true }).click()
    const refresh = () => body.locator('[title="刷新产物"]').click()
    const screenshot = async (name) => {
      if (process.env.LP_LIGHT_TEST)
        await body.screenshot({ path: resolve(process.env.LP_LIGHT_TEST, name + '.png') })
      assert.equal(
        await body.locator('.artifacts').evaluate((e) => e.scrollWidth > e.clientWidth + 1),
        false,
      )
    }
    const writes = [],
      scans = []
    page.on('request', (req) => {
      if (req.method() === 'POST' && /\/runs\b|\/queue\b/.test(req.url())) writes.push(req.url())
      if (req.url().includes('/artifacts?check_files=true')) scans.push(req.url())
    })
    await page.locator('.panel-toggle').click()
    await panel.getByRole('button', { name: '展开监视器' }).click()
    await choose(first)
    assert.equal(scans.length, 0)
    await tab('产物')
    await body.getByText(/输出目录不可用/).waitFor()
    assert.equal(await body.locator('.artifact-item,.recent-result,.output-folder').count(), 0)
    assert.equal(await panel.locator('.trial-action').count(), 0)
    await screenshot('files-missing')
    await body.getByRole('button', { name: '查看快照' }).click()
    await body.getByText(/提交时的工作流.*工作流 1/).waitFor()
    await rename(moved, dir)
    await writeFile(resolve(dir, 'exports/weights-8.safetensors'), 'changed')
    await rename(state, state + '.moved')
    await tab('产物')
    await body.getByText('可续训 · 第 4 步').waitFor()
    await body.getByText('最新权重 · 第 4 步').waitFor()
    await body.locator('.file-availability summary').click()
    await body.getByText('checkpoints/step_8', { exact: true }).waitFor()
    assert.equal(await body.locator('.artifact-item').count(), 2)
    assert.equal(await panel.locator('.trial-action').count(), 1)
    await page.setViewportSize({ width: 1024, height: 720 })
    await page.evaluate(() => {
      document.documentElement.dataset.design = 'classic'
      document.documentElement.dataset.theme = 'dark'
    })
    await screenshot('files-partial')
    const image = resolve(dir, 'samples/step_4-1-seed_42.png')
    const contents = await readFile(image)
    await writeFile(image, Buffer.alloc(contents.length))
    const failed = page.waitForResponse('**/runs/' + first + '/artifacts/preview')
    await tab('样图')
    await body.getByText(/1 张样图不可用/).waitFor()
    assert.equal((await failed).status(), 409)
    await body.getByText(/1 张样图读取或校验失败/).waitFor()
    assert.equal(await body.locator('img').count(), 0)
    await writeFile(image, contents)
    await body.locator('[title="刷新样图"]').click()
    await page.waitForFunction(() => document.querySelector('.thumbs img')?.naturalWidth === 8)
    assert.equal(await body.getByText(/读取或校验失败/).count(), 0)
    await tab('产物')
    assert.equal(scans.length, 3)
    await writeFile(resolve(dir, 'exports/weights-8.safetensors'), 'test')
    await rename(state + '.moved', state)
    await refresh()
    await body.getByText('可续训 · 第 8 步').waitFor()
    await body.getByText('最新权重 · 第 8 步').waitFor()
    assert.equal(await body.locator('.artifact-item').count(), 4)
    if ((await api('/capabilities')).output_folder)
      assert.equal(await body.locator('.artifact-item .output-folder').count(), 4)
    await writeFile(resolve(dir, 'resolved.json'), JSON.stringify({ run_id: second }))
    await refresh()
    await body.getByText(/无法确认这个目录/).waitFor()
    assert.equal(await body.locator('.artifact-item,.recent-result,.output-folder').count(), 0)
    // The first entry's stalled check must not displace the second one's result.
    const block = '**/runs/' + first + '/artifacts?check_files=true'
    let release
    const gate = new Promise((done) => {
      release = done
    })
    await page.route(block, async (route) => {
      await gate
      await route.abort().catch(() => {})
    })
    try {
      const incoming = page.waitForRequest(block)
      await refresh()
      await incoming
      await choose(second)
      await body.getByText('最新权重 · 第 8 步').waitFor()
    } finally {
      release()
    }
    await page.unroute(block)
    await body.getByText('可续训 · 第 8 步').waitFor()
    assert.equal(await body.locator('.artifact-item').count(), 4)
    assert.deepEqual(writes, [])
    assert.equal((await api('/runs/' + first)).result.exports.length, 2)
    assert.equal((await api('/queue/plan')).paused, true)
    console.log(
      'PASS on-demand output checks, missing/partial/restored/replaced folders, same-name switch and snapshots',
    )
  },
  { home },
)
