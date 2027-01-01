import { localeKey, readLocale, tx, useMessages, dateFormatter } from '../i18n/core.ts'
import monitorMessages from '../i18n/en/monitor.json' with { type: 'json' }
import '../styles/theme.css'
import './style.css'
import { readDesign } from '../design'
import { fontChoice } from '../fonts'
import { display } from '../flow/labels'
import { api } from '../http'
import {
  currentStep,
  duration,
  finished,
  percent,
  speed,
  stagePhase,
  type Run,
  type Progress,
} from '../run/protocol'
import { watchVisibility } from '../visibility'
import { announce, noticeQuery, backgroundNotices, type Notices } from '../run/completion'

type Sample = Pick<
  Run,
  'name' | 'base_model' | 'adapter' | 'status' | 'stage' | 'activity' | 'start_step'
> & {
  plan: Pick<Run['plan'], 'total_steps' | 'total_epochs'>
  progress: Pick<Progress, 'step' | 'epoch' | 'it_per_sec' | 'loss' | 'eta_seconds'> | null
}
type Summary = {
  active: number
  queued: number
  paused: boolean
  closing: boolean
  run: Sample | null
  notices?: Notices
}
const element = (id: string) => document.getElementById(id)!
const refresh = element('refresh') as HTMLButtonElement
const meter = document.querySelector('progress')!
function text(id: string, value: string | number) {
  const node = element(id)
  if (node.textContent !== String(value)) node.textContent = String(value)
}
// Static labels only. Run names and log content never enter the dictionary.
const labels = Array.from(document.querySelectorAll('[data-label]'), (node) => ({
  node,
  source: node.textContent!,
}))
let language = readLocale(null)
useMessages(() => language, monitorMessages)
let latest: Summary | undefined
let disconnected = false
let interval = 0
function localize() {
  try {
    language = readLocale(localStorage.getItem(localeKey))
  } catch {
    language = readLocale(null)
  }
  document.documentElement.lang = language
  document.title = tx('轻量监视 · LP-LatentPilot')
  for (const { node, source } of labels) node.textContent = tx(source)
  meter.setAttribute('aria-label', tx('已完成步数占比'))
  element('metrics').setAttribute('aria-label', tx('训练进度'))
  if (location.protocol === 'file:') {
    text('stage', tx('未连接'))
    text('name', tx('请使用启动器打开轻量监视'))
    text('model', tx('运行 LP-LatentPilot.exe --monitor 可查看本机训练。'))
  } else if (latest) {
    show(latest)
    text('frequency', tx('每 {0} 秒刷新 · 最近读取', interval / 1000))
    warning(latest.closing ? tx('服务正在正常退出。') : '')
  } else {
    text('stage', tx('正在连接'))
    text('name', tx('正在读取任务'))
  }
  if (disconnected) showDisconnected()
}
localize()
const dark = matchMedia('(prefers-color-scheme: dark)')
function theme() {
  try {
    document.documentElement.dataset.design = readDesign(localStorage.getItem('lp.canvas.design'))
    const pref = localStorage.getItem('lp.canvas.theme')
    const face = fontChoice(localStorage.getItem('lp.canvas.font'))
    document.documentElement.style.setProperty('--preferred-font', face.family)
    document.documentElement.dataset.theme =
      pref === 'dark' || (pref === 'system' && dark.matches) ? 'dark' : 'light'
  } catch {
    document.documentElement.dataset.design = readDesign(null)
  }
}
theme()
dark.addEventListener('change', theme)
window.addEventListener('storage', (e) => {
  if (!e.key || e.key === localeKey) localize()
  if (!e.key || ['lp.canvas.theme', 'lp.canvas.design', 'lp.canvas.font'].includes(e.key)) theme()
})
text('version', 'LP-Canvas ' + __CANVAS_VERSION__)
element('canvas').onclick = (event) => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
  event.preventDefault()
  location.replace(location.protocol === 'file:' ? './index.html' : './#runs')
}

function show(summary: Summary) {
  const { run, queued, paused } = summary
  element('page-hint').hidden =
    !run || summary.closing || summary.active <= queued || run.status === 'stopping' || finished(run.status)
  element('stage').dataset.state = run?.status ?? 'empty'
  const phase = run && stagePhase(run)
  text('stage', phase?.training ? tx('训练中') : (phase?.text ?? tx('空闲')))
  text('queue', tx('{0}排队 {1} 项', paused ? tx('队列已暂停 · ') : '', queued))
  text('name', run?.name || tx('暂无训练任务'))
  text(
    'model',
    run
      ? display(run.base_model) + '  /  ' + display(run.adapter)
      : tx('返回画布提交任务，这里会自动显示进度。'),
  )
  element('metrics').hidden = !run
  if (!run) {
    if (document.title !== tx('轻量监视 · LP-LatentPilot')) document.title = tx('轻量监视 · LP-LatentPilot')
    return
  }
  const { progress: p, plan, status } = run
  const step = currentStep(run)
  const pct = percent(run)
  const shown = Math.floor(pct * 10) / 10
  text('percent', shown + '%')
  if (meter.value !== pct) meter.value = pct
  text('step', step)
  text('steps', plan.total_steps || '—')
  text('epoch', (p?.epoch ?? '—') + ' / ' + (plan.total_epochs || '—'))
  text('speed', speed(p?.it_per_sec))
  text('loss', p?.loss == null ? '—' : p.loss.toPrecision(5))
  text('eta', finished(status) || status === 'stopping' ? '—' : duration(p?.eta_seconds))
  const title = tx('{0}% · {1} · 轻量监视 · LP-LatentPilot', shown, run.name)
  if (document.title !== title) document.title = title
}
function warning(message: string) {
  text('warning', message)
  element('warning').hidden = !message
}
let timer = 0
let reading: AbortController | undefined
let visible = false
const clock = dateFormatter({ timeStyle: 'medium', hourCycle: 'h23' })
async function poll() {
  if (!visible || reading) return
  window.clearTimeout(timer)
  const turn = (reading = new AbortController())
  refresh.disabled = true
  let delay = 5000
  try {
    const data = await api<Summary>(
      '/monitor' + noticeQuery().replace(/^&/, '?'),
      undefined,
      true,
      AbortSignal.any([turn.signal, AbortSignal.timeout(7000)]),
    )
    if (turn !== reading) return
    show(data)
    latest = data
    disconnected = false
    delay = data.active > data.queued || (data.queued && !data.paused) ? 5000 : 15000
    interval = delay
    warning(data.closing ? tx('服务正在正常退出。') : '')
    announce(data.notices, warning)
    text('updated', clock.format(new Date()))
    text('frequency', tx('每 {0} 秒刷新 · 最近读取', delay / 1000))
  } catch {
    if (turn !== reading) return
    disconnected = true
    showDisconnected()
  } finally {
    if (turn === reading) {
      reading = undefined
      refresh.disabled = false
      if (visible) timer = window.setTimeout(poll, delay)
    }
  }
}
function showDisconnected() {
  warning(latest ? tx('连接中断，保留上次读取的进度。') : tx('无法连接本地服务，请检查启动器和版本。'))
  element('page-hint').hidden = true
  element('stage').dataset.state = 'lost'
  text('stage', tx('连接中断'))
  document.title = tx('连接中断 · LP-LatentPilot')
  text('queue', '')
  if (!latest) text('name', tx('等待本地服务'))
  text('frequency', latest ? tx('自动重连中 · 上次读取') : tx('自动重连中'))
}

refresh.onclick = () => void poll()
if (location.protocol === 'file:') {
  refresh.hidden = true
} else {
  backgroundNotices(warning)
  watchVisibility((active) => {
    visible = active
    if (active) void poll()
    else {
      clearTimeout(timer)
      reading?.abort()
      reading = undefined
    }
  })
}
