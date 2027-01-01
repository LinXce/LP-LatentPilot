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
  stageText,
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
  const stage = run ? stageText(run) : '空闲'
  text('stage', stage === '训练' ? '训练中' : stage)
  text('queue', (paused ? '队列已暂停 · ' : '') + '排队 ' + queued + ' 项')
  text('name', run?.name || '暂无训练任务')
  text(
    'model',
    run
      ? display(run.base_model) + '  /  ' + display(run.adapter)
      : '返回画布提交任务，这里会自动显示进度。',
  )
  element('metrics').hidden = !run
  if (!run) {
    if (document.title !== '轻量监视 · LP-LatentPilot') document.title = '轻量监视 · LP-LatentPilot'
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
  const title = shown + '% · ' + run.name + ' · 轻量监视 · LP-LatentPilot'
  if (document.title !== title) document.title = title
}
function warning(message: string) {
  text('warning', message)
  element('warning').hidden = !message
}
let timer = 0
let reading: AbortController | undefined
let received = false
let visible = false
const clock = new Intl.DateTimeFormat('zh-CN', { timeStyle: 'medium', hourCycle: 'h23' })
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
    received = true
    delay = data.active > data.queued || (data.queued && !data.paused) ? 5000 : 15000
    warning(data.closing ? '服务正在正常退出。' : '')
    announce(data.notices, warning)
    text('updated', clock.format(new Date()))
    text('frequency', '每 ' + delay / 1000 + ' 秒刷新 · 最近读取')
  } catch {
    if (turn !== reading) return
    warning(received ? '连接中断，保留上次读取的进度。' : '无法连接本地服务，请检查启动器和版本。')
    element('page-hint').hidden = true
    element('stage').dataset.state = 'lost'
    text('stage', '连接中断')
    if (document.title !== '连接中断 · LP-LatentPilot') document.title = '连接中断 · LP-LatentPilot'
    text('queue', '')
    if (!received) text('name', '等待本地服务')
    text('frequency', received ? '自动重连中 · 上次读取' : '自动重连中')
  } finally {
    if (turn === reading) {
      reading = undefined
      refresh.disabled = false
      if (visible) timer = window.setTimeout(poll, delay)
    }
  }
}
refresh.onclick = () => void poll()
if (location.protocol === 'file:') {
  text('stage', '未连接')
  text('name', '请使用启动器打开轻量监视')
  text('model', '运行 LP-LatentPilot.exe --monitor 可查看本机训练。')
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
