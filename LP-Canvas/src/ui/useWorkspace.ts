import { computed, nextTick, ref, watch } from 'vue'
import { activePage, parameterMode } from '../flow/editor'
import { opened, pageBusy, resourcePage, titles, manage, type Item } from '../library/state'
import { editorVisible, panel } from '../run/state'
import { samplingSession, selectRun, chooseModel } from '../run/samplingSession'
import type { Run } from '../run/protocol'

export function useWorkspace() {
  const settings = ref<'appearance' | 'service'>()
  const sampling = ref(false)
  const session = samplingSession()
  const tool = computed(() => (settings.value ? 'settings' : sampling.value ? 'sampling' : undefined))
  const pageTitle = computed(() => {
    if (settings.value) return '设置'
    if (sampling.value) return '生图采样'
    return resourcePage.value ? titles[resourcePage.value] + '管理' : ''
  })
  const backLabel = computed(() => {
    if (settings.value && sampling.value) return '返回生图采样'
    if (settings.value && resourcePage.value) return '返回' + titles[resourcePage.value] + '管理'
    if (panel.value) return '返回训练队列'
    return parameterMode.value ? '返回训练面板' : '返回画布'
  })
  let settingsOpener: HTMLElement | undefined
  let samplingOpener: HTMLElement | undefined
  function opener() {
    return document.activeElement instanceof HTMLElement ? document.activeElement : undefined
  }
  function showSettings(initial: 'appearance' | 'service' = 'appearance') {
    if (pageBusy.value || settings.value) return
    settingsOpener = opener()
    settings.value = initial
  }
  function showSampling(run?: Run) {
    if (pageBusy.value) return
    if (!sampling.value) samplingOpener = opener()
    settings.value = undefined
    opened.value = undefined
    if (run) {
      selectRun(session, run)
      session.mode = 'compare'
      session.result = 'latest'
    }
    sampling.value = true
  }
  function useModel(item: Item, group: number) {
    if (pageBusy.value) return
    selectRun(session)
    chooseModel(session.local, item, group)
    showSampling()
  }
  function showModels() {
    if (pageBusy.value) return
    leaveTools()
    manage('model')
  }
  function leaveTools() {
    settings.value = undefined
    sampling.value = false
    settingsOpener = samplingOpener = undefined
  }
  async function back() {
    if (pageBusy.value) return
    const previous = settings.value ? settingsOpener : samplingOpener
    if (settings.value) {
      settings.value = undefined
      settingsOpener = undefined
    } else if (sampling.value) {
      sampling.value = false
      samplingOpener = undefined
    } else {
      opened.value = undefined
      return
    }
    await nextTick()
    const fallback = panel.value ? '.run-head .trial-action' : '.nav-rail [aria-current]'
    const button =
      previous?.isConnected && previous !== document.body
        ? previous
        : (document.querySelector<HTMLElement>(fallback) ??
          document.querySelector<HTMLElement>('.nav-rail [aria-current]'))
    button?.focus({ preventScroll: true })
  }
  watch(
    pageTitle,
    (title) => {
      editorVisible.value = !title
    },
    { flush: 'sync' },
  )
  watch(activePage, leaveTools)
  return {
    settings,
    sampling,
    session,
    tool,
    pageTitle,
    backLabel,
    showSettings,
    showSampling,
    showModels,
    useModel,
    leaveTools,
    back,
  }
}
