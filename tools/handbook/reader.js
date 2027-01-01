;(() => {
  'use strict'
  const $ = (s) => document.querySelector(s),
    $$ = (s) => Array.from(document.querySelectorAll(s))
  const allBooks = $$('article'),
    toc = $('#toc'),
    list = $('#refnav'),
    panel = $('aside')
  const overlay = $('dialog'),
    q = $('#q'),
    results = $('#results'),
    menu = $('#toggle')
  const name = (b) => b.dataset.title,
    byId = (id) => document.getElementById(id)
  const getId = (s) => {
    try {
      return decodeURIComponent(s.replace(/^#/, ''))
    } catch {
      return ''
    }
  }
  const make = (tag, txt = '') => {
    let n = document.createElement(tag)
    n.textContent = txt
    return n
  }
  const link = (id, label) => {
    let a = make('a', label)
    a.href = '#' + id
    return a
  }

  const roots = ['guide', 'nodes']
  const langKey = 'lp.handbook.language'
  function lastLanguage() {
    try {
      return localStorage.getItem(langKey) || localStorage.getItem('lp.canvas.language')
    } catch {
      return null
    }
  }
  let en,
    books = [],
    current,
    heads = [],
    navitems = [],
    near,
    dirty = false,
    prev,
    restoreY
  let index,
    items = [],
    active = -1
  const text = (zh, eng) => (en ? eng : zh)
  const prefix = () => (en ? 'en-' : '')
  const dark = () => document.documentElement.dataset.theme === 'dark'
  function describe(el, msg) {
    el.title = msg
    el.setAttribute('aria-label', msg)
  }
  function theme() {
    describe(
      $('#theme'),
      dark() ? text('切换到浅色', 'Switch to light mode') : text('切换到深色', 'Switch to dark mode'),
    )
    $('#sun').style.display = dark() ? 'block' : 'none'
    $('#moon').style.display = dark() ? 'none' : 'block'
  }
  $('#theme').onclick = () => {
    document.documentElement.dataset.theme = dark() ? 'light' : 'dark'
    theme()
  }
  $('#print').onclick = () => window.print()

  function language(value) {
    if (en === value) return
    en = value
    const locale = text('zh-CN', 'en')
    document.documentElement.lang = locale
    books = allBooks.filter((b) => b.lang === locale)
    index = undefined
    results.replaceChildren()
    items = []
    const other = $('#language')
    other.querySelector('span').textContent = text('English', '简体中文')
    other.lang = text('en', 'zh-CN')
    describe(other, text('Switch to English', '切换到简体中文'))
    const brand = $('.brand')
    brand.href = '#' + prefix() + 'guide'
    brand.setAttribute('aria-label', 'LP-LatentPilot ' + text('使用指南', 'User guide'))
    describe(menu, text('切换目录', 'Toggle contents'))
    $('.tabs').setAttribute('aria-label', text('选择内容', 'Choose a section'))
    const tabs = [
      ['guide', '使用指南', 'User guide', '指南', 'Guide'],
      ['nodes', '节点手册', 'Node reference', '节点', 'Nodes'],
      ['windows', '参考资料', 'Resources', '参考', 'More'],
    ]
    $$('.tabs a').forEach((a, i) => {
      const [target, zh, eng, shortZh, shortEn] = tabs[i]
      a.href = '#' + prefix() + target
      a.children[0].textContent = text(zh, eng)
      a.children[1].textContent = text(shortZh, shortEn)
      a.setAttribute('aria-label', text(zh, eng))
    })
    $('#find span').textContent = text('搜索功能、节点或参数', 'Search the handbook')
    describe($('#find'), text('搜索所有章节和参数', 'Search topics, nodes and settings'))
    describe($('#print'), text('打印当前文档', 'Print this document'))
    theme()
    const refs = text('参考资料', 'Resources')
    $('#refs span').textContent = refs
    list.setAttribute('aria-label', refs)
    $('.navname:not(#refs) span').textContent = text('本页目录', 'On this page')
    toc.setAttribute('aria-label', text('当前文档目录', 'Page contents'))
    $('#compactRef span').textContent = refs
    $('#selectRef').setAttribute('aria-label', text('选择参考资料', 'Choose a resource'))
    list.replaceChildren()
    $('#selectRef').replaceChildren()
    for (const b of books.slice(2)) {
      list.append(link(b.id, name(b)))
      $('#selectRef').add(new Option(name(b), b.id))
    }
    const { canvas, engine } = document.body.dataset
    $('footer span').textContent =
      text('LP-LatentPilot 离线手册', 'LP-LatentPilot offline handbook') +
      ' · LP-Trainer ' +
      engine +
      ' · LP-Canvas ' +
      canvas +
      '　↗ ' +
      text('项目文件或外部网站', 'Project file or website')
    $('#start').textContent = text('回到顶部 ↑', 'Back to top ↑')
    overlay.setAttribute('aria-label', text('搜索使用手册', 'Search the handbook'))
    q.placeholder = text('搜索功能、节点或原生字段名', 'Search topics, nodes or native field names')
    q.setAttribute('aria-label', text('搜索内容', 'Search query'))
    describe($('#close'), text('关闭搜索 (Esc)', 'Close search (Esc)'))
    results.setAttribute('aria-label', text('搜索结果', 'Search results'))
    try {
      localStorage.setItem(langKey, locale)
    } catch {}
  }

  function visible(el) {
    const rect = el.getBoundingClientRect()
    return rect.bottom > $('header').offsetHeight + 2 && rect.top < innerHeight
  }
  // Tables reflow into cards on narrow screens. Keep an explicit search hit
  // in view across a resize, but release it once the reader scrolls past it.
  let anchor,
    width = innerWidth
  function reflow() {
    if (width === innerWidth) return
    width = innerWidth
    if (anchor && current.contains(anchor)) anchor.scrollIntoView({ block: 'start', inline: 'nearest' })
  }
  // A search target or visible field is more precise than a chapter.
  // Never map ordinary paragraphs by line number across translations.
  function counterpart() {
    reflow()
    const top = $('header').offsetHeight
    const target = byId(getId(location.hash))
    // Near the end of a page a linked heading may never reach the top.
    // Keep the exact target while it is visible, including the last field.
    if (target?.dataset.alt && target !== current && current.contains(target) && visible(target))
      return target.dataset.alt
    if (scrollY < 32) return current.dataset.alt
    track()
    const heading = heads[near] || current
    const position = heading.getBoundingClientRect().top
    if (
      (heading === current && scrollY < 32) ||
      (heading !== current && position > top - 4 && position < top + 54)
    )
      return heading.dataset.alt
    if (current.dataset.book === 'nodes') {
      for (const row of current.querySelectorAll('[data-field]')) {
        const rect = row.getBoundingClientRect()
        if (rect.top > top + Math.min(160, innerHeight / 3)) break
        if (rect.bottom > top + 18) return row.dataset.alt
      }
    }
    return heading.dataset.alt
  }
  $('#language').onclick = () => navigate(counterpart())
  function onMenu(v) {
    document.body.classList.toggle('menu', v)
    menu.setAttribute('aria-expanded', String(v))
    if (v) panel.querySelector('a.selected,a')?.focus({ preventScroll: true })
  }
  menu.onclick = () => onMenu(!document.body.classList.contains('menu'))
  $('#shade').onclick = () => onMenu(false)

  $('#selectRef').onchange = (e) => {
    location.hash = e.target.value
  }
  function select(b) {
    if (!b) b = books[0]
    if (current === b) return
    current = b
    for (const n of allBooks) n.hidden = n !== b
    const ref = !roots.includes(b.dataset.book)
    $$('[data-section]').forEach((a) => {
      if (a.dataset.section === (ref ? 'ref' : b.dataset.book)) a.setAttribute('aria-current', 'page')
      else a.removeAttribute('aria-current')
    })
    list.hidden = !ref
    $('#compactRef').hidden = !ref
    $('#selectRef').value = b.id
    $('#refs').hidden = !ref
    Array.from(list.children).forEach((a) => a.classList.toggle('selected', getId(a.hash) === b.id))
    toc.replaceChildren()
    const t = link(b.id, name(b))
    toc.append(t)
    heads = [b, ...b.querySelectorAll('h2,h3,h4')]
    for (const h of heads.slice(1)) {
      const a = link(h.id, h.textContent.trim())
      if (h.tagName !== 'H2') a.className = 'nested'
      toc.append(a)
    }
    navitems = Array.from(toc.children)
    near = -1
    document.title = name(b) + ' · LP-LatentPilot ' + text('使用手册', 'Handbook')
    $('#start').href = '#' + b.id
    panel.scrollTop = 0
  }
  function track() {
    dirty = false
    reflow()
    if (anchor && !visible(anchor)) anchor = undefined
    const top = $('header').offsetHeight + 46
    let i = 0
    if (
      window.scrollY > 0 &&
      window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2
    )
      i = heads.length - 1
    else
      for (let k = 1; k < heads.length; k++) {
        if (heads[k].getBoundingClientRect().top > top) break
        i = k
      }
    if (i === near) return
    near = i
    navitems.forEach((el, k) => {
      el.classList.toggle('selected', k === i)
      if (k === i) el.setAttribute('aria-current', 'location')
      else el.removeAttribute('aria-current')
    })
    let a = navitems[i],
      y = a.offsetTop - panel.scrollTop
    if (y < 0 || y + 42 > panel.clientHeight) panel.scrollTop = a.offsetTop - panel.clientHeight * 0.33
  }
  const schedule = () => {
    if (!dirty) {
      dirty = true
      requestAnimationFrame(track)
    }
  }
  function go() {
    const target = byId(getId(location.hash))
    const b = target?.closest('article') || byId(lastLanguage() === 'en' ? 'en-guide' : 'guide')
    const dest = target && b.contains(target) ? target : b
    language(b.lang === 'en')
    select(b)
    prev?.classList.remove('located')
    onMenu(false)
    if (dest === b) window.scrollTo(0, 0)
    else {
      dest.scrollIntoView({ block: 'start', inline: 'nearest' })
      if (!/^H[1-4]$/.test(dest.tagName)) {
        dest.classList.add('located')
        prev = dest
      }
    }
    anchor = dest !== b && dest.dataset.alt ? dest : undefined
    width = innerWidth
    if (Number.isFinite(restoreY)) {
      window.scrollTo(0, restoreY)
      if (anchor && !visible(anchor)) anchor = undefined
      restoreY = undefined
    }
    schedule()
  }
  document.addEventListener('click', (e) => {
    const a = e.target.closest('a[href^="#"]')
    if (!a || e.ctrlKey || e.metaKey || e.button !== 0) return
    if (overlay.open) overlay.close()
    const id = getId(a.getAttribute('href'))
    if (!byId(id)?.closest('article')) return
    e.preventDefault()
    navigate(id)
  })
  function navigate(id) {
    if (getId(location.hash) === id) go()
    else {
      history.replaceState({ offset: scrollY }, '', location.hash ? location.href : '#' + current.id)
      location.hash = encodeURIComponent(id)
    }
  }
  addEventListener('scroll', schedule, { passive: true })
  addEventListener('resize', schedule)
  addEventListener('popstate', (e) => {
    restoreY = e.state?.offset
  })
  addEventListener('hashchange', go)
  const norm = (s) => s.replace(/\s+/g, ' ').trim().toLowerCase()
  const clean = (s) => s.replace(/\s+/g, ' ').trim()
  function build() {
    index = []
    for (const b of books) {
      let topic = name(b)
      const base = b === books[0] ? 3 : b === books[1] ? 5 : 0
      let k = 0
      for (const el of b.querySelectorAll('h1,h2,h3,h4,p,tbody tr,li')) {
        if (el.matches('li') && el.querySelector('p,li')) continue
        const title = el.matches('h1,h2,h3,h4')
        let val = clean(
          el.tagName === 'TR'
            ? Array.from(el.cells)
                .map((c) => c.textContent)
                .join('   ')
            : el.textContent,
        )
        if (title) topic = val
        if (!val || val.length < 2 || el.closest('.board') || el.classList.contains('jump')) continue
        if (!el.id) el.id = b.id + '-row-' + ++k
        index.push({
          id: el.id,
          b,
          title,
          topic,
          val,
          low: norm(val),
          part: norm(topic),
          base,
          field: el.dataset.field ? norm(el.dataset.field) : '',
          first: el.tagName === 'TR' ? norm(el.cells[0]?.textContent || '') : '',
        })
      }
    }
  }
  function excerpt(s, parts) {
    const el = make('span')
    const pos = parts.map((t) => s.toLowerCase().indexOf(t)).filter((i) => i >= 0)
    const start = pos.length ? Math.max(0, Math.min(...pos) - 30) : 0
    let text = (start ? '…' : '') + s.slice(start, start + 108) + (s.length > start + 108 ? '…' : '')
    let c = 0
    while (c < text.length) {
      const rem = text.slice(c).toLowerCase()
      const f = parts
        .map((t) => [rem.indexOf(t), t])
        .filter(([i]) => i >= 0)
        .sort((a, b) => a[0] - b[0])[0]
      if (!f) {
        el.append(text.slice(c))
        break
      }
      const i = c + f[0],
        end = i + f[1].length
      el.append(text.slice(c, i), make('mark', text.slice(i, end)))
      c = end
    }
    return el
  }
  function setActive(i) {
    if (active >= 0) items[active]?.removeAttribute('aria-selected')
    active = i
    if (i >= 0 && items[i]) {
      items[i].setAttribute('aria-selected', 'true')
      q.setAttribute('aria-activedescendant', items[i].id)
      items[i].scrollIntoView({ block: 'nearest' })
    } else q.removeAttribute('aria-activedescendant')
  }
  function lookup() {
    let key = norm(q.value).replace('lora / lokr 算子', 'lora 与 lokr 算子')
    if ((en && key.includes(' / ')) || (en && key.includes(' & '))) {
      const heading = key.replace(/ (?:\/|&) /g, ' and ')
      if (index.some((r) => r.title && r.low === heading)) key = heading
    }
    const parts = key.split(' ').filter(Boolean).slice(0, 8)
    results.replaceChildren()
    results.scrollTop = 0
    active = -1
    let ranked = []
    if (parts.length) {
      for (const r of index) {
        if (!parts.every((w) => r.low.includes(w) || r.part.includes(w))) continue
        const score =
          r.base +
          (r.field === key
            ? 260
            : r.low === key && r.title
              ? r.b.dataset.book === 'nodes' && byId(r.id).tagName === 'H3'
                ? 240
                : 210
              : r.first === key
                ? 160
                : r.low.startsWith(key) && r.title
                  ? 95
                  : r.title
                    ? 65
                    : r.low.startsWith(key)
                      ? 41
                      : r.low.includes(key)
                        ? 30
                        : 0) +
          parts.filter((w) => r.low.includes(w)).length * 8
        ranked.push({ r, score })
      }
      ranked.sort((a, b) => b.score - a.score)
    } else {
      const popular = en
        ? [
            'en-guide--from-images-to-your-first-weights',
            'en-nodes--node-index',
            'en-guide--balance-speed-and-vram',
            'en-nodes--resume-checkpoints',
            'en-nodes--low-precision',
            'en-guide--troubleshooting',
          ]
        : [
            'guide--从图片到第一份权重',
            'nodes--节点索引',
            'guide--调整显存和速度',
            'nodes--续训检查点',
            'nodes--低精度计算',
            'guide--常见问题',
          ]
      for (const id of popular) {
        const r = index.find((e) => e.id === id)
        if (r) ranked.push({ r })
      }
    }
    $('#notice').textContent = en
      ? !key
        ? 'Frequently used sections'
        : !ranked.length
          ? 'No matches. Try “export”, “learning rate” or lora.rank.'
          : ranked.length +
            (ranked.length === 1 ? ' match' : ' matches') +
            (ranked.length > 48 ? ' · First 48 shown' : '') +
            ' · ↑ ↓ to select, Enter to open'
      : !key
        ? '常用章节'
        : !ranked.length
          ? '没有找到。可试试「保存」「学习率」或 lora.rank。'
          : ranked.length +
            ' 处匹配' +
            (ranked.length > 48 ? '，显示前 48 处' : '') +
            '。按 ↑ ↓ 选择，Enter 打开。'
    items = ranked.slice(0, 48).map(({ r }, i) => {
      const a = link(r.id, '')
      a.id = 'hit-' + i
      a.setAttribute('role', 'option')
      a.tabIndex = -1
      const label = name(r.b) + (name(r.b) === r.topic ? '' : ' / ' + r.topic)
      a.append(make('b', label))
      if (!r.title) a.append(excerpt(r.val, parts))
      results.append(a)
      return a
    })
    setActive(items.length ? 0 : -1)
  }
  function openSearch() {
    if (overlay.open) return
    onMenu(false)
    if (!index) build()
    overlay.showModal()
    q.value = ''
    lookup()
    q.focus()
  }
  $('#find').onclick = openSearch
  $('#close').onclick = () => overlay.close()
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) {
      const r = overlay.getBoundingClientRect()
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
        overlay.close()
    }
  })
  q.addEventListener('input', lookup)
  addEventListener('keydown', (e) => {
    if (e.isComposing) return
    if (overlay.open && e.key === 'Escape') {
      e.preventDefault()
      overlay.close()
      return
    }
    if (
      ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') ||
      (e.key === '/' && !overlay.open && !e.altKey && !e.ctrlKey && !e.metaKey)
    ) {
      e.preventDefault()
      openSearch()
      return
    }
    if (overlay.open && e.target === q) {
      if (e.key === 'Enter' && items[active]) {
        e.preventDefault()
        items[active].click()
      }
      if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && items.length) {
        e.preventDefault()
        setActive((active + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length)
      }
    } else if (e.key === 'Escape' && document.body.classList.contains('menu')) {
      onMenu(false)
      menu.focus()
    }
  })
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual'
  go()
})()
