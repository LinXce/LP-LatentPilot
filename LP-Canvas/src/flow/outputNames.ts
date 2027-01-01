// Only for derived output names. Directly edited names remain subject to preflight.
export const outputNamePart = (s: string, limit: number) =>
  Array.from(s.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').trim())
    .slice(0, limit)
    .join('')
    .replace(/[. ]+$/, '')
