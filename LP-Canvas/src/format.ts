const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
const byteFormat = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 2 })

export function bytes(n: number) {
  let k = 0
  while (n >= 1024 && k < units.length - 1) {
    n /= 1024
    k++
  }
  return byteFormat.format(n) + ' ' + units[k]
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}
