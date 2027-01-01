// Exercise the same writable stream as the desktop picker without opening an OS dialog.
export async function captureSave(page) {
  await page.evaluate(() => {
    window.capturedSave = undefined
    window.showSaveFilePicker = async ({ suggestedName }) => ({
      async createWritable() {
        let content = ''
        return new WritableStream({
          write(value) {
            content += value
          },
          close() {
            window.capturedSave = { name: suggestedName, content }
          },
        })
      },
    })
  })
  return async () => {
    await page.waitForFunction(() => window.capturedSave)
    return page.evaluate(() => window.capturedSave)
  }
}
