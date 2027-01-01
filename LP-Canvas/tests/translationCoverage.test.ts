import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'
import test from 'node:test'
import ts from 'typescript'
import { compileTemplate, parse } from 'vue/compiler-sfc'
import { english } from '../src/i18n/english.ts'

const root = fileURLToPath(new URL('../src/', import.meta.url))
const han = /\p{Script=Han}/u

// Test the translation sites as well as the dictionaries. In particular, a
// renamed Chinese key would otherwise silently fall back in English.
test('literal UI messages exist, take the expected arguments and do not hide text in CSS', () => {
  const failures: string[] = []
  function styles(filename: string, source: string) {
    for (const [rule] of source.matchAll(/\bcontent\s*:\s*['"][^'"\n]*['"]/g))
      if (han.test(rule)) failures.push(filename + ' · localize generated text · ' + rule)
  }
  function inspect(filename: string, source: string) {
    const file = ts.createSourceFile(filename, source, ts.ScriptTarget.Latest, false, ts.ScriptKind.TS)
    function visit(node: ts.Node, deferred = false) {
      if (ts.isCallExpression(node) && /^(?:_ctx\.)?tx$/.test(node.expression.getText(file))) {
        // Top-level labels can outlive a language change in another window.
        if (!deferred) failures.push(filename + ' · static translation · ' + node.getText(file))
        const key = node.arguments[0]
        if (key && ts.isStringLiteralLike(key)) {
          const source = key.text
          const label = filename + ' · ' + source
          if (han.test(source) && !Object.hasOwn(english, source)) failures.push(label)
          const slots = [...source.matchAll(/\{(\d+)\}/g)].map((m) => Number(m[1]) + 1)
          if (Math.max(0, ...slots) !== node.arguments.length - 1) failures.push('Arguments · ' + label)
        }
      }
      const insideFunction = deferred || ts.isFunctionLike(node)
      ts.forEachChild(node, (child) => visit(child, insideFunction))
    }
    visit(file)
  }

  for (const filename of readdirSync(root, { recursive: true, encoding: 'utf8' })) {
    if (!/\.(vue|ts|css)$/.test(filename)) continue
    const body = readFileSync(join(root, filename), 'utf8')
    if (filename.endsWith('.css')) styles(filename, body)
    else if (filename.endsWith('.ts')) inspect(filename, body)
    else {
      const { descriptor, errors } = parse(body, { filename })
      assert.deepEqual(errors, [], filename)
      for (const block of descriptor.styles) styles(filename, block.content)
      for (const block of [descriptor.script, descriptor.scriptSetup])
        if (block) inspect(filename, block.content)
      if (!descriptor.template) continue
      const template = compileTemplate({
        filename,
        id: 'locale',
        source: descriptor.template.content,
        compilerOptions: { expressionPlugins: ['typescript'] },
      })
      assert.deepEqual(template.errors, [], filename)
      inspect(filename, template.code)
    }
  }
  assert.deepEqual(failures, [])
})
