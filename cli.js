#!/usr/bin/env node
'use strict'
const fs = require('node:fs/promises')
const { readHeader, combine, validate, match } = require('./docs/core')
async function load(name) {
  const file = await fs.open(name, 'r')
  try {
    const { size } = await file.stat()
    if (name.toLowerCase().endsWith('.json')) {
      if (size > 100000000) throw Error('Header exceeds 100 MB')
      return validate(JSON.parse(await file.readFile('utf8')))
    }
    return await readHeader(size, async (offset, n) => {
      const buf = Buffer.alloc(n)
      let done = 0
      while (done < n) {
        const { bytesRead } = await file.read(buf, done, n - done, offset + done)
        if (!bytesRead) throw Error('Unexpected EOF')
        done += bytesRead
      }
      return buf
    })
  } finally {
    await file.close()
  }
}
async function main() {
  const args = process.argv.slice(2)
  const help =
    'Usage: node cli.js adapter.safetensors base.safetensors [more-shards...] [--transpose] [--json]'
  if (args.includes('--help')) return console.log(help)
  const [adapter, ...models] = args.filter((x) => !['--json', '--transpose'].includes(x))
  if (
    !models.length ||
    args.some((x) => x.startsWith('-') && !['--json', '--transpose'].includes(x))
  )
    throw Error(help)
  const base = []
  for (const model of models) base.push(await load(model))
  const r = match(await load(adapter), combine(base), args.includes('--transpose'))
  if (args.includes('--json')) console.log(JSON.stringify(r, null, 2))
  else {
    console.log(`${r.matched} matched · ${r.review} need review · ${r.ignored.length} ignored`)
    for (const item of r.rows.filter((x) => !x.ok))
      console.log(
        JSON.stringify(item.path),
        item.reasons.join(', '),
        'expected',
        item.expected,
        'found',
        item.baseShape,
      )
  }
  if (r.review || r.ignored.length) process.exitCode = 1
}
main().catch((e) => {
  console.error(e.message)
  process.exitCode = 2
})
