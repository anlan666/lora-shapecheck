const test = require('node:test')
const assert = require('node:assert/strict')
const { match, validate, combine, example, readHeader, fromFile } = require('..')
const tensor = (...shape) => ({ shape, dtype: 'F16' })
const a = validate({
  'base_model.model.foo.lora_A.weight': tensor(2, 16),
  'base_model.model.foo.lora_B.weight': tensor(8, 2),
})
const base = validate({ 'foo.weight': tensor(8, 16) })
test('a grouped attention model with four distinct issues', () => {
  const d = example(),
    r = match(validate(d.adapter), validate(d.base))
  assert.equal(r.matched, 28)
  assert.equal(r.review, 4)
  assert.deepEqual(
    r.rows.slice(0, 4).flatMap((x) => x.reasons),
    ['shape mismatch', 'base target absent', 'rank mismatch', 'missing B'],
  )
})
test('strips one exact PEFT prefix only', () => assert.equal(match(a, base).review, 0))
test('ambiguous prefix is not guessed', () => {
  const b = combine([base, validate({ 'base_model.model.foo.weight': tensor(8, 16) })])
  assert.deepEqual(match(a, b).rows[0].reasons, ['ambiguous base name'])
})
test('fan-in orientation is explicit', () => {
  const b = validate({ 'foo.weight': tensor(16, 8) })
  assert.deepEqual(match(a, b).rows[0].reasons, ['reversed dimensions'])
  assert.equal(match(a, b, true).review, 0)
})
test('different named adapters never pair', () => {
  const r = match(
    validate({ 'foo.lora_A.red.weight': tensor(2, 16), 'foo.lora_B.blue.weight': tensor(8, 2) }),
    base,
  )
  assert.equal(r.review, 2)
})
test('unsupported tensors stay visible', () => {
  const b = validate({
    'foo.lora_up.weight': tensor(8, 2),
    'foo.lora_down.weight': tensor(2, 16),
    other: tensor(1),
  })
  assert.equal(match(b, base).ignored[0], 'other')
  assert.equal(match(b, base).matched, 1)
})
test('duplicate shards fail early', () => assert.throws(() => combine([base, base]), /Duplicate/))
test('never reads a tensor payload', async () => {
  const n = 2 ** 34
  const buf = Buffer.from(JSON.stringify({ w: { dtype: 'U8', shape: [n], data_offsets: [0, n] } }))
  const prefix = Buffer.alloc(8)
  prefix.writeBigUInt64LE(BigInt(buf.length))
  const chunks = Buffer.concat([prefix, buf]),
    reads = []
  const m = await readHeader(chunks.length + n, (start, len) => {
    reads.push([start, len])
    return chunks.subarray(start, start + len)
  })
  assert.equal(m.get('w').shape[0], n)
  assert.deepEqual(reads, [
    [0, 8],
    [8, buf.length],
  ])
})
test('failing closed on truncated or huge headers', async () => {
  await assert.rejects(() => readHeader(10, () => Buffer.alloc(8, 255)), /exceeds/)
  await assert.rejects(() => readHeader(10, () => Buffer.alloc(1)), /Short/)
})
test('bad byte lengths and overlaps are reported', () => {
  const f = { ...tensor(1), data_offsets: [0, 2] }
  assert.throws(() => validate({ a: f, b: f }, 4), /overlap/)
  assert.throws(() => validate({ x: { ...tensor(1), data_offsets: [0, 1] } }, 1), /Byte count/)
})
test('browser file path shares validation', async () => {
  const buf = Buffer.from('{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}')
  const prefix = Buffer.alloc(8)
  prefix.writeBigUInt64LE(BigInt(buf.length))
  const x = await fromFile(new Blob([prefix, buf, Buffer.alloc(2)]))
  assert.deepEqual(x.get('x'), tensor(1))
})
test('nonlinear adapter needs review', () => {
  const b = validate({ 'foo.lora_A.weight': tensor(2, 8, 3, 3), 'foo.lora_B.weight': tensor(8, 2) })
  assert.equal(match(b, base).review, 1)
})
test('bad dimensions', () => assert.throws(() => validate({ a: tensor(-1) }), /descriptor/))
test('anonymous card omits tensor and adapter names', () => {
  const s = require('..').card(match(a, base))
  assert.doesNotMatch(s, /foo|base_model/)
  assert.match(s, /1 matched/)
})
