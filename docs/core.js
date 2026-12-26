'use strict'
const Shapecheck = (() => {
  const size = {
    BOOL: 1,
    U8: 1,
    I8: 1,
    I16: 2,
    U16: 2,
    I32: 4,
    U32: 4,
    I64: 8,
    U64: 8,
    F16: 2,
    BF16: 2,
    F32: 4,
    F64: 8,
    F8_E5M2: 1,
    F8_E4M3: 1,
  }
  const isIndex = (x) => Number.isSafeInteger(x) && x >= 0
  function validate(header, length) {
    if (!header || typeof header !== 'object' || Array.isArray(header))
      throw Error('Expected a safetensors header object')
    const ranges = []
    const entries = new Map()
    for (const [key, t] of Object.entries(header)) {
      if (key === '__metadata__') continue
      if (
        !key ||
        !Array.isArray(t?.shape) ||
        !t.shape.every(isIndex) ||
        typeof t.dtype !== 'string' ||
        !t.dtype
      )
        throw Error('Invalid tensor descriptor: ' + key)
      if (length !== undefined) {
        const off = t.data_offsets
        if (
          !Array.isArray(off) ||
          off.length !== 2 ||
          !off.every(isIndex) ||
          off[0] > off[1] ||
          off[1] > length
        )
          throw Error('Invalid data offsets: ' + key)
        const bytes = Object.hasOwn(size, t.dtype) ? size[t.dtype] : null
        if (bytes !== null && off[1] - off[0] !== t.shape.reduce((v, x) => v * x, bytes))
          throw Error('Byte count does not match shape: ' + key)
        ranges.push(off)
      }
      entries.set(key, { shape: t.shape, dtype: t.dtype })
    }
    if (!entries.size) throw Error('No tensors. Provide weight shards, not an index.json file.')
    if (length !== undefined) {
      ranges.sort(([a, b], [c, d]) => a - c || b - d)
      let cursor = 0
      for (const [lo, hi] of ranges) {
        if (lo !== cursor) throw Error('Gap or overlap in tensor data offsets')
        cursor = hi
      }
      if (cursor !== length) throw Error('Unaccounted bytes after tensor data')
    }
    return entries
  }
  // Both the browser Blob and Node file adapter implement this range interface.
  async function readHeader(total, read) {
    if (!isIndex(total) || total < 10) throw Error('File is too small for a safetensors header')
    const prefix = await read(0, 8)
    if (prefix.byteLength !== 8) throw Error('Short length prefix')
    const length = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true))
    if (length < 2 || length > 100000000 || length + 8 > total)
      throw Error('Header exceeds file size or 100 MB limit')
    const raw = await read(8, length)
    if (raw.length !== length || raw[0] !== 123)
      throw Error('Expected a UTF-8 header starting with {')
    let data
    try {
      data = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(raw))
    } catch {
      throw Error('Header is not valid UTF-8 JSON')
    }
    return validate(data, total - length - 8)
  }
  async function fromFile(blob) {
    if (/\.json$/i.test(blob.name)) {
      if (blob.size > 100000000) throw Error('Header JSON exceeds 100 MB')
      return validate(JSON.parse(await blob.text()))
    }
    return readHeader(
      blob.size,
      async (offset, size) => new Uint8Array(await blob.slice(offset, offset + size).arrayBuffer()),
    )
  }
  function combine(shards) {
    const out = new Map()
    for (const shard of shards)
      for (const [k, v] of shard) {
        if (out.has(k)) throw Error('Duplicate tensor across shards: ' + k)
        out.set(k, v)
      }
    return out
  }
  function match(adapter, base, transpose = false) {
    const groups = new Map(),
      ignored = []
    for (const [name, t] of adapter) {
      const m = name.match(/^(.+)\.lora_(A|B|down|up)(?:\.([^.]+))?\.weight$/)
      if (!m) {
        ignored.push(name)
        continue
      }
      const [, path, side, slot = ''] = m
      const key = JSON.stringify([path, slot])
      if (!groups.has(key)) groups.set(key, { path, slot })
      const pair = groups.get(key),
        which = /^(A|down)$/.test(side) ? 'A' : 'B'
      if (pair[which]) throw Error('Multiple matrices for ' + which + ' in ' + path)
      pair[which] = t
    }
    if (!groups.size)
      throw Error(
        'No supported LoRA pairs found. Expect .lora_A.weight and .lora_B.weight, or down/up.',
      )
    const rows = []
    for (const { path, slot, A, B } of groups.values()) {
      const candidates = [
        ...new Set([path, path.replace(/^base_model\.model\./, '')].map((x) => x + '.weight')),
      ].filter((k) => base.has(k))
      const target = candidates.length === 1 ? candidates[0] : null
      const baseShape = target ? base.get(target).shape : null
      const reasons = []
      const a = A?.shape,
        b = B?.shape
      let expected = null
      if (!a || !b) reasons.push(a ? 'missing B' : 'missing A')
      else if (a.length !== 2 || b.length !== 2 || a.includes(0) || b.includes(0))
        reasons.push('expected non-empty linear matrices')
      else {
        if (a[0] !== b[1]) reasons.push('rank mismatch')
        expected = transpose ? [a[1], b[0]] : [b[0], a[1]]
      }
      if (!candidates.length) reasons.push('base target absent')
      else if (!target) reasons.push('ambiguous base name')
      else if (baseShape.length !== 2) reasons.push('base is not a matrix')
      else if (expected && expected.some((n, i) => n !== baseShape[i])) {
        reasons.push(
          expected[0] === baseShape[1] && expected[1] === baseShape[0]
            ? 'reversed dimensions'
            : 'shape mismatch',
        )
      }
      rows.push({
        path,
        slot,
        target,
        a: a || null,
        b: b || null,
        rank: a?.[0] ?? null,
        expected,
        baseShape,
        reasons,
        ok: !reasons.length,
      })
    }
    rows.sort(
      (x, y) =>
        Number(x.ok) - Number(y.ok) || x.path.localeCompare(y.path, 'en', { numeric: true }),
    )
    const ok = rows.filter((x) => x.ok).length
    return {
      matched: ok,
      review: rows.length - ok,
      targets: rows.length,
      baseTensors: base.size,
      transpose,
      ignored,
      rows,
    }
  }
  function example() {
    const adapter = {},
      base = {}
    const tensor = (...shape) => ({ shape, dtype: 'BF16' })
    for (let i = 0; i < 8; i++)
      for (const proj of ['q_proj', 'k_proj', 'v_proj', 'o_proj']) {
        const key = `model.layers.${i}.self_attn.${proj}`,
          name = 'base_model.model.' + key
        const rank = i < 4 ? 8 : 16,
          width = ['k_proj', 'v_proj'].includes(proj) ? 1024 : 4096
        if (!(i === 3 && proj === 'o_proj')) base[key + '.weight'] = tensor(width, 4096)
        adapter[name + '.lora_A.weight'] = tensor(rank, 4096)
        if (!(i === 6 && proj === 'q_proj'))
          adapter[name + '.lora_B.weight'] = tensor(
            i === 1 && proj === 'k_proj' ? 2048 : width,
            i === 4 && proj === 'v_proj' ? 8 : rank,
          )
      }
    return { adapter, base }
  }
  function card(report) {
    const rows = [...report.rows]
      .sort((x, y) => x.path.localeCompare(y.path, 'en', { numeric: true }))
      .slice(0, 64)
    const height = 324 + Math.ceil(rows.length / 8) * 42
    let s = `<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="${height}" viewBox="0 0 1080 ${height}" role="img" aria-label="Projection compatibility summary"><rect width="1080" height="${height}" rx="22" fill="#20202e"/><g fill="#f9f7ff" font-family="ui-monospace,monospace"><text x="48" y="54" fill="#ffb762" font-size="18">LoRA SHAPECHECK    /    LINEAR PROJECTIONS</text><text x="48" y="115" font-size="39" font-weight="bold">${report.matched} matched</text><text x="483" y="115" font-size="39" fill="#ffa088" font-weight="bold">${report.review} to review</text><text x="48" y="161" font-size="16" fill="#c0bfd7">${report.targets} pairs · ${report.baseTensors} base tensors · ${report.ignored.length} skipped · ${report.transpose ? 'Fan-in × fan-out' : 'Output × input'}</text>`
    rows.forEach((r, i) => {
      const x = 48 + (i % 8) * 124,
        y = 190 + Math.floor(i / 8) * 42
      s += `<rect x="${x}" y="${y}" width="116" height="34" rx="6" fill="${r.ok ? '#295449' : '#8d4238'}"/><text x="${x + 58}" y="${y + 23}" text-anchor="middle" font-size="15" fill="${r.ok ? '#bafedb' : '#ffe3d2'}">${r.ok ? 'r' + r.rank : r.reasons[0] === 'rank mismatch' ? 'rank' : r.reasons[0] === 'base target absent' ? 'no base' : r.reasons[0].startsWith('missing') ? 'unpaired' : 'check'}</text>`
    })
    return (
      s +
      `<text x="48" y="${height - 74}" font-size="16" fill="#fbc78b">${report.targets > 64 ? 'First 64 targets · ' : ''}Green = rank · Red = review naming or dimensions</text><text x="48" y="${height - 37}" font-size="15" fill="#bbbacc">Header sizes only · No weights loaded · anlan666 / lora-shapecheck</text></g></svg>`
    )
  }
  return { card, validate, readHeader, fromFile, combine, match, example }
})()
if (typeof module !== 'undefined') module.exports = Shapecheck
