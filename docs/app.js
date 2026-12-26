'use strict'
const $ = (selector, root = document) => root.querySelector(selector)
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  )
function notice(message = '', bad = false) {
  const banner = $('#notice')
  banner.textContent = say(message)
  banner.classList.toggle('bad', bad)
}
function save(name, data, mime = 'application/json') {
  const href = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], { type: mime }))
  const a = document.createElement('a')
  a.href = href
  a.download = name
  document.body.append(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(href), 60000)
}
function pick(id, accept, handler, multiple = false) {
  const input = document.createElement('input')
  input.type = 'file'
  input.accept = accept
  input.multiple = multiple
  input.hidden = true
  document.body.append(input)
  $(id).onclick = () => input.click()
  input.onchange = async () => {
    const files = Array.from(input.files)
    input.value = ''
    if (!files.length) return
    try {
      await handler(multiple ? files : files[0])
    } catch (error) {
      notice(error.message, true)
    }
  }
}
function drop(zone, handler, multiple = false) {
  const target = $(zone)
  target.addEventListener('dragover', (e) => {
    e.preventDefault()
    target.classList.add('drag')
  })
  target.addEventListener('dragleave', () => target.classList.remove('drag'))
  target.addEventListener('drop', async (e) => {
    e.preventDefault()
    target.classList.remove('drag')
    const files = Array.from(e.dataTransfer.files)
    if (!files.length) return
    try {
      await handler(multiple ? files : files[0])
    } catch (error) {
      notice(error.message, true)
    }
  })
}

const { validate, combine, fromFile, match, example } = Shapecheck
let adapter,
  base,
  report,
  mode = 'demo',
  limit = 120,
  seq = 0
const dim = (x) => (x ? x.join(' × ') : '—')
function reset() {
  seq++
  const demo = example()
  adapter = validate(demo.adapter)
  base = validate(demo.base)
  mode = 'demo'
  $('#aName').textContent = say('Demo · PEFT LoRA')
  $('#bName').textContent = say('Demo · grouped attention')
  $('#transpose').checked = false
  notice()
  render()
}
async function load(files, isAdapter) {
  const job = ++seq
  notice('Reading headers only…')
  const shards = []
  for (const file of files) shards.push(await fromFile(file))
  if (job !== seq) return
  const header = combine(shards)
  if (mode === 'demo') {
    adapter = base = null
    mode = 'files'
    $('#aName').textContent = say('Waiting for adapter')
    $('#bName').textContent = say('Waiting for model')
  }
  if (isAdapter) {
    adapter = header
    $('#aName').textContent = files[0].name
  } else {
    base = header
    $('#bName').textContent =
      files.length === 1
        ? files[0].name
        : say(files.length + ' model shards', files.length + ' 个底模分片')
  }
  notice()
  render()
}
function render() {
  report = null
  $('#download').disabled = true
  $('#result').hidden = true
  $('#mode').textContent = mode === 'demo' ? say('Synthetic example') : say('Local files')
  $('#find').value = ''
  limit = 120
  if (!base || !adapter) {
    notice('Choose the other file to compare.')
    return
  }
  try {
    report = match(adapter, base, $('#transpose').checked)
  } catch (e) {
    notice(e.message, true)
    return
  }
  $('#download').disabled = false
  $('#result').hidden = false
  $('#only').checked = report.review > 0
  drawReport()
}
function drawReport() {
  $('#counts').textContent = say(
    `${report.matched} matched · ${report.review} review · ${report.targets} targets`,
    `${report.matched} 项匹配 · ${report.review} 项待复核 · 共 ${report.targets} 项`,
  )
  const tiles = [...report.rows].sort((a, b) =>
    a.path.localeCompare(b.path, 'en', { numeric: true }),
  )
  $('#cells').innerHTML = tiles
    .slice(0, 1024)
    .map((r, i) => {
      const layer = r.path.match(/\.(\d+)\./)?.[1] || ''
      const title =
        r.path + ' · ' + (r.reasons.map((reason) => say(reason)).join(', ') || say('shape match'))
      const short = layer + ' ' + r.path.split('.').at(-1).replace('_proj', '').slice(0, 4)
      return `<button class="${r.ok ? '' : 'bad'}" title="${esc(title)}" aria-label="${esc(title)}" data-i="${i}">${esc(short)}</button>`
    })
    .join('')
  $('#cells').onclick = (e) => {
    const i = e.target.dataset.i
    if (i === undefined) return
    $('#find').value = tiles[i].path
    $('#only').checked = false
    table()
  }
  $('#hint').textContent = say(
    `${report.baseTensors} base tensors · ${report.ignored.length} unsupported or non-LoRA entries skipped. ${report.targets > 1024 ? 'Map shows the first 1,024 targets. ' : ''}The JSON includes full tensor names and all findings.`,
    `底模共有 ${report.baseTensors} 个张量 · 已跳过 ${report.ignored.length} 条不支持或非 LoRA 的记录。${report.targets > 1024 ? '图中仅显示前 1024 项。' : ''}JSON 包含完整张量名称和全部检查结果。`,
  )
  table()
}
function table() {
  if (!report) return
  const q = $('#find').value.toLowerCase().trim()
  const rows = report.rows.filter(
    (x) =>
      (!$('#only').checked || !x.ok) &&
      [x.path, x.slot, ...x.reasons, ...x.reasons.map((reason) => say(reason))]
        .join(' ')
        .toLowerCase()
        .includes(q),
  )
  $('#rows').innerHTML =
    rows
      .slice(0, limit)
      .map(
        (x) =>
          `<tr><td>${esc(x.path)}${x.slot ? ' [' + esc(x.slot) + ']' : ''}</td><td>${dim(x.a)}<br>${dim(x.b)}</td><td>${dim(x.expected)}</td><td>${dim(x.baseShape)}</td><td class="${x.ok ? 'good' : 'bad'}">${x.reasons.map((reason) => esc(say(reason))).join('<br>') || say('shape match')}</td></tr>`,
      )
      .join('') || `<tr><td colspan="5">${say('No findings match these filters.')}</td></tr>`
  $('#more').hidden = rows.length <= limit
}
const accept = '.safetensors,.json'
pick('#pickA', accept, (f) => load([f], true))
pick('#pickB', accept, (fs) => load(fs, false), true)
drop('#adapter', (f) => load([f], true))
drop('#model', (fs) => load(fs, false), true)
$('#sample').onclick = reset
$('#transpose').onchange = render
$('#only').onchange = $('#find').oninput = () => {
  limit = 120
  table()
}
$('#more').onclick = () => {
  limit += 120
  table()
}
$('#card').onclick = () => save('shape-map.svg', Shapecheck.card(report), 'image/svg+xml')
$('#download').onclick = () => save('lora-shapes.json', JSON.stringify(report, null, 2))
reset()

LocaleUI.onChange(() => {
  $('#mode').textContent = mode === 'demo' ? say('Synthetic example') : say('Local files')
  if (mode === 'demo') {
    $('#aName').textContent = say('Demo · PEFT LoRA')
    $('#bName').textContent = say('Demo · grouped attention')
  }
  if (!adapter) $('#aName').textContent = say('Waiting for adapter')
  if (!base) $('#bName').textContent = say('Waiting for model')
  if (report) drawReport()
})
