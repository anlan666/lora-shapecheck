function say(english, translated) {
  return LocaleUI.text(english, translated)
}

const LocaleUI = (() => {
  // Capture the original interface before app.js reads files or builds tables.
  // Never search through transcripts, file names, imported rows or editor text.
  const labels = {
    'Local processing · No uploads': '本机处理 · 文件不上传',
    Documentation: '使用说明',
    'Report an issue': '反馈问题',
    'Show more': '显示更多',
    'Filter layer or issue': '搜索层名称或问题',
    'Will this LoRA fit?': '这个 LoRA 能匹配底模吗？',
    'Test a linear adapter against a model before allocating VRAM. Only safetensors headers enter the comparison.':
      '分配显存前，先对照底模检查线性适配器。只读取 safetensors 文件头。',
    'Reset to demo': '恢复示例',
    '01 / Adapter': '01 / 适配器',
    'Demo · PEFT LoRA': '示例 · PEFT LoRA',
    'Choose adapter': '选择适配器',
    '02 / Base': '02 / 底模',
    'Demo · grouped attention': '示例 · 分组注意力',
    'Choose model shards': '选择底模分片',
    '03 / Orientation': '03 / 权重方向',
    'Fan-in, fan-out': '交换输入与输出轴',
    'Export findings': '导出检查结果',
    'Synthetic example': '合成示例',
    'Drop .safetensors or header JSON on either panel. Select all base shards together.':
      '将 .safetensors 或文件头 JSON 拖到对应面板。底模有多个分片时请一次选全。',
    'Projection map': '投影矩阵图',
    '● Matched': '● 匹配',
    '● Review': '● 需复核',
    'Pick a tile to inspect one projection': '点选图块，检查对应的投影矩阵',
    'Shape report': '维度检查报告',
    'Review only': '仅看需复核项',
    'Adapter target': '适配器目标',
    Expected: '预期维度',
    Base: '底模维度',
    Finding: '结论',
    'Save anonymous SVG': '保存匿名 SVG',
    'What a match means': '匹配意味着什么？',
    'For A = [rank, in] and B = [out, rank], the base weight needs [out, in]. Fan-in, fan-out swaps the expected axes. We check names and dimensions only. Adapter values, architecture, tokenizer, quantization and model behavior remain unverified. No weights are executed.':
      '若 A 为 [秩, 输入]，B 为 [输出, 秩]，底模权重应为 [输出, 输入]。交换输入与输出轴会颠倒预期维度。这里只检查名称和维度，不执行权重，也不验证权重值、模型架构、分词器、量化方式或实际运行效果。',
    'LoRA Shapecheck · MIT · No telemetry': 'LoRA Shapecheck · MIT · 无遥测',
    'Reading headers only…': '正在读取文件头…',
    'Waiting for adapter': '等待选择适配器',
    'Waiting for model': '等待选择底模',
    'Choose the other file to compare.': '请补齐另一组文件后再对比。',
    'Local files': '本地文件',
    'shape match': '维度匹配',
    'missing B': '缺少 B',
    'missing A': '缺少 A',
    'expected non-empty linear matrices': '需要非空线性矩阵',
    'rank mismatch': '秩不匹配',
    'base target absent': '底模中找不到此目标',
    'ambiguous base name': '底模名称匹配多项',
    'base is not a matrix': '底模权重不是二维矩阵',
    'reversed dimensions': '维度相反',
    'shape mismatch': '维度不匹配',
    'No findings match these filters.': '没有符合条件的结果。',
  }
  const toggle = document.getElementById('language')
  const url = new URL(location.href)
  const preference = url.searchParams.get('lang')
  let chinese =
    preference === 'zh' || (!preference && navigator.language?.toLowerCase().startsWith('zh'))
  const text = (en, zh) => (chinese ? (zh ?? (Object.hasOwn(labels, en) ? labels[en] : en)) : en)
  const slots = []
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    if (node.parentElement.closest('script,textarea,style,code,pre,noscript,svg')) continue
    const original = node.data
    const key = original.trim().replace(/\s+/g, ' ')
    if (!Object.hasOwn(labels, key)) continue
    // Preserve whitespace around inline code, labels and buttons.
    const zh =
      original.slice(0, original.indexOf(original.trim())) +
      labels[key] +
      original.slice(original.trimEnd().length)
    const target = node
    slots.push(() => {
      if (target.isConnected) target.data = chinese ? zh : original
    })
  }
  for (const el of document.querySelectorAll('[placeholder],[aria-label]')) {
    for (const attr of ['placeholder', 'aria-label']) {
      const original = el.getAttribute(attr)
      if (original && Object.hasOwn(labels, original))
        slots.push(() => el.setAttribute(attr, text(original)))
    }
  }
  function apply() {
    document.documentElement.lang = chinese ? 'zh-CN' : 'en'
    toggle.textContent = chinese ? 'English' : '中文'
    toggle.lang = chinese ? 'en' : 'zh-CN'
    for (const change of slots) change()
  }
  let refresh = () => {}
  toggle.onclick = () => {
    chinese = !chinese
    if (location.protocol === 'http:' || location.protocol === 'https:') {
      url.searchParams.set('lang', chinese ? 'zh' : 'en')
      try {
        history.replaceState(null, '', url)
      } catch {}
    }
    apply()
    refresh()
  }
  apply()
  return {
    text,
    onChange(handler) {
      refresh = handler
    },
  }
})()
