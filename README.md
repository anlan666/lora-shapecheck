# LoRA Shapecheck

**Will this adapter fit the model on disk?** Check linear LoRA ranks and projection dimensions across safetensors shards before starting an inference job. No GPU, Python environment or model upload.

[Inspect the example](https://anlan666.github.io/lora-shapecheck/) · [中文指南](README.zh-CN.md) · [Example headers](examples) · [MIT](LICENSE)

![Anonymous shape map from the bundled eight-layer fixture](media/map.svg)

One of the sample key projections produces 2,048 values. The base expects 1,024. Three more targets have a missing layer, a rank mismatch and an unpaired matrix. Select any red tile to isolate its dimensions.

## Two ways to check

**Browser.** Choose a LoRA file, then select **all** base weight shards in the second panel. Click an individual projection, or filter by a partial layer name. The SVG omits tensor names. The JSON contains the full report. To work offline, extract the [source archive](https://github.com/anlan666/lora-shapecheck/archive/refs/heads/main.zip) and double-click `docs/index.html`.

**CLI.** Use Node.js 20+ from the repository root. No dependencies.

```sh
node cli.js adapter_model.safetensors ./weights/model-*.safetensors
node cli.js adapter_model.safetensors model.safetensors --json > shapes.json
# Deliberately incompatible example, exits 1
node cli.js examples/adapter.json examples/base.json
node --test
```

Exit 0 means every recognized target matched and no extra adapter tensor was skipped. Exit 1 asks for review, including ignored tensors. Exit 2 indicates unreadable or unsupported input. Use `--transpose` only when the base stores fan-in first.

## How the check works

1. Read the eight-byte little-endian header length, then exactly the JSON header region. Check bounds, gaps, overlaps and known dtype sizes. [Safetensors format](https://github.com/safetensors/safetensors#format). A range test simulates a 16 GiB payload without allocating it.
2. Group [PEFT keys](https://huggingface.co/docs/peft/developer_guides/checkpoint) by module and optional slot. Pair `lora_A` with `lora_B` or `lora_down` with `lora_up`. Try the literal target and a single stripped `base_model.model.` prefix. Ambiguous matches are reported.
3. A of shape [r, input] and B of shape [output, r] must share the rank and match [output, input] in the base. Grouped-query attention can give K and V different widths from Q.

The plain JSON examples are header maps with shapes and dtypes. JSON input bypasses binary layout checks. An index file alone lacks shapes. Binary headers are limited to 100 MB each. No tensor values are read. Quantized packing, embeddings, convolutional adapters, merged QKV layouts, model revisions, tokenizer compatibility and actual quality are outside this test. This is a preflight, not a full format validator.

For a new naming convention, contribute a tiny pair of synthetic header maps and the expected result in [test](test). Please keep model files out of issues.

<!-- portable -->

## Carry a single HTML file

Open the demo in [English](https://anlan666.github.io/lora-shapecheck/?lang=en) or [简体中文](https://anlan666.github.io/lora-shapecheck/?lang=zh). Switch languages from the header. With Node.js 20+ you can also turn a reviewed checkout into one self-contained file. Keep it on a USB drive or use it on a machine without internet access.

```sh
node scripts/standalone.js > lora-shapecheck.html
node --test
```

Open `lora-shapecheck.html` in a modern desktop browser. Each script, the stylesheet, the icon and the MIT license are included. The builder reads the checked-in files only. It has no access to a browser session. Documentation links still need a network connection.

<!-- related -->

## Related tools

Use [HF Cache Carry](https://github.com/anlan666/hf-cache-carry) to take a cached model to an offline machine. [Browse all ten demos](https://anlan666.github.io/anlan3422/).
