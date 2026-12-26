# LoRA Shapecheck · 加载前检查矩阵

[在线检查](https://anlan666.github.io/lora-shapecheck/?lang=zh) · [English](README.md) · [示例文件](examples)

页面右上角可切换中英文。文中的英文按钮名对应英文界面。

先选一个 LoRA，再一次性选中底模的所有 safetensors 分片。红色方块代表需要核对的投影。点击可查看矩阵 A、B 的形状、期望尺寸和底模实际尺寸。内置样例有 32 组投影，包含 4 种故意设置的问题。

![投影尺寸检查结果](media/map.svg)

标准线性层要求 A 为 [秩, 输入]，B 为 [输出, 秩]，底模为 [输出, 输入]。仅当底模按相反方向保存时，才勾选 **Fan-in, fan-out**。支持常见 PEFT 的 lora_A 和 lora_B，以及 down 和 up 键名。不会按相似的名字猜测缺失层。

用浏览器离线检查时，解压[源码](https://github.com/anlan666/lora-shapecheck/archive/refs/heads/main.zip)后打开 `docs/index.html`。命令行使用 Node.js 20+。

```sh
node cli.js adapter_model.safetensors ./weights/model-*.safetensors
node cli.js examples/adapter.json examples/base.json --json
node --test
```

退出码 0 表示全部匹配，1 表示存在待核对项或跳过的张量，2 表示输入无效或不受支持。样例返回 1。SVG 隐去张量名，JSON 保留完整名称。二进制文件仅读取文件头，单个头上限 100 MB。JSON 只校验形状信息。无法判断模型版本、权重质量、量化布局或实际推理效果。

<!-- portable -->

## 打包为单个网页

在仓库根目录用 Node.js 20 或更新版本运行下面的命令。生成的 `lora-shapecheck.html` 自带脚本、样式、图标和 MIT 许可证。可以复制到另一台机器离线使用，外部文档链接仍需要联网。

```sh
node scripts/standalone.js > lora-shapecheck.html
node --test
```

<!-- related -->

## 相关工具

[用 HF Cache Carry 把模型缓存带到离线机器](https://github.com/anlan666/hf-cache-carry) · [浏览全部十款工具](https://anlan666.github.io/anlan3422/?lang=zh)
