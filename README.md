# Grounded VQA with QLoRA

**Joint Answer Generation and Object Localization with Qwen3-VL-2B-Instruct**

给模型一张自然图像和一个英文问题，生成短答案以及问题所指目标的边界框。例如，问题 “What is the right-hand person holding? Box the right-hand person.” 要求回答所持物品，并框出右侧的人。仓库使用 GQA 场景图构造这两种监督信号，基座为 Qwen3-VL-2B-Instruct。

[方法概览](#方法概览) · [实验与指标](#实验与指标) · [快速开始](#快速开始) · [训练与评估](#训练与评估) · [参考资料](#参考资料)

## 方法概览

| 模块 | 作用 | 代码入口 |
| --- | --- | --- |
| 数据构造 | 从 GQA 场景图生成颜色题、持物题与同图双问 | [`prepare_data.py`](prepare_data.py) · [`pair_data.py`](pair_data.py) |
| 训练与推理 | 使用 QLoRA 微调，支持逐题生成和双问联合生成 | [`vlm.py`](vlm.py) |
| 评估与诊断 | 统计答案、定位和双问全对率，检查预测框重叠 | [`evaluate.py`](evaluate.py) · [`paired.py`](paired.py) |
| 样本复核 | 并排查看参考标注与两组预测 | [`review.py`](review.py) |

## 实验与指标

### 同图双问能减少两个框指向同一处吗？

把同一张图上左右两个同类目标的颜色问题放入一次生成，模型依次给出两个答案和框。一次图像编码服务两道题，节约出的视觉输入用于提高分辨率。主要比较在开发集上选定，逐题低档 L 对联合中档 M。两组均经过专项 QLoRA 训练。

| 推理档位 | 每次输入的视觉 token 预算 |
| --- | ---: |
| 低档 L | 64–160 |
| 中档 M | 256–320 |

**160 张异色留出图**中，两题都答对且框对的图片从 **45 张增至 53 张**，每题平均视觉 token 从 **148.37 降至 137.54**。12 张由错转对、4 张由对转错，绝对差为 +5.0 个百分点，按图配对 bootstrap 的近似 95% 区间为 [0.0, 10.0] 个百分点。该区间包含零，实验只使用一个训练种子。

| 异色测试方案 | 视觉 token / 题 | 答案 / 320 | 框 / 320 | 联合 / 320 | 双问全对 / 160 | 两框高重叠 / 160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐题 L | 148.37 | 194 | 200 | 169 | 45 | 19 |
| 联合 M | 137.54 | 206 | 206 | 174 | 53 | 6 |
| 联合 L | 74.18 | 202 | 199 | 168 | 49 | 7 |
| 逐题 M | 275.07 | 204 | 206 | 174 | 53 | 20 |
| 混合训练联合 M | 137.54 | 200 | 204 | 170 | 48 | 14 |

单题联合正确要求答案归一化匹配且框对参考标注的 IoU ≥ 0.5。双问全对要求同图两侧各自联合正确。两个预测框彼此 IoU ≥ 0.5 记为高重叠。左右标注框水平分离，重复定位是值得单独检查的错误。

主比较中高重叠从 19/160 减至 6/160，预测框命中另一侧标注的题数从 20/320 减至 14/320。高重叠和对侧命中为探索性诊断。

**控制分辨率后**，逐题 M 和联合 M 的联合正确数同为 174/320，双问全对同为 53/160。两组全对结果有 7 张转对、7 张转错，差的近似 95% 区间为 [−4.38, +4.38] 个百分点。联合 M 的摊销视觉输入减半，预测框高重叠从 20/160 降至 6/160。逐题 L 和联合 L 的高重叠也从 19/160 降至 7/160。主比较的 5 个百分点包含提高分辨率的影响。这里没有跨请求的图像缓存，节省比例以每问独立编码为基准。

### 同色压力测试与训练数据对照

如果训练和测试的左右答案总是不同，模型可能倾向于避免重复颜色。为此另取 64 张同色图，推理提示保持一致。以下各列均为图数。

| 方案 | 输出同色 | 两个答案均正确 | 两个框均正确 | 双问全对 | 两框高重叠 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逐题 L | 47 | 38 | 28 | 16 | 17 |
| 联合 M | 37 | 32 | 39 | 23 | 2 |
| 混合训练联合 M | 50 | 42 | 42 | 30 | 5 |

联合 M 在同色图上的双问全对从 16/64 增至 23/64，同时两个答案都对的图片从 38 张降至 32 张。把四分之一训练图换为同色后，相对纯异色训练的联合 M，同色全对从 23/64 提高到 30/64，异色全对从 53/160 回落到 48/160。对应配对差的近似 95% 区间分别为 [+4.69, +18.75] 和 [−6.25, 0.00] 个百分点。

> **评估范围**
>
> 这些是从 GQA 场景图派生的英文模板题。异色测试里 74/160 张问 shirt，同色测试里 22/64 张问 shoe，混合训练也改变了类别分布。两种序列组织的损失权重、答案上下文和解码长度有差异。视觉 token 由 `image_grid_thw` 的乘积除以空间合并因子的平方计算，联合输出再按两题均摊。该指标只统计输入图像位置，端到端耗时还受文本、解码和批处理影响。

### 首轮实验

在 RTX 4060 Laptop 8 GB 上使用 QLoRA 训练 1 轮，共 128 道题、103 张图。优化器为 AdamW，学习率 1e-4，累积 4 个单样本梯度后更新一次，共 32 步。随机种子为 42，可训练参数为 1,605,632。PyTorch 记录的训练峰值分配显存为 2,603 MiB，峰值预留显存为 4,088 MiB。

两组均使用 4-bit 基座、相同提示词、贪心解码和推理批量 4。在 80 张图的 100 道开发题上，两组都生成了 100 条可解析的答案和边界框。

| 评测范围 | 指标 | 基座 | QLoRA |
| --- | --- | ---: | ---: |
| 全部 100 题 | 答案正确 | 50/100 | 60/100 |
| 全部 100 题 | 框 IoU ≥ 0.5 | 48/100 | 65/100 |
| 全部 100 题 | 答案和定位同时正确 | 23/100 | 41/100 |
| 持物关系 | 联合正确 | 1/35 | 21/35 |
| 颜色属性 | 联合正确 | 22/65 | 20/65 |
| 同图左右双问 | 两题都联合正确 | 4/20 组 | 2/20 组 |

逐题对照发现，微调后有 23 题从错变对，5 题从对变错。主要收益来自持物题，颜色题和左右双问仍需改进。双问是开发集中的 40 道题，每组共享一张图片。以上结果只反映这批自建模板题的单次实验，GQA 官方榜单使用不同的题目与评测协议。另有 52 张图的 64 道题留作后续测试。

运行下方的[首轮实验命令](#首轮微调与评估)后，在页面中搜索样本 ID 即可查看原图和三个框。

- `2343773-920263-holding` 问人在拿什么，并要求框出人。两个模型均回答 `bat`，人物框的 IoU 从 0.036 提高到 0.981。
- `713188-1580144-color` 问冲浪板的颜色。两次回答都是 `blue`，微调后的预测框左边界扩到了图像边缘，IoU 从 0.763 降至 0.494，刚好低于阈值。

## 快速开始

### 环境配置

| 运行平台 | Python | PyTorch | torchvision |
| --- | --- | --- | --- |
| Windows · PowerShell · RTX 4060 Laptop 8 GB | 3.10 | 2.5.1+cu121 | 0.20.1+cu121 |

在仓库根目录，使用已装有 CUDA 版 PyTorch 的 Python 3.10 环境运行以下命令。项目虚拟环境可以复用已有的 PyTorch。新机器可先安装对应平台的 PyTorch 与 torchvision。

```powershell
python -m venv --system-site-packages .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest -v test_grounding
```

### 数据与模型

```powershell
& $py prepare_data.py
& $py fetch_images.py
& $py prepare_model.py
& $py review.py --data data/dev.jsonl --out runs/dev-review.html
```

数据脚本默认生成 128 道训练题、100 道开发题和 64 道留出题。训练与开发来自 GQA 官方训练场景图，按图像 ID 的哈希隔离。留出题来自官方验证场景图。它们是本项目定义的派生问答。每个划分包含颜色题、持物关系题和一部分同图双问。左右双问要求标注中两个同类目标的框在水平方向分离、各自答案唯一且互不相同。保留的原始图像 ID 和目标 ID 可追溯到场景图。场景图可能遗漏物体或关系，开发集提供逐图核验页面。

原图下载器只提取清单中的 JPEG，并与官方 ZIP 的 CRC 核对。已有完整压缩包时可用 `fetch_images.py --archive 路径/images.zip`。下载中断后重跑会复用已完成文件。模型清单锁定仓库修订版并校验文件摘要，模型存入 `models/Qwen3-VL-2B-Instruct/`。需要调整数据量时向 `prepare_data.py` 传入 `--train`、`--dev`、`--test`，再运行图片下载器。

## 训练与评估

### 首轮微调与评估

```powershell
& $py vlm.py predict --data data/dev.jsonl --out runs/base-dev.jsonl
& $py evaluate.py --data data/dev.jsonl --predictions runs/base-dev.jsonl --out runs/base-dev-metrics.json

& $py vlm.py train --data data/train.jsonl --out runs/adapter --steps 32 --accum 4
& $py vlm.py predict --adapter runs/adapter --data data/dev.jsonl --out runs/lora-dev.jsonl
& $py evaluate.py --data data/dev.jsonl --predictions runs/lora-dev.jsonl --out runs/lora-dev-metrics.json
& $py review.py --data data/dev.jsonl --compare runs/base-dev.jsonl runs/lora-dev.jsonl --out runs/comparison.html
```

用浏览器打开 `runs/comparison.html` 即可并排查看标注、基座和适配器的结果。绿色框表示参考标注或联合正确，橙色框表示联合判定失败。页面使用相对路径访问 `data/images/`。重复训练时请为 `--out` 指定新的目录，并相应调整预测时的 `--adapter`。

训练使用 4-bit NF4、语言模型注意力层的 Q/V LoRA（秩 8）、冻结视觉编码器、单样本微批和梯度检查点。默认视觉预算为 160 个视觉 token，训练损失只计算助手回答及其结束标记。同一配置和提示词用于基线与适配器推理。训练目录保存适配器和显存、梯度累计及训练步数记录。

评测把 0–1000 相对坐标映射回原图。联合正确要求归一化短答案匹配，且预测框与参考框的 IoU ≥ 0.5。同时统计答案准确率、定位正确率、格式有效率，以及成对问题两题都联合正确的比例。缺失预测也计入分母。格式评分接受直接输出的 JSON 或单个 Markdown JSON 代码块。测试集用于选定方案之后的最终评估。

### 复现双问实验

依次完成上面的环境、基础数据和模型准备。默认情况下，以下命令会跳过已验证的图片。代码会排除首轮的 235 张图，并在 GQA 训练场景图中按原哈希规则选取训练和开发图。两组留出图来自 GQA 验证场景图。采样种子 73，每图一对，训练种子 42。

```powershell
& $py pair_data.py
& $py fetch_images.py --splits pair_train pair_mix pair_dev pair_test pair_same

& $py vlm.py train --data data/pair_train.jsonl --out runs/independent --layout independent --steps 64 --accum 4
& $py vlm.py train --data data/pair_train.jsonl --out runs/packed --layout packed --steps 64 --accum 2
& $py vlm.py train --data data/pair_mix.jsonl --out runs/mix --layout packed --steps 64 --accum 2
```

三次都从同一量化基座开始，训练均用低档预算。每次优化更新覆盖两张图、四个问题。逐题组对同图先左后右，联合组按 `left`、`right` 顺序输出一个 JSON，每个键对应一组 `answer` 和 `bbox_2d`。前两组用相同的 128 张异色图、相同图序。混合组将训练清单中每第四对替换成同色问题，保留 96 张异色图，另取 32 张同色图。各组都跑一轮。

以下 PowerShell 函数用两个档位复现三组模型推理。每条命令从指定适配器加载参数，批量 16 按输入序列计。推理为贪心解码，逐题最多生成 96 个 token，联合最多 128 个。

```powershell
function Invoke-PairRun($split, $modelName, $level) {
    $layout = if ($modelName -eq "independent") { "independent" } else { "packed" }
    $bounds = if ($level -eq "low") { 64,160 } else { 256,320 }
    $opts = @("--data", "data/pair_$split.jsonl", "--adapter", "runs/$modelName",
              "--layout", $layout, "--batch-size", 16,
              "--min-visual-tokens", $bounds[0], "--visual-tokens", $bounds[1],
              "--out", "runs/$modelName-$split-$level.jsonl")
    & $py vlm.py predict @opts
    if ($LASTEXITCODE -ne 0) { throw "Prediction failed" }
}

Invoke-PairRun dev independent low
Invoke-PairRun dev packed low
Invoke-PairRun dev packed mid

Invoke-PairRun test independent low
Invoke-PairRun test packed mid
Invoke-PairRun test packed low
Invoke-PairRun test independent mid
Invoke-PairRun test mix mid
Invoke-PairRun same independent low
Invoke-PairRun same packed mid
Invoke-PairRun same mix mid
```

### 双问评估与样本复核

```powershell
& $py paired.py --data data/pair_test.jsonl --predictions runs/independent-test-low.jsonl runs/packed-test-mid.jsonl runs/mix-test-mid.jsonl runs/packed-test-low.jsonl runs/independent-test-mid.jsonl --out runs/test-summary.json
& $py paired.py --data data/pair_same.jsonl --predictions runs/independent-same-low.jsonl runs/packed-same-mid.jsonl runs/mix-same-mid.jsonl --out runs/same-summary.json
& $py review.py --data data/pair_test.jsonl --compare runs/independent-test-low.jsonl runs/packed-test-mid.jsonl --labels Independent-L Packed-M --out runs/pair-comparison.html
```

`paired.py` 用第一个预测文件作参照。把联合 M 的预测文件放在首位可以复算混合训练相对联合 M 的差值。每次重采样以整张图为单位，两个方法使用相同图像索引，共 5,000 次，随机种子为 42。缺失、重复或陌生 ID 会报错。生成失败仍保留记录，缺少左右键的联合输出两侧均失败。联合输出原文保存在左题记录的 `packed_raw`。

在对照页面搜索 `2347454` 可查看右侧碗的颜色与框同时纠正的例子。搜索 `2317027` 可查看右侧椅子的框更准确但颜色答错的例子。

## 参考资料

- [GQA 官方数据和标注格式](https://cs.stanford.edu/people/dorarad/gqa/download.html)
- [Qwen3-VL-2B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)
- [LoRA](https://arxiv.org/abs/2106.09685) 与 [QLoRA](https://arxiv.org/abs/2305.14314)
- [Multiple-Question Multiple-Answer Text-VQA](https://arxiv.org/abs/2311.08622) 探讨了同图多问。本项目聚焦左右指代下的答案与框联合生成、视觉输入预算和同色偏差。
