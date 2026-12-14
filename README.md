# Grounded VQA with QLoRA

给模型一张自然图像和一个英文问题，生成短答案以及问题所指目标的边界框。例如，问题 “What is the right-hand person holding? Box the right-hand person.” 要求回答所持物品，并框出右侧的人。仓库使用 GQA 场景图构造这两种监督信号，基座为 Qwen3-VL-2B-Instruct。

## 首轮实验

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

**两个可复核的案例**。运行下方比较命令后，在页面中搜索样本 ID 即可查看原图和三个框。

- `2343773-920263-holding` 问人在拿什么，并要求框出人。两个模型均回答 `bat`，人物框的 IoU 从 0.036 提高到 0.981。
- `713188-1580144-color` 问冲浪板的颜色。两次回答都是 `blue`，微调后的预测框左边界扩到了图像边缘，IoU 从 0.763 降至 0.494，刚好低于阈值。

## 本地环境

在已装有 CUDA 版 PyTorch 的 Python 3.10 环境中运行以下 PowerShell 命令。项目虚拟环境可以复用已有的 PyTorch。新机器可先安装对应平台的 PyTorch 与 torchvision。本机使用 PyTorch 2.5.1+cu121 和 torchvision 0.20.1+cu121。

```powershell
python -m venv --system-site-packages .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest -v test_grounding
```

## 准备数据和模型

```powershell
& $py prepare_data.py
& $py fetch_images.py
& $py prepare_model.py
& $py review.py --data data/dev.jsonl --out runs/dev-review.html
```

数据脚本默认生成 128 道训练题、100 道开发题和 64 道留出题。训练与开发来自 GQA 官方训练场景图，按图像 ID 的哈希隔离；留出题来自官方验证场景图。它们是本项目定义的派生问答。每个划分包含颜色题、持物关系题和一部分同图双问。左右双问要求标注中两个同类目标的框在水平方向分离、各自答案唯一且互不相同。保留的原始图像 ID 和目标 ID 可追溯到场景图。场景图可能遗漏物体或关系，开发集提供逐图核验页面。

原图下载器只提取清单中的 JPEG，并与官方 ZIP 的 CRC 核对。已有完整压缩包时可用 `fetch_images.py --archive 路径/images.zip`。下载中断后重跑会复用已完成文件。模型清单锁定仓库修订版并校验文件摘要，模型存入 `models/Qwen3-VL-2B-Instruct/`。需要调整数据量时向 `prepare_data.py` 传入 `--train`、`--dev`、`--test`，再运行图片下载器。

## 推理、微调与评测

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

## 来源

- [GQA 官方数据和标注格式](https://cs.stanford.edu/people/dorarad/gqa/download.html)
- [Qwen3-VL-2B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
