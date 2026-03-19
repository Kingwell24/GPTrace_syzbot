# GPTrace syzbot smoke test 落地流程文档

## 1. 文档目的

本文档面向两类执行者：

- **本地 agent**：负责按照固定步骤完成目录检查、syzbot 报告预处理、文件落盘、调用 GPTrace 脚本、收集输出结果。
- **人工操作人**：负责在云端手动部署和验证本地开源 embedding 模型 `stella_en_1.5B_v5`，并在 agent 执行前提供可用的模型服务或可用的本地调用环境。

本文档只覆盖当前 **smoke test** 阶段，即：

1. 用 5 个 syzbot bug case 跑通 GPTrace 数据链路。
2. 验证 syzbot 原始 KASAN/KMSAN 报告能够被稳定转换为 GPTrace 所需输入。
3. 在本地开源模型接入后，完成 embedding、clustering、analysis 三段流程。
4. 得到可解释的初步结果，为后续扩大样本规模做准备。

---

## 2. 当前目录结构评估

你当前的目录组织总体上是 **适配后续 smoke test 的**，不需要大改，但建议做一次小幅整理，原因是这样更利于 agent 机械执行、也更利于后续扩展到正式实验。

当前关键结构：

```text
根目录/
├── gptrace/
│   ├── src/gptrace/
│   │   ├── clustering.py
│   │   ├── embeddings.py
│   │   ├── gptrace.py
│   │   ├── ground_truth_analysis.py
│   │   ├── local_llm_api.py
│   │   ├── local_llm_api_stella_fix.diff
│   │   ├── preprocessing.py
│   │   └── syzbot_to_gptrace.py
│   └── ...
├── smoke test/
│   ├── cases/
│   │   ├── 1ab243d3eebb2aabf4a4/
│   │   │   ├── meta.txt
│   │   │   ├── crash_*.txt
│   │   ├── 092bbab7da235a02a03a/
│   │   ├── b4444e3c972a7a124187/
│   │   ├── c686c6b197d10ff3a749/
│   │   └── ea1cd4aa4d1e98458a55/
│   └── cases_meta.txt
```

### 2.1 结论

这个结构 **可以直接开始第一步预处理**，因为：

- 每个 bug 独立一个目录，天然适合作为 ground truth label。
- 每个目录里已经有 `meta.txt` 和多个 `crash_*.txt`，适合批处理。
- GPTrace 的评估脚本本身就很适合按“父目录名 = 标签”来组织数据。

### 2.2 推荐优化

建议在 `smoke test/` 下新增一个统一输出区，避免把中间产物和原始 case 混在一起。

推荐整理为：

```text
smoke test/
├── cases/                        # 原始输入，只读
│   ├── <extid>/
│   │   ├── meta.txt
│   │   └── crash_*.txt
├── prepared/                     # 第一步预处理后的数据
│   ├── traces/
│   │   ├── <extid>/
│   │   │   └── *.txt
│   ├── asan/
│   │   ├── <extid>/
│   │   │   └── *.txt
│   └── manifests/
│       └── preprocess_summary.json
├── embeddings/                   # 第二、三步生成的向量
│   ├── trace_embeddings.npy
│   ├── no_args_trace_embeddings.npy
│   └── asan_embeddings.npy
├── clustering/                   # 聚类输出
│   ├── labels.txt
│   ├── cluster_summary.json
│   └── hdbscan_search_log.txt
└── analysis/                     # 评估输出
    ├── metrics.txt
    └── report.md
```

### 2.3 为什么这样整理

原因有三点：

第一，`cases/` 保持只读，可以避免 agent 错误覆盖原始报告。

第二，后续你会反复调整预处理规则；把 `prepared/` 独立出来，便于重跑，不需要重新下载原始报告。

第三，embedding、clustering、analysis 三类输出本来就是不同阶段的工件，分开目录后，失败排查会容易很多。

---

## 3. smoke test 总体流程

整个 smoke test 建议按下面 4 个阶段推进：

### 阶段 A：目录检查与数据预处理

目标是把 `smoke test/cases/` 中的 syzbot 原始报告转换成 GPTrace 可消费的两类文本输入：

- `traces/`：主调用栈文本
- `asan/`：去除主调用栈后的 sanitizer 语义摘要文本

### 阶段 B：部署并接入 stella_en_1.5B_v5

目标是让 `local_llm_api.py` 能在本地或云端 GPU 环境中稳定返回 embedding。

### 阶段 C：运行 embedding 与 clustering

目标是用预处理后的 `traces/` 和 `asan/` 文本生成向量，并完成 HDBSCAN 聚类。

### 阶段 D：运行分析与人工判读

目标是得到 purity、inverse purity、F-measure 等指标，并结合 case 级输出人工解释结果。

---

## 4. 阶段 A：第一步预处理的详细执行方案

这一步是整个 smoke test 最重要的步骤。只要这一步做对，后面的 embedding、clustering、analysis 都是标准流程。

### 4.1 这一阶段要解决什么问题

GPTrace 原始流程假设输入已经是两类干净文本：

- stack trace
- ASan 报告语义内容

但 syzbot 给的是一份 **混合的原始 kernel sanitizer 报告**。其中通常包括：

- `BUG:` / `KASAN:` / `KMSAN:` 标题
- CPU/PID/Comm/硬件信息
- `Call Trace:` 主调用栈
- 寄存器、RIP、Code、RSP 等低层运行时信息
- 分配/释放相关上下文
- 内核任务信息

因此，第一步不能直接把 syzbot 原文喂给 GPTrace，而是要先拆开。

### 4.2 本阶段的输入与输出

#### 输入

- 输入目录：`smoke test/cases/`
- 每个子目录名为一个 bug 的 `extid`
- 每个子目录内有：
  - `meta.txt`
  - 若干个 `crash_*.txt`

#### 输出

- 输出目录：`smoke test/prepared/`
- 包含：
  - `traces/<extid>/*.txt`
  - `asan/<extid>/*.txt`
  - `manifests/preprocess_summary.json`

### 4.4 第一步执行前检查

agent 在正式处理前应先完成以下检查：

1. 确认 `smoke test/cases/` 存在。
2. 确认存在 5 个 bug 子目录。
3. 每个 bug 子目录里必须至少有：
   - `meta.txt`
   - 至少 1 个 `crash_*.txt`
4. 如果发现某个目录只有 `meta.txt` 没有 crash 报告，应停止并报错。
5. 如果输出目录 `smoke test/prepared/` 已存在，应先询问是否覆盖；若 agent 没有交互能力，则默认新建时间戳目录，例如：
   - `smoke test/prepared_20260319_01/`

### 4.5 第一步具体命令

你已经把 `syzbot_to_gptrace.py` 放到了：

```text
gptrace/src/gptrace/syzbot_to_gptrace.py
```

建议 agent 用下面这种方式调用：

```bash
cd <project_root>
python3 gptrace/src/gptrace/syzbot_to_gptrace.py \
  --input-dir "smoke test/cases" \
  --output-dir "smoke test/prepared"
```

如果脚本当前参数名不同，agent 应先运行：

```bash
python3 gptrace/src/gptrace/syzbot_to_gptrace.py --help
```

然后以 help 为准改写命令。

### 4.6 预处理完成后的目录验收

预处理完成后，必须验证下面几点：

#### 验收点 1：目录结构正确

应至少出现：

```text
smoke test/prepared/
├── traces/
├── asan/
└── manifests/
```

#### 验收点 2：case 数量匹配

如果 `cases/` 下有 5 个 bug 目录，那么：

- `prepared/traces/` 下也必须有 5 个 bug 目录
- `prepared/asan/` 下也必须有 5 个 bug 目录

#### 验收点 3：每个 crash 报告都被转换

例如：

```text
smoke test/cases/1ab243d3eebb2aabf4a4/
├── crash_2025-09-04_1522_report.txt
├── crash_2025-09-04_1631_report.txt
├── crash_2025-09-04_1724_report.txt
└── crash_2025-09-08_0853_report.txt
```

那么理论上应对应生成：

```text
smoke test/prepared/traces/1ab243d3eebb2aabf4a4/
├── crash_2025-09-04_1522_report.txt
├── crash_2025-09-04_1631_report.txt
├── crash_2025-09-04_1724_report.txt
└── crash_2025-09-08_0853_report.txt

smoke test/prepared/asan/1ab243d3eebb2aabf4a4/
├── crash_2025-09-04_1522_report.txt
├── crash_2025-09-04_1631_report.txt
├── crash_2025-09-04_1724_report.txt
└── crash_2025-09-08_0853_report.txt
```

#### 验收点 4：内容抽取方向正确

随机抽查每个 bug 至少 1 个样本：

- `traces/.../*.txt` 中应该主要是 `Call Trace:` 下的函数栈
- 不应被大段寄存器信息污染
- `asan/.../*.txt` 中应该保留 sanitizer 语义描述
- 不应包含完整主调用栈全文

### 4.7 发现预处理不理想时怎么修

如果验收发现以下问题，应这样处理：

#### 问题 A：trace 文件里还混入大量寄存器/RIP/Code 信息

处理方法：

- 修改 `syzbot_to_gptrace.py` 的 trace 提取规则
- 增加对下列行前缀的过滤：
  - `RIP:`
  - `RSP:`
  - `RAX:` `RBX:` `RCX:` 等寄存器行
  - `Code:`
  - `Hardware name:`
  - `Disabling lock debugging due to kernel taint`

#### 问题 B：asan 文件里还保留完整 `Call Trace:` 主栈

处理方法：

- 在 `syzbot_to_gptrace.py` 中，明确以 `Call Trace:` 为起始块，把这一段从 asan 输出中删掉
- 删除范围应直到下一个明显 section 或空白分隔

#### 问题 C：某些报告未识别出调用栈

处理方法：

- 给脚本补充对其他 kernel sanitizer 报告格式的兼容分支
- 优先兼容：
  - `Call Trace:`
  - `Allocated by task`
  - `Freed by task`
  - `BUG: KASAN:`
  - `BUG: KMSAN:`

### 4.8 第一阶段结束的标志

只有同时满足下面 3 点，才算第一阶段结束：

1. 5 个 case 全部完成转换。
2. 每个 case 的 `trace` 和 `asan` 文件数量与原始 crash 报告数量一致。
3. 人工抽查确认内容质量基本符合预期。

---

## 5. 阶段 B：手动部署和接入 stella_en_1.5B_v5

这一阶段不适合完全交给 agent，你需要人工完成。原因是 GPU 机器、模型下载、显存状态、网络环境和 Hugging Face 权限都具有现场不确定性。

### 5.1 本阶段目标

使 `gptrace/src/gptrace/local_llm_api.py` 能够在云端环境中成功加载 `stella_en_1.5B_v5` 并对输入文本返回 embedding。

### 5.2 模型选择

建议使用：

- 模型名称：`NovaSearch/stella_en_1.5B_v5`

这就是当前可用的 stella_en_1.5B_v5 页面对应模型名。你需要在 Hugging Face 上确认：

1. 模型页面存在
2. 权重文件可下载
3. 页面说明中可看到推荐使用方式
4. 页面说明中可看到推荐 `max_length` 和 prompt 用法

### 5.3 云端机器推荐

smoke test 阶段建议：

- GPU：RTX 3090 24GB 或 RTX 4090 24GB 起步
- CPU：至少 8 vCPU
- 内存：至少 32GB
- 磁盘：至少 80GB 可用空间

如果预算允许，48GB 显存机器更稳。

### 5.4 建议的环境准备方式

推荐使用 Python 3.10 或 3.11 的独立环境，不建议在系统 Python 上裸装。

示例：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### 5.5 安装依赖

进入 GPTrace 项目目录后安装运行依赖：

```bash
cd <project_root>/gptrace
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install sentence-transformers transformers accelerate scikit-learn hdbscan numpy tqdm
```

如果你使用项目自己的 `pyproject.toml` 或 `uv`，也可以按项目方式安装，但 smoke test 阶段优先以“能跑通”为目标。

### 5.6 手动下载与验证模型

#### 步骤 1：访问模型页

手动到 Hugging Face 搜索并打开：

- `NovaSearch/stella_en_1.5B_v5`

#### 步骤 2：确认模型说明

重点看以下信息：

- 推荐使用的 prompt 名称
- 推荐 embedding 维度
- 推荐 max sequence length
- 是否需要 `trust_remote_code=True`

#### 步骤 3：首次本地加载测试

在云端机器上运行最小脚本：

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "NovaSearch/stella_en_1.5B_v5",
    trust_remote_code=True,
    device="cuda"
)

texts = [
    "BUG: KASAN: null-ptr-deref in io_issue_sqe",
    "Call Trace: io_issue_sqe -> io_queue_sqe -> __io_submit_flush_completions"
]

emb = model.encode(texts, show_progress_bar=False)
print(type(emb), emb.shape)
```

成功标准：

- 模型能够加载
- GPU 被使用
- 能输出二维 embedding 张量或数组

### 5.7 `local_llm_api_stella_fix.diff` 怎么用

你已经把 diff 放进项目里了。这个 diff 的作用是：

- 调整 `local_llm_api.py` 中针对 stella 的配置
- 避免沿用不合理的超长 token limit
- 让 stella 的使用方式更贴近模型推荐配置

#### 使用方式一：直接打补丁

在项目根目录执行：

```bash
cd <project_root>/gptrace/src/gptrace
patch local_llm_api.py local_llm_api_stella_fix.diff
```

如果 patch 命令失败，则使用方式二。

#### 使用方式二：人工比对修改

1. 打开 `local_llm_api.py`
2. 打开 `local_llm_api_stella_fix.diff`
3. 按 diff 中的改动手工修改原文件
4. 保存后执行最小加载测试

#### 修改完成后必须验证

验证方法：

```bash
python3 -c "from gptrace.local_llm_api import *; print('import ok')"
```

如果这里导入失败，先不要进入 embedding 阶段。

### 5.8 stella 接入完成的验收标准

必须满足：

1. `local_llm_api.py` 可以成功导入。
2. 本地最小脚本可以返回 embedding。
3. GPU 显存占用稳定，无立刻 OOM。
4. 对 5 到 10 条文本批量编码时不报错。

---

## 6. 阶段 C：运行 embedding、clustering、analysis

前两步完成后，后面就是标准 GPTrace 流程，但仍建议按“小步可验收”的方式执行。

### 6.1 先做 embedding 小样本验证

在正式跑全部 5 个 case 前，先对 1 个 bug 的 2 到 4 个样本跑通 embedding。

#### 目标

确认下面三路输入都能产出向量：

- trace
- no-args trace
- asan

#### 说明

其中 `no-args trace` 一般由 GPTrace 自带的预处理逻辑从 trace 进一步生成。如果当前逻辑对 kernel 栈不理想，可以先只验证 trace 和 asan 两路是否正常。

### 6.2 正式跑 embedding

建议以 `prepared/` 为输入，输出到 `smoke test/embeddings/`。

执行时要记录以下信息：

- 使用的模型名
- 使用的 max_length
- 每批 batch size
- 输出维度
- 是否启用归一化

如果 GPTrace 默认脚本没有自动记录这些信息，建议人工写进日志文件：

```text
smoke test/embeddings/run_config.txt
```

### 6.3 正式跑 clustering

完成 embedding 后，继续运行聚类。建议保留以下输出：

- 每个样本对应的 cluster label
- HDBSCAN 参数
- 搜索过程中尝试过的配置
- 最终选择的最佳配置

输出建议落到：

```text
smoke test/clustering/
```

### 6.4 正式跑 analysis

运行 `ground_truth_analysis.py` 或对应分析流程，输出：

- purity
- inverse purity
- F-measure
- cluster 数量
- singleton 数量

输出建议落到：

```text
smoke test/analysis/
```

### 6.5 阶段 C 的推荐执行顺序

按下面顺序做，不要一口气全跑：

1. 1 个 bug 的 1 个样本，测试导入和单次 embedding
2. 1 个 bug 的全部样本，测试 embedding 目录输入是否正常
3. 5 个 bug 的全部样本，正式生成 embedding
4. 跑 clustering
5. 跑 analysis
6. 人工核对指标是否合理

---

## 7. 建议保留的实验记录

为了后面写实验部分，建议现在就开始保留以下记录。

### 7.1 数据记录

- 5 个 bug 的 extid 列表
- 每个 bug 的 crash 报告数量
- 每个 bug 的 subsystem 和 title

### 7.2 预处理记录

- 预处理脚本版本
- 处理时间
- 成功转换数量
- 失败或空结果数量
- 人工抽查备注

### 7.3 模型记录

- 模型名
- 模型来源页面
- 下载时间
- GPU 型号
- CUDA 版本
- 依赖版本

### 7.4 运行配置记录

- embedding 维度
- max_length
- batch size
- 是否启用 no-args trace
- clustering 参数

### 7.5 结果记录

- purity
- inverse purity
- F-measure
- 哪些 cluster 明显是误聚
- 哪些 bug 的内部样本被拆散

---

## 8. 给本地 agent 的建议执行模板

下面是一份可以直接交给 agent 的高层执行模板。

### 任务 1：目录检查

1. 遍历 `smoke test/cases/`
2. 列出所有 bug 目录
3. 检查每个目录是否含 `meta.txt`
4. 统计每个目录内 `crash_*.txt` 数量
5. 输出检查报告

### 任务 2：执行 syzbot 预处理

1. 创建输出目录 `smoke test/prepared/`
2. 运行 `syzbot_to_gptrace.py`
3. 生成 `traces/` 和 `asan/`
4. 生成预处理摘要文件

### 任务 3：做预处理验收

1. 检查 traces 与 asan 的 case 数量
2. 检查每个 case 的文件数量是否匹配原始 crash 数量
3. 随机抽查样本内容
4. 输出验收报告

### 任务 4：等待人工完成 stella 部署

1. 不自动继续运行 embedding
2. 等待人工确认模型环境可用
3. 人工提供测试通过结果后继续

### 任务 5：运行 embedding 小样本验证

1. 选 1 个 case 的少量样本
2. 运行 embedding
3. 记录输出维度和成功状态
4. 若成功，再扩大到全部样本

### 任务 6：运行完整 embedding

1. 对全部 prepared 数据生成 embedding
2. 保存向量和运行日志

### 任务 7：运行 clustering

1. 调用聚类脚本
2. 保存标签输出和参数日志

### 任务 8：运行 analysis

1. 调用评估脚本
2. 输出指标文件
3. 输出简短结论摘要

---

## 9. 当前阶段最推荐的实际推进顺序

如果你现在要一步步推进，我建议按这个顺序来：

### 第一步

先让 agent 只完成 **目录检查 + 预处理 + 预处理验收**。

这是当前最稳妥、最不依赖 GPU 的阶段。

### 第二步

你自己人工去 AutoDL 云端完成 stella 部署，并完成最小 embedding 测试。

### 第三步

部署确认可用后，再让 agent 继续跑 embedding、clustering、analysis。

### 第四步

你人工阅读结果，判断 smoke test 是否说明：

- 同一 extid 的多个 crash 是否被聚到一起
- 不同 extid 是否被错误合并
- kernel 新漏洞场景下 GPTrace 是否明显退化

---

## 10. 最后提醒

这个 smoke test 的目标不是一次性证明“GPTrace 一定过拟合”，而是先建立一条可靠、可复用、可扩展的实验链路。

只要你先把下面两件事做好，后面就很顺：

1. syzbot 原始报告稳定转换成 GPTrace 输入
2. stella 本地 embedding 稳定可跑

等这两步打通后，embedding、clustering、analysis 只是标准流水线问题。

