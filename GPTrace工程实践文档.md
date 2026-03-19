# GPTrace 工程实践文档

## 目录结构

├── 根目录
│   ├── GPTrace-Effective Crash Deduplication Usi...pdf
│   ├── GPTrace工程实践文档.md
│   ├── GPTrace技术文档.md
│   ├── 知识.md
│   ├── gptrace/
│   │   ├── .gitignore
│   │   ├── .python-version
│   │   ├── gptrace-syzbot_smoke_test_commands.md
│   │   ├── LICENSE
│   │   ├── pyproject.toml
│   │   ├── README.md
│   │   ├── uv.lock
│   │   ├── src/
│   │   │   ├── collect_data/
│   │   │   │   ├── collect_data.py
│   │   │   │   └── __init__.py
│   │   │   └── gptrace/
│   │   │       ├── clustering.py
│   │   │       ├── embeddings.py
│   │   │       ├── gptrace.py
│   │   │       ├── ground_truth_analysis.py
│   │   │       ├── local_llm_api.py
│   │   │       ├── local_llm_api_stella_fix.diff
│   │   │       ├── openai_api.py
│   │   │       ├── preprocessing.py
│   │   │       ├── syzbot_to_gptrace.py
│   │   │       └── __init__.py
│   ├── smoke test/
│   │   ├── cases/
│   │   │   ├── 1ab243d3eebb2aabf4a4/
│   │   │   │   ├── meta.txt
│   │   │   │   ├── crash_2025-09-04_1522_report.txt
│   │   │   │   ├── crash_2025-09-04_1631_report.txt
│   │   │   │   ├── crash_2025-09-04_1724_report.txt
│   │   │   │   └── crash_2025-09-08_0853_report.txt
│   │   │   ├── 092bbab7da235a02a03a/

│   │   │   │   ├── meta.txt
│   │   │   │   ├── ...

│   │   │   ├── b4444e3c972a7a124187/

│   │   │   │   ├── meta.txt
│   │   │   │   ├── ...

│   │   │   ├── c686c6b197d10ff3a749/

│   │   │   │   ├── meta.txt
│   │   │   │   ├── ...

│   │   │   └── ea1cd4aa4d1e98458a55/

│   │   │   │   ├── meta.txt
│   │   │   │   ├── ...

│   │   └── cases_meta.txt

## GPTrace 项目代码介绍

这个项目 **GPTrace** 是一个用于**模糊测试（Fuzzing）崩溃去重**的工具，其核心思想是利用大语言模型（LLM）的 Embedding（嵌入）技术来分析堆栈轨迹（Stack Traces）或 ASan 报告，从而将具有相同根本原因（Root Cause）的崩溃归为一类。

该项目已作为 ICSE 2026 的论文发表，以下是代码结构的详细分析：

### 1. 整体项目结构
项目采用了典型的 Python 包结构，主要逻辑位于 `src/` 目录下，分为两个核心部分：
*   **数据采集 (`collect_data`)**：负责从崩溃输入中运行二进制文件，提取原始的堆栈信息。
*   **分析核心 (`gptrace`)**：负责预处理、Embedding 生成、聚类分析和去重。

---

### 2. 具体代码文件关系与功能分析

#### A. 数据采集模块 (`src/collect_data/`)
| 文件名            | 组件身份       | 实现功能                                                     |
| :---------------- | :------------- | :----------------------------------------------------------- |
| `collect_data.py` | **数据采集器** | 这是工具的第一步。它遍历给定的崩溃输入文件，通过运行目标二进制文件来触发崩溃，并捕获 stderr 中的堆栈轨迹和 ASan 报告。它还支持通过 `--verify_crash` 验证输入是否真的会导致崩溃。 |

#### B. 核心分析模块 (`src/gptrace/`)
这是项目的核心，实现从原始文本到去重结果的转换。

| 文件名                     | 组件身份          | 实现功能                                                     |
| :------------------------- | :---------------- | :----------------------------------------------------------- |
| `gptrace.py`               | **主入口程序**    | 整个工具的 CLI 入口。协调各个组件：调用预处理、生成 Embedding、执行聚类，最后输出去重结果。 |
| `preprocessing.py`         | **预处理引擎**    | 对原始堆栈轨迹进行清洗。包括：去除内存地址（因为它们随运行变化）、规范化函数名、过滤掉不相关的系统库调用等，使 LLM 能更关注逻辑结构。 |
| `embeddings.py`            | **向量化管理**    | 定义了如何将处理后的文本转换为数值向量。它管理 Embedding 的生成逻辑，并可能包含本地缓存机制以避免重复调用 API。 |
| `openai_api.py`            | **OpenAI 接口**   | 封装了与 OpenAI API（如 `text-embedding-3-small` 或 `large`）的交互，负责将堆栈文本发送到云端并获取向量。 |
| `local_llm_api.py`         | **本地 LLM 接口** | 为隐私或性能考虑，支持使用本地运行的 LLM（可能是通过 Ollama 或类似框架）来生成 Embedding。 |
| `clustering.py`            | **聚类算法**      | 核心去重逻辑。使用得到的向量进行聚类（如 DBSCAN 或凝聚层次聚类），将距离相近（语义相似）的崩溃划分为同一个 Cluster。 |
| `ground_truth_analysis.py` | **评估工具**      | 用于科研评估。如果用户已知某些崩溃的真实分类（Ground Truth），该脚本可以计算精确率、召回率等指标，验证去重效果。 |

---

### 3. 工作流程总结
1.  **收集阶段** (`collect_data.py`):
    *   输入：崩溃种子文件 + 目标程序。
    *   输出：原始堆栈轨迹/ASan 报告文本。
2.  **清理阶段** (`preprocessing.py`):
    *   输入：原始文本。
    *   输出：结构化、去噪后的纯净文本（关键函数流）。
3.  **向量化阶段** (`embeddings.py` + `openai_api.py` / `local_llm_api.py`):
    *   输入：纯净文本。
    *   输出：高维特征向量。
4.  **去重阶段** (`clustering.py`):
    *   输入：特征量。
    *   输出：按根本原因分组的聚类结果（去重后的崩溃集）。

### 4. 项目亮点
*   **语义去重**：传统的去重（如简单哈希）对代码微小变动非常敏感。GPTrace 利用 LLM 理解堆栈上下文，能够识别虽然堆栈表现略有不同但逻辑上属于同一个 Bug 的崩溃。
*   **科研导向**：代码中包含详尽的评估逻辑（`ground_truth_analysis.py`），反映了其作为学术论文配套工具的严谨性。
