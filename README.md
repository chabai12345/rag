# Modular RAG MCP Server

一个可插拔、可观测的模块化 RAG（检索增强生成）服务框架，通过 MCP（Model Context Protocol）协议对外暴露工具接口。

## 功能

- **文档摄取** — PDF / Markdown / TXT 解析 → 语义分块 → 向量化 → 存储（ChromaDB + BM25）
- **混合检索** — Dense Embedding（语义）+ BM25（关键词）+ RRF 融合排序
- **重排序** — Cross-Encoder / LLM 精排（可选）
- **LLM 生成** — 基于检索上下文生成回答，带来源引用
- **MCP 协议** — 标准 JSON-RPC 接口，可对接 Copilot / Claude / Cursor
- **可插拔架构** — LLM / Embedding / Reranker / VectorStore 均支持配置文件一键切换
- **Dashboard** — Streamlit 可视化面板，查看数据、链路追踪、评估指标
- **多轮对话** — `ask --chat` 交互模式，保留上下文历史
- **安全过滤** — Prompt 注入检测 + 敏感信息扫描
- **权限控制** — 用户级 Collection 访问管理

## 快速开始

### 安装依赖

```bash
install_deps.bat
```

或手动：

```bash
.venv\Scripts\pip install -r requirements.txt
```

### 配置

编辑 `config/settings.yaml`，填入你的 API Key：

```yaml
llm:
  provider: "deepseek"        # openai / azure / deepseek / ollama
  api_key: "sk-your-key-here"
  model: "deepseek-chat"

embedding:
  provider: "openai"          # openai / azure / ollama / qwen
  api_key: "your-embedding-key"
  base_url: "https://api.siliconflow.cn/v1"
```

参考 `config/settings.yaml.example`。

### 测试（本地调试用）

> `run.bat` 是本地的测试辅助工具，不是生产接口。
> 生产接入请使用下方的 [MCP Server](#mcp-server用于-ai-助手)。

```cmd
run.bat                   交互菜单
run.bat dashboard         启动管理面板
run.bat ingest <path>     摄入文档
run.bat ask "问题"         单次问答
run.bat ask --chat        对话模式
run.bat query "关键词"     仅检索
run.bat server            启动 MCP 服务
```

完整流程：

```cmd
:: 1. 摄入文档
run ingest docs/rag-intro.md

:: 2. 查看检索效果
run query "混合检索是什么"

:: 3. 完整问答
run ask "混合检索是怎么做的"

:: 4. 打开 Dashboard
run dashboard
```

## 架构

```
┌──────────────────────────────────────────────────┐
│                   Ingestion Pipeline              │
│  Loader → Splitter → Transform → Embed → Upsert  │
│  (PDF/TXT/MD)  (400chunk)  (Refine/IC) (BM25+DB) │
└──────────────────────┬───────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────┐
│                 Retrieval Pipeline                │
│  Query → Dense(BGE) + Sparse(BM25) → RRF → Rerank│
└──────────────────────┬───────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────┐
│                 Generation Pipeline               │
│  Context + Query → LLM → Answer + Citations       │
└──────────────────────────────────────────────────┘
```

## 接口

### MCP Server（用于 AI 助手）

```json
{
  "mcpServers": {
    "knowledge": {
      "command": ".venv/Scripts/python.exe",
      "args": ["-m", "src.mcp_server.server"],
      "cwd": "path/to/project"
    }
  }
}
```

暴露的工具：
- `query_knowledge_hub` — 检索知识库
- `list_collections` — 列出 collections
- `get_document_summary` — 获取文档摘要

### Python 库（用于二次开发）

```python
from src.libs.llm import LLMFactory, Message
from src.core.access_control import AccessControl
from src.core.safety_filter import SafetyFilter

acl = AccessControl("config/acl.json")
acl.check_query("zhangsan", "finance")
```

## 技术栈

- Python 3.10+
- ChromaDB（向量存储）
- LangChain Text Splitters（文档分块）
- BAAI/bge-large-zh-v1.5（Embedding）
- DeepSeek / OpenAI（LLM）
- BM25（稀疏检索）
- MCP SDK（协议层）
- Streamlit（Dashboard）

## 许可

MIT
