# Course 01：从零手写 Agent

不依赖任何 agent 框架，用最少的代码亲手实现一个 agent 循环。

## 技术栈

- **运行时**：Python 3.14（由 uv 自动下载管理，不依赖系统 Python）
- **模型服务**：本地 Ollama，模型 `qwen3:8b`
- **调用方式**：Ollama 的 OpenAI 兼容接口（`http://localhost:11434/v1`），用 `openai` SDK 访问
- **GPU**：Apple M4 内置 GPU（Metal），Ollama 自动启用

## 环境准备

```bash
brew install ollama uv
brew services start ollama        # 启动本地模型服务
uv sync                           # 安装本课程 Python 依赖
```

模型二选一：

```bash
# 方式 A：官方 registry（网络好时最简单）
ollama pull qwen3:8b

# 方式 B：国内网络推荐，从 ModelScope 下载 GGUF 后导入
curl -L -C - -o ~/Downloads/Qwen3-8B-Q4_K_M.gguf \
  'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf'
# 校验：d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785
shasum -a 256 ~/Downloads/Qwen3-8B-Q4_K_M.gguf
ollama create qwen3:8b -f Modelfile.qwen3-8b
```

复制 `.env.example` 为 `.env`（仓库里已经准备好一份本地 `.env`）。

## Demo 进度

| 编号 | 文件 | 主题 | 状态 |
| ---- | ---- | ---- | ---- |
| 01 | `01_hello_llm.py` | 最简调用 + 流式输出 | ✅ 可运行 |
| 02 | `02_first_tool.py` | 第一个工具调用：tool_use ↔ tool_result | ✅ 可运行 |
| 03 | `03_agent_loop.py` | 完整的 agent loop：多工具、自主决策 | ✅ 可运行 |
| 04 | `04_context_memory.py` | 对话历史管理：截断与摘要 | ✅ 可运行 |
| 05 | `05_mini_agent.py` | 迷你 agent：文件工具 + 真实任务 + 安全边界 | ✅ 可运行 |

## 教学图解（快速理解，无需逐行读代码）

打开 `architecture.html`（浏览器直接打开，离线可用）：

- 每节课一页：**教学目标 → 流程图 → 模块架构图 → 代码地图 → 课堂提问**；
- 顶部导航或键盘 ←/→ 翻页，支持 `#l1`~`#l5` 锚点直达；
- 图内标注的函数名/变量名与代码一一对应，可按图索骥。

## 运行某个 demo

```bash
cd courses/01-agent-from-scratch
uv run python 01_hello_llm.py
```

## 每节课要搞懂的问题

1. **hello-llm**：messages 的结构是什么？system 提示如何改变行为？流式和非流式差在哪？
2. **first-tool**：模型是怎么"请求"调用工具的？我们要回传什么？工具描述（schema）怎么写模型才用得好？
3. **agent-loop**：循环什么时候继续、什么时候停？多工具时模型如何选择？出错时怎么把错误告诉模型？
4. **context-memory**：上下文变长会怎样？截断和摘要各自牺牲了什么？
5. **mini-agent**：给模型文件读写能力后，它可能做错什么？如何用确认机制 + 沙箱限制风险？
