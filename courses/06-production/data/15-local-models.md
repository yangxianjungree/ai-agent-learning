# 本地模型与 Ollama

## Ollama
Ollama 是本地运行大模型的工具，提供命令行和 HTTP API，并兼容 OpenAI 的聊天接口。模型以 GGUF 格式存储，按需加载。

## 量化
量化用更低的数值精度存储权重以减小体积、提升速度。常见格式有 Q4_K_M、Q5_K_M、Q8_0 等。Q4_K_M 在 4 bit 附近做混合量化，质量与体积较均衡，适合 16GB 内存的设备运行 7B 到 8B 模型。

## GPU 加速
在 Apple Silicon 上，Ollama 通过 Metal 使用集成 GPU，CPU 与 GPU 共享统一内存。可以用 ollama ps 查看模型是否以 100% GPU 运行。

## 上下文设置
Ollama 的模型上下文长度需要显式设置（例如 num_ctx）。设置过小会导致长对话被截断，过大则占用更多内存。本地部署时应根据内存和任务长度权衡。
