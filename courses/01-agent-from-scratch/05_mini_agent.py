"""Demo 05：迷你 agent —— 文件工具 + 真实任务 + 安全边界

这个 demo 把前四课合在一起：
- agent loop（Demo 03）
- 多个真实工具（文件读写）
- 安全设计：沙箱 + 写操作确认 + 最大轮数

任务：阅读 workspace/notes.md，总结成 3 条要点，写入 workspace/summary.md。

安全三原则（代码里都有对应实现）：
1. 最小权限：只开放 list / read / write 三个工具，且只能碰 workspace 目录
2. 沙箱：所有路径 resolve 后必须仍在 workspace 内（拦截 ../ 和绝对路径）
3. 人类审批：write_file 执行前要求确认（设置 MINI_AGENT_AUTO_APPROVE=1 可自动批准）

运行：
    uv run python 05_mini_agent.py
    MINI_AGENT_AUTO_APPROVE=1 uv run python 05_mini_agent.py   # 无人值守
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

WORKSPACE = Path(__file__).resolve().parent / "workspace"
MAX_ITERATIONS = 15
MAX_READ_BYTES = 50_000

SYSTEM_PROMPT = (
    "你是一个文件操作助手，用中文工作。"
    "你只能访问 workspace 目录，所有路径都相对于 workspace。"
    "先读取真实内容再总结，不要编造。"
    "完成任务后用一句话总结。"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出 workspace 目录（或其子目录）下的所有文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "要列出的子目录，默认为 '.' 表示 workspace 根目录",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取 workspace 内的一个文本文件，返回完整内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对于 workspace 的文件路径，例如 notes.md",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "把一个文本文件写入 workspace。写入前会请求用户确认。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对于 workspace 的文件路径，例如 summary.md",
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的完整文本内容",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
]


# ---------- 安全边界 1：沙箱 ----------
def _resolve_in_workspace(raw: str) -> Path:
    """把用户/模型给的路径限制在 workspace 内，越界直接抛错。"""
    workspace = WORKSPACE.resolve()
    candidate = (workspace / raw).resolve()
    if not candidate.is_relative_to(workspace):
        raise ValueError(f"路径越界，只能访问 workspace：{raw!r}")
    return candidate


def _sandbox_self_test() -> None:
    """启动时自检：确保 ../ 和绝对路径会被拦截。"""
    print("[沙箱自检]")
    for probe in ["../CLAUDE.md", "/etc/passwd"]:
        try:
            _resolve_in_workspace(probe)
            print(f"  ✗ 未拦截：{probe}")
        except ValueError:
            print(f"  ✓ 已拦截：{probe}")


# ---------- 工具实现 ----------
def list_files(subdir: str = ".") -> str:
    try:
        base = _resolve_in_workspace(subdir)
    except ValueError as e:
        return f"错误：{e}"
    if not base.exists():
        return f"错误：目录不存在：{subdir}"
    if not base.is_dir():
        return f"错误：不是目录：{subdir}"

    workspace = WORKSPACE.resolve()
    files = sorted(
        str(p.relative_to(workspace)) for p in base.rglob("*") if p.is_file()
    )
    return "\n".join(files[:100]) if files else "（目录为空）"


def read_file(path: str) -> str:
    try:
        p = _resolve_in_workspace(path)
    except ValueError as e:
        return f"错误：{e}"
    if not p.exists():
        return f"错误：文件不存在：{path}"
    if not p.is_file():
        return f"错误：不是文件：{path}"
    if p.stat().st_size > MAX_READ_BYTES:
        return f"错误：文件过大（超过 {MAX_READ_BYTES} 字节）"
    return p.read_text(encoding="utf-8", errors="replace")


# ---------- 安全边界 2：人类审批 ----------
def _confirm_write(path: Path, content: str) -> bool:
    if os.getenv("MINI_AGENT_AUTO_APPROVE") == "1":
        print(f"    [审批] AUTO_APPROVE=1，自动允许写入 {path.name}")
        return True

    print(f"\n[需要确认] agent 想写入：{path}")
    print("----- 内容预览 -----")
    print(content[:800])
    print("-------------------")
    try:
        return input("允许写入？[y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def write_file(path: str, content: str) -> str:
    try:
        p = _resolve_in_workspace(path)
    except ValueError as e:
        return f"错误：{e}"

    if not _confirm_write(p, content):
        return "用户拒绝了这次写入操作"

    p.parent.mkdir(parents=True, exist_ok=True)  # 父目录已在沙箱内
    p.write_text(content, encoding="utf-8")
    return f"已写入 {p.relative_to(WORKSPACE.resolve())}（{len(content)} 字符）"


TOOL_IMPLEMENTATIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "write_file": write_file,
}


def execute_tool(name: str, arguments_json: str) -> str:
    func = TOOL_IMPLEMENTATIONS.get(name)
    if func is None:
        return f"错误：未知工具 {name!r}"
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as e:
        return f"错误：参数不是合法 JSON：{e}"
    try:
        return func(**args)
    except TypeError as e:
        return f"错误：工具参数不匹配：{e}"


# ---------- agent loop ----------
def run_agent(question: str) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    print("=" * 60)
    print("用户：", question)
    print("=" * 60)

    for step in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- 第 {step} 轮 ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            print("    模型不再调用工具 → 结束")
            print("\n[最终回答]")
            print(msg.content)
            return

        messages.append(msg)

        for call in msg.tool_calls:
            name = call.function.name
            args_json = call.function.arguments
            print(f"    调用工具：{name}({args_json})")
            result = execute_tool(name, args_json)
            preview = result if len(result) <= 200 else result[:200] + "…"
            print(f"    结果：{preview}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    print(f"\n⚠️ 达到最大轮数 {MAX_ITERATIONS}，强制停止。")


if __name__ == "__main__":
    WORKSPACE.mkdir(exist_ok=True)
    _sandbox_self_test()
    run_agent(
        "请先看看 workspace 里有哪些文件，然后阅读 notes.md，"
        "把内容总结成 3 条要点，写入 workspace/summary.md。"
        "完成后告诉我 summary.md 的路径。"
    )
