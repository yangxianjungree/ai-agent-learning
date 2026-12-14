"""Lesson 06：工具检索与并行编排

工具很多时（几十上百个），把全部工具塞进 prompt 会带来：
- prompt token 成本高；
- 相似工具互相干扰，选择准确率下降；
- 延迟增加。

本课两部分：
1. 工具检索：28 个工具目录，BM25 检索 top-5 与“全部工具”对比
   - 检索质量：hit@1 / hit@3
   - LLM 选工具准确率与 prompt 字符数
2. 并行编排：有依赖关系的工具任务 DAG
   - 顺序执行 vs 按层并行（ThreadPoolExecutor）
   - 观测耗时、加速比与依赖屏障

运行：
    uv run python 06_tool_retrieval_parallel.py
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from rag_common import BM25, tokenize

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson06"

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
TOP_K = 5

TOOLS = [
    ("get_current_time", "获取指定时区的当前日期和时间"),
    ("calculate", "计算简单算术表达式"),
    ("search_docs", "在内部知识库文档中检索相关内容"),
    ("search_web", "联网搜索实时网页信息"),
    ("get_weather", "查询指定城市的天气情况"),
    ("send_email", "向指定收件人发送邮件"),
    ("read_calendar", "读取用户的日历事件"),
    ("create_event", "创建新的日历事件或会议"),
    ("convert_currency", "按汇率换算货币金额"),
    ("translate_text", "将文本翻译成指定语言"),
    ("summarize_text", "对长文本生成摘要"),
    ("read_file", "读取本地文件内容"),
    ("write_file", "写入本地文件内容"),
    ("list_files", "列出目录中的文件"),
    ("run_sql", "执行只读 SQL 查询数据库"),
    ("query_crm", "查询客户关系管理系统中的客户信息"),
    ("create_ticket", "创建技术支持工单"),
    ("search_github", "搜索 GitHub 仓库、代码或 issue"),
    ("run_python", "运行一段 Python 代码并返回结果"),
    ("get_stock_price", "查询指定股票的最新价格"),
    ("send_slack_message", "向 Slack 频道发送消息"),
    ("transcribe_audio", "将音频转换为文字"),
    ("ocr_image", "识别图片中的文字"),
    ("extract_pdf", "从 PDF 文件中提取文本"),
    ("get_flight_status", "查询航班实时状态"),
    ("book_meeting_room", "预订会议室"),
    ("lookup_user", "根据用户名或邮箱查询用户信息"),
    ("delete_file", "删除本地文件（高风险，需要审批）"),
]

QUERIES = [
    ("北京今天天气怎么样？", "get_weather"),
    ("帮我把这段话翻译成英文", "translate_text"),
    ("在内部知识库里搜索 RRF 公式", "search_docs"),
    ("查一下 AAPL 最新股价", "get_stock_price"),
    ("从这份 PDF 里提取文字", "extract_pdf"),
    ("给同事发一封邮件说明会议改期", "send_email"),
    ("运行一段 Python 代码求前 100 个质数之和", "run_python"),
    ("把这张图片里的文字识别出来", "ocr_image"),
    ("查询上海到北京的航班状态", "get_flight_status"),
    ("在 GitHub 上搜索 LangChain 的 issue", "search_github"),
]

SELECT_SYSTEM = "你是工具选择器，只输出 JSON。 /no_think"


def tool_text(name: str, description: str) -> str:
    return f"{name} {description}"


def build_tool_bm25() -> BM25:
    return BM25([tokenize(tool_text(name, desc)) for name, desc in TOOLS])


def retrieve_tools(bm25: BM25, query: str, k: int = TOP_K) -> list[tuple[str, str]]:
    ranked = [
        (score, index)
        for score, index in bm25.top_k(query, len(TOOLS))
        if score > 0
    ]
    return [TOOLS[index] for _, index in ranked[:k]]


def parse_json_object(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def select_tool(query: str, tools: list[tuple[str, str]]) -> tuple[str, str]:
    catalog = "\n".join(
        f"- {name}: {description}" for name, description in tools
    )
    prompt = (
        f"可用工具：\n{catalog}\n\n"
        f"用户请求：{query}\n\n"
        "请选择最合适的一个工具。只输出 JSON："
        '{"tool":"工具名","arguments":{}}'
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SELECT_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=120,
    )
    text = response.choices[0].message.content or ""
    data = parse_json_object(text)
    if data and isinstance(data.get("tool"), str):
        return data["tool"], prompt
    return "", prompt


def run_dag(parallel: bool) -> tuple[float, dict[str, str]]:
    tasks = {
        "weather": {"depends": [], "ms": 350, "fn": lambda: "北京 25°C 晴"},
        "stock": {"depends": [], "ms": 300, "fn": lambda: "AAPL 190.0"},
        "docs": {"depends": [], "ms": 250, "fn": lambda: "RRF 公式 1/(k+rank)"},
        "summary": {
            "depends": ["weather", "stock", "docs"],
            "ms": 200,
            "fn": lambda: "已汇总三个结果",
        },
        "email": {
            "depends": ["summary"],
            "ms": 150,
            "fn": lambda: "邮件已发送",
        },
    }
    results: dict[str, str] = {}

    def execute(name: str) -> str:
        task = tasks[name]
        time.sleep(task["ms"] / 1000)
        return task["fn"]()

    started = time.perf_counter()
    if not parallel:
        for name in ("weather", "stock", "docs", "summary", "email"):
            results[name] = execute(name)
        return time.perf_counter() - started, results

    remaining = set(tasks)
    with ThreadPoolExecutor(max_workers=4) as pool:
        while remaining:
            ready = [
                name
                for name in remaining
                if all(dep in results for dep in tasks[name]["depends"])
            ]
            futures = {pool.submit(execute, name): name for name in ready}
            for future, name in futures.items():
                results[name] = future.result()
                remaining.remove(name)
    return time.perf_counter() - started, results


def main() -> None:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    bm25 = build_tool_bm25()

    print("=" * 88)
    print("工具检索（28 个工具）")
    print("=" * 88)
    hit1 = 0
    hit3 = 0
    retrieved_by_query = {}
    for query, expected in QUERIES:
        selected = retrieve_tools(bm25, query, TOP_K)
        names = [name for name, _ in selected]
        retrieved_by_query[query] = selected
        hit1 += names[0] == expected
        hit3 += expected in names[:3]
        mark = "✓" if names[0] == expected else "✗"
        print(f"  {mark} 期望={expected:<15} top5={names[:5]}")
    print(
        f"\nBM25 hit@1：{hit1}/{len(QUERIES)} ({hit1 / len(QUERIES):.0%})；"
        f"hit@3：{hit3}/{len(QUERIES)} ({hit3 / len(QUERIES):.0%})"
    )

    print("\n" + "=" * 88)
    print("LLM 选工具：全部工具 vs BM25 top-5")
    print("=" * 88)
    all_correct = 0
    retrieved_correct = 0
    all_chars = []
    retrieved_chars = []
    for query, expected in QUERIES[:6]:
        predicted_all, prompt_all = select_tool(query, TOOLS)
        predicted_retrieved, prompt_retrieved = select_tool(
            query, retrieved_by_query[query]
        )
        all_ok = predicted_all == expected
        retrieved_ok = predicted_retrieved == expected
        all_correct += all_ok
        retrieved_correct += retrieved_ok
        all_chars.append(len(prompt_all))
        retrieved_chars.append(len(prompt_retrieved))
        print(
            f"  {query[:30]:<30} 期望={expected:<13} "
            f"全部={predicted_all or '解析失败'}({'✓' if all_ok else '✗'}) "
            f"检索={predicted_retrieved or '解析失败'}({'✓' if retrieved_ok else '✗'})"
        )
    print(
        f"\n全部工具：准确率 {all_correct}/6 ({all_correct / 6:.0%})，"
        f"平均 prompt {sum(all_chars) / len(all_chars):.0f} 字符"
    )
    print(
        f"检索 top-5：准确率 {retrieved_correct}/6 ({retrieved_correct / 6:.0%})，"
        f"平均 prompt {sum(retrieved_chars) / len(retrieved_chars):.0f} 字符"
    )

    print("\n" + "=" * 88)
    print("并行编排：有依赖的 DAG")
    print("=" * 88)
    print(
        "任务：weather(350ms), stock(300ms), docs(250ms) 独立；"
        "summary 依赖三者(200ms)；email 依赖 summary(150ms)"
    )
    sequential_seconds, sequential_results = run_dag(parallel=False)
    parallel_seconds, parallel_results = run_dag(parallel=True)
    print(f"  顺序执行：{sequential_seconds:.2f}s")
    print(f"  并行执行：{parallel_seconds:.2f}s")
    print(f"  加速比：{sequential_seconds / parallel_seconds:.2f}×")
    print(f"  结果一致：{sequential_results == parallel_results}")
    print(f"  结果：{parallel_results}")

    print(
        "\n说明：\n"
        "1. 工具很多时先做工具检索，减少 prompt 与干扰；\n"
        "2. 工具检索也会漏选，需要 top-k 冗余、回退和参数校验；\n"
        "3. 独立任务可并行，但有依赖的任务必须等前置完成；\n"
        "4. 并行要设置 max_workers、超时、取消、限流、去重与局部失败处理；\n"
        "5. 写操作/不可幂等工具并行前必须确认幂等性与审批策略。"
    )


if __name__ == "__main__":
    main()
