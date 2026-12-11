"""Lesson 04：主管-研究员-写手-评审（Supervisor / Worker / Reviewer）

角色分工：
- 研究员：用 MCP 的 search_corpus 工具检索证据
- 写手：根据证据写答案，保留引用
- 评审：检查结论是否有证据支持、引用是否正确
- 若评审给出 REVISE，写手按问题修订一次

这是「评审-修订」模式的迷你版。多 Agent 的价值在于互相检查，
代价是调用次数、延迟和错误在角色间传播的风险。

运行：
    uv run python 04_supervisor_reviewer.py
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from mcp_lite import MCPClient, mcp_result_text, to_openai_tools

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

SERVER_SCRIPT = Path(__file__).parent / "mcp_server.py"
QUESTION = "混合检索里的 RRF 怎么计算？它和 BM25、向量检索是什么关系？"

call_count = 0
token_count = 0


def chat(messages: list[dict], tools: list[dict] | None = None):
    global call_count, token_count
    kwargs = {"model": MODEL, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    response = client.chat.completions.create(**kwargs)
    call_count += 1
    if response.usage and response.usage.total_tokens:
        token_count += response.usage.total_tokens
    return response


def researcher(
    question: str, mcp: MCPClient, tools: list[dict], seed_evidence: str = ""
) -> str:
    user_content = question
    if seed_evidence:
        user_content += f"\n\n预检索资料（可作为补充证据）：\n{seed_evidence}"
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个研究员。先用 search_corpus 检索资料，"
                "再给出带来源编号的证据摘要；不要编造。 /no_think"
            ),
        },
        {"role": "user", "content": user_content},
    ]
    for _ in range(3):
        response = chat(messages, tools=tools)
        msg = response.choices[0].message
        if not msg.tool_calls:
            return msg.content or "（没有研究结果）"
        messages.append(msg)
        for call in msg.tool_calls:
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            print(f"  研究员调用：{name}({arguments})")
            result = mcp.call_tool(name, arguments)
            text = mcp_result_text(result)
            print(f"    ← {text[:140]}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": text}
            )
    return "（研究未完成）"


def writer(question: str, evidence: str, revision_notes: str = "") -> str:
    extra = f"\n\n评审意见（请逐条修正）：\n{revision_notes}" if revision_notes else ""
    response = chat(
        [
            {
                "role": "system",
                "content": (
                    "你是一个写手。根据证据写 4 到 6 句中文答案，"
                    "标注引用来源，不要编造。 /no_think"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"问题：{question}\n\n证据：\n{evidence}"
                    f"{extra}\n\n请给出最终答案。"
                ),
            },
        ]
    )
    return response.choices[0].message.content or ""


def reviewer(question: str, evidence: str, draft: str) -> dict:
    response = chat(
        [
            {
                "role": "system",
                "content": "你是一个严格的回答评审，只输出 JSON。 /no_think",
            },
            {
                "role": "user",
                "content": (
                    f"问题：{question}\n\n证据：\n{evidence}\n\n草稿：\n{draft}\n\n"
                    "请检查：每个结论是否有证据支持、引用是否正确、是否回答问题。\n"
                    '只输出 JSON：{"verdict":"PASS"或"REVISE","issues":["..."],"comment":"..."}'
                ),
            },
        ]
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            if data.get("verdict") in ("PASS", "REVISE"):
                return data
        except json.JSONDecodeError:
            pass
    return {
        "verdict": "PASS",
        "issues": [],
        "comment": "评审输出无法解析，按通过处理",
    }


def main() -> None:
    with MCPClient(SERVER_SCRIPT) as mcp:
        mcp.initialize()
        all_tools = to_openai_tools(mcp.list_tools())
        search_tools = [
            tool
            for tool in all_tools
            if tool["function"]["name"] == "search_corpus"
        ]

        print("=" * 72)
        print("问题：", QUESTION)
        print("=" * 72)

        print("\n[预检索]")
        seed = mcp_result_text(
            mcp.call_tool("search_corpus", {"query": "RRF 公式 k rank 60", "k": 4})
        )
        print("  ", seed.strip()[:200].replace("\n", " "))

        print("\n[研究员]")
        evidence = researcher(QUESTION, mcp, search_tools, seed)
        print("  证据摘要：", evidence.strip()[:300])

        # 评审同时看到摘要和原始片段，避免只信研究员的二手转述
        review_evidence = f"{evidence}\n\n原始预检索片段：\n{seed}"

        print("\n[写手]")
        draft = writer(QUESTION, review_evidence)
        print(draft)

        print("\n[评审]")
        review = reviewer(QUESTION, review_evidence, draft)
        print(" ", review)

        if review.get("verdict") == "REVISE":
            issues = review.get("issues") or []
            notes = "\n".join(f"- {issue}" for issue in issues) or review.get(
                "comment", ""
            )
            print("\n[写手修订]")
            draft = writer(QUESTION, review_evidence, notes)
            print(draft)

        print("\n" + "=" * 72)
        print("[最终答案]")
        print(draft)
        print("\n[成本]")
        print(f"  模型调用次数：{call_count}")
        print(f"  token 总量：{token_count}")
        print(
            "  多 Agent 的评审环节能发现引用/依据问题，"
            "但每次评审和修订都会增加调用与延迟。"
        )


if __name__ == "__main__":
    main()
