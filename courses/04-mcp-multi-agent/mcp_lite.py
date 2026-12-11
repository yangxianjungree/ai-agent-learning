"""最小 MCP 教学实现：JSON-RPC 2.0 over stdio

实现协议子集：
- initialize / notifications/initialized
- tools/list, tools/call
- resources/list, resources/read
- prompts/list, prompts/get
- ping

这不是完整 MCP 实现；生产环境请使用官方 Python SDK（mcp）。
本文件的目的：让协议本身可见——消息长什么样、谁负责什么。

约定：
- 每条 JSON-RPC 消息占一行
- stdout 只走协议消息；日志必须写 stderr
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

PROTOCOL_VERSION = "2025-06-18"


class MCPServer:
    def __init__(self, name: str, version: str = "0.1.0") -> None:
        self.name = name
        self.version = version
        self._tools: dict[str, dict[str, Any]] = {}
        self._resources: dict[str, dict[str, Any]] = {}
        self._prompts: dict[str, dict[str, Any]] = {}

    # ---------- 注册接口 ----------
    def tool(self, name: str, description: str, input_schema: dict[str, Any]):
        def decorator(func: Callable[..., Any]):
            self._tools[name] = {
                "description": description,
                "inputSchema": input_schema,
                "handler": func,
            }
            return func

        return decorator

    def resource(
        self,
        uri: str,
        name: str,
        text: str,
        mime_type: str = "text/plain",
        description: str = "",
    ) -> None:
        self._resources[uri] = {
            "name": name,
            "text": text,
            "mimeType": mime_type,
            "description": description,
        }

    def prompt(
        self,
        name: str,
        description: str,
        arguments: list[dict[str, Any]],
        handler: Callable[..., list[dict[str, Any]]],
    ) -> None:
        self._prompts[name] = {
            "description": description,
            "arguments": arguments,
            "handler": handler,
        }

    # ---------- 运行与消息处理 ----------
    def run(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._handle(message)

    def _send(self, payload: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def _handle(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        if request_id is None:
            return  # 通知，不需要回复

        try:
            result = self._dispatch(message.get("method", ""), message.get("params") or {})
            self._send({"jsonrpc": "2.0", "id": request_id, "result": result})
        except Exception as exc:  # noqa: BLE001 - 教学实现，统一转成 JSON-RPC error
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": str(exc)},
                }
            )

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": self.name, "version": self.version},
            }

        if method == "ping":
            return {}

        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": name,
                        "description": tool["description"],
                        "inputSchema": tool["inputSchema"],
                    }
                    for name, tool in self._tools.items()
                ]
            }

        if method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments") or {}
            tool = self._tools.get(name)
            if tool is None:
                return {
                    "content": [{"type": "text", "text": f"未知工具：{name}"}],
                    "isError": True,
                }
            try:
                text = tool["handler"](**arguments)
                return {"content": [{"type": "text", "text": str(text)}]}
            except Exception as exc:  # noqa: BLE001
                return {
                    "content": [{"type": "text", "text": f"工具执行错误：{exc}"}],
                    "isError": True,
                }

        if method == "resources/list":
            return {
                "resources": [
                    {
                        "uri": uri,
                        "name": resource["name"],
                        "description": resource["description"],
                        "mimeType": resource["mimeType"],
                    }
                    for uri, resource in self._resources.items()
                ]
            }

        if method == "resources/read":
            uri = params.get("uri", "")
            resource = self._resources.get(uri)
            if resource is None:
                raise ValueError(f"资源不存在：{uri}")
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": resource["mimeType"],
                        "text": resource["text"],
                    }
                ]
            }

        if method == "prompts/list":
            return {
                "prompts": [
                    {
                        "name": name,
                        "description": prompt["description"],
                        "arguments": prompt["arguments"],
                    }
                    for name, prompt in self._prompts.items()
                ]
            }

        if method == "prompts/get":
            name = params.get("name", "")
            arguments = params.get("arguments") or {}
            prompt = self._prompts.get(name)
            if prompt is None:
                raise ValueError(f"未知 prompt：{name}")
            return {
                "description": prompt["description"],
                "messages": prompt["handler"](**arguments),
            }

        raise ValueError(f"不支持的方法：{method}")


class MCPClient:
    """启动一个 stdio MCP 服务端，并与之进行 JSON-RPC 通信。"""

    def __init__(self, server_script: str | Path) -> None:
        self._next_id = 0
        self.process = subprocess.Popen(
            [sys.executable, str(server_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params

        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("MCP 服务端关闭了 stdout")
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                continue
            if response.get("id") != request_id:
                continue
            if "error" in response:
                raise RuntimeError(response["error"])
            return response.get("result", {})

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        assert self.process.stdin
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def initialize(self) -> dict[str, Any]:
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "course04-client", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        return self._request("tools/list").get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._request("tools/call", {"name": name, "arguments": arguments})

    def list_resources(self) -> list[dict[str, Any]]:
        return self._request("resources/list").get("resources", [])

    def read_resource(self, uri: str) -> str:
        result = self._request("resources/read", {"uri": uri})
        contents = result.get("contents", [])
        return contents[0].get("text", "") if contents else ""

    def list_prompts(self) -> list[dict[str, Any]]:
        return self._request("prompts/list").get("prompts", [])

    def get_prompt(self, name: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        result = self._request("prompts/get", {"name": name, "arguments": arguments})
        return result.get("messages", [])

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __enter__(self) -> "MCPClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


# ---------- Agent 侧辅助 ----------
def to_openai_tools(mcp_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 MCP 的 tools/list 结果转成 OpenAI 兼容的 tools 定义。"""
    converted = []
    for tool in mcp_tools:
        schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": schema,
                },
            }
        )
    return converted


def mcp_result_text(result: dict[str, Any]) -> str:
    parts = []
    for block in result.get("content", []):
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    return "\n".join(parts) if parts else "(空结果)"
