"""官方 MCP SDK 2.x streamable HTTP 教学服务端（端口 8013）。

复用 mcp_official_server.py 的 tools/resources/prompts，
只把传输从 stdio 换成 streamable HTTP（MCP 2.x 推荐的远程传输）。
"""

from mcp_official_server import server

PORT = 8013


if __name__ == "__main__":
    server.run("streamable-http", host="127.0.0.1", port=PORT)
