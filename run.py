#!/usr/bin/env python
"""
Modular RAG MCP Server - Unified Launcher

Usage:
    python run.py dashboard [port]      Start Streamlit Dashboard
    python run.py ask "question"         RAG query with LLM answer
    python run.py ask --chat             Interactive RAG chat mode
    python run.py query "question"      Query the knowledge hub
    python run.py ingest <path>         Ingest documents
    python run.py server                Start MCP Server
    python run.py --help                Show this help
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
VENV_PY = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
HAS_TTY = sys.stdin and sys.stdin.isatty()


def check_venv():
    if not VENV_PY.exists():
        print(f"[FAIL] Virtual environment not found at {VENV_PY}")
        print("       Run: install_deps.bat")
        wait_or_exit()
        sys.exit(1)


def wait_or_exit(msg="按 Enter 键返回菜单..."):
    if HAS_TTY:
        input(f"\n{msg}")


def cmd_dashboard(port: str = "8501", host: str = "localhost"):
    check_venv()
    app = REPO_ROOT / "src" / "observability" / "dashboard" / "app.py"
    print(f"[*] Starting Streamlit Dashboard...")
    print(f"    URL : http://{host}:{port}")
    print("    (保持此窗口打开以运行，关闭即停止)")
    print()
    subprocess.run(
        [str(VENV_PY), "-m", "streamlit", "run", str(app),
         "--server.port", port, "--server.address", host],
        cwd=str(REPO_ROOT),
    )
    wait_or_exit()


def cmd_server():
    check_venv()
    print("[*] Starting MCP Server (stdio transport)...")
    print("    Designed for MCP Clients (Copilot, Claude Desktop, etc.)")
    subprocess.run(
        [str(VENV_PY), "-m", "src.mcp_server.server"],
        cwd=str(REPO_ROOT),
    )
    wait_or_exit()


def cmd_ingest(args: list[str]):
    check_venv()
    if not args:
        print("Usage: python run.py ingest <path> [options]")
        print("  python run.py ingest docs/report.pdf")
        print("  python run.py ingest docs/ --collection technical --force")
        wait_or_exit()
        sys.exit(1)
    script = REPO_ROOT / "scripts" / "ingest.py"
    subprocess.run(
        [str(VENV_PY), str(script)] + args,
        cwd=str(REPO_ROOT),
    )
    wait_or_exit()


def cmd_query(args: list[str]):
    check_venv()
    if not args:
        print("Usage: python run.py query \"your question\" [options]")
        print("  python run.py query \"什么是 RRF\"")
        print("  python run.py query \"Azure 配置\" --verbose")
        wait_or_exit()
        sys.exit(1)
    script = REPO_ROOT / "scripts" / "query.py"
    if not args[0].startswith("--"):
        args = ["--query", args[0]] + args[1:]
    subprocess.run(
        [str(VENV_PY), str(script)] + args,
        cwd=str(REPO_ROOT),
    )
    wait_or_exit()


def cmd_ask(args: list[str]):
    check_venv()
    script = REPO_ROOT / "scripts" / "ask.py"
    if args and not args[0].startswith("--"):
        args = ["--query", args[0]] + args[1:]
    subprocess.run(
        [str(VENV_PY), str(script)] + args,
        cwd=str(REPO_ROOT),
    )
    wait_or_exit()


def show_help():
    print(__doc__.strip())
    print()
    print("Examples:")
    print("  python run.py dashboard             Open management UI")
    print("  python run.py dashboard 8501        Custom port")
    print("  python run.py ask \"question\"         RAG question")
    print("  python run.py ask --chat             Chat mode (continuous)")
    print("  python run.py ingest docs/          Ingest PDFs")
    print("  python run.py query \"q\"              Search only")
    print("  python run.py server                Start MCP Server")
    print()


def interactive_menu():
    while True:
        print()
        print("=" * 50)
        print("  Modular RAG MCP Server")
        print("=" * 50)
        print()
        print("  1) Dashboard  启动管理面板")
        print("  2) Query      检索知识库（仅搜索）")
        print("  3) Ingest     摄入文档")
        print("  4) Server     启动 MCP 服务")
        print("  5) Help       查看帮助")
        print("  6) Ask        单次问答（检索+LLM）")
        print("  7) Chat       对话模式（连续问答）")
        print("  0) Exit       退出")
        print()

        choice = input("请选择 [0-7]: ").strip()

        match choice:
            case "1":
                cmd_dashboard()
            case "2":
                q = input("请输入查询内容: ").strip()
                if q:
                    cmd_query([q])
            case "3":
                p = input("请输入文档路径: ").strip()
                if p:
                    cmd_ingest([p])
            case "4":
                cmd_server()
            case "5":
                show_help()
                wait_or_exit()
            case "6":
                q = input("请输入问题: ").strip()
                if q:
                    cmd_ask([q])
            case "7":
                cmd_ask(["--chat"])
            case "0":
                break
            case _:
                input("无效选择，按 Enter 继续...")


def main():
    if len(sys.argv) < 2:
        if HAS_TTY:
            interactive_menu()
        else:
            show_help()
        return

    if sys.argv[1] in ("--help", "-h", "/?"):
        show_help()
        return

    cmd = sys.argv[1]
    rest = sys.argv[2:]

    match cmd:
        case "dashboard":
            cmd_dashboard(rest[0] if rest else "8501",
                          rest[1] if len(rest) > 1 else "localhost")
        case "server" | "mcp":
            cmd_server()
        case "ingest":
            cmd_ingest(rest)
        case "ask":
            cmd_ask(rest)
        case "query":
            cmd_query(rest)
        case _:
            print(f"[FAIL] Unknown command: {cmd}")
            print()
            show_help()
            sys.exit(1)


if __name__ == "__main__":
    main()
