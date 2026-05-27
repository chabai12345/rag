#!/usr/bin/env python
"""
Ask script: full RAG pipeline (Retrieval + LLM Generation).

Single query:
    python scripts/ask.py --query "什么是 RRF"

Interactive chat (keep asking, conversation-aware):
    python scripts/ask.py --chat
    python scripts/ask.py -c technical --chat

Chat commands:
    /exit, /quit    退出
    /collection <n> 切换集合
    /top-k <n>      设置检索数量
    /clear          清空对话历史
    /help           显示帮助
"""

import argparse
import sys
from pathlib import Path
from typing import Any, List, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.core.access_control import AccessControl
from src.core.safety_filter import SafetyFilter
from src.core.settings import load_settings
from src.core.query_engine.query_processor import QueryProcessor
from src.core.query_engine.hybrid_search import create_hybrid_search
from src.core.query_engine.dense_retriever import create_dense_retriever
from src.core.query_engine.sparse_retriever import create_sparse_retriever
from src.core.query_engine.reranker import create_core_reranker
from src.core.trace import TraceContext, TraceCollector
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.llm import LLMFactory, Message
from src.libs.vector_store.vector_store_factory import VectorStoreFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """你是一个基于知识库的智能问答助手。请根据提供的文档内容回答问题。

注意事项：
- 仅基于提供的上下文回答，不要编造信息
- 如果上下文不足以回答问题，请明确告知
- 引用信息来源时标注 [来源 N]
- 使用中文回答"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG pipeline: retrieve context and generate LLM answer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--query", "-q", help="Query string (omit to enter interactive chat).")
    parser.add_argument("--chat", action="store_true", help="Interactive chat mode (multiple queries).")
    parser.add_argument("--collection", "-c", default="default", help="Collection name (default: 'default')")
    parser.add_argument("--top-k", type=int, default=5, help="Number of context chunks (default: 5)")
    parser.add_argument("--config", default=str(_REPO_ROOT / "config" / "settings.yaml"),
                        help="Path to configuration file")
    parser.add_argument("--acl", default=str(_REPO_ROOT / "config" / "acl.json"),
                        help="Path to ACL config file")
    parser.add_argument("--user", default=None, help="User ID for access control")
    parser.add_argument("--no-source", action="store_true", help="Hide source references in output")
    parser.add_argument("--verbose", action="store_true", help="Show retrieval details")
    return parser.parse_args()


class RAGSession:
    """Maintains RAG components and conversation history across multiple queries."""

    def __init__(self, settings, collection: str, top_k: int):
        self.settings = settings
        self.collection = collection
        self.top_k = top_k
        self.hybrid_search = None
        self.reranker = None
        self.llm = None
        self.history: List[Message] = []  # conversation history for context
        self.show_source = True
        self.verbose = False
        self.safety = SafetyFilter()
        self._build()

    def _build(self):
        vector_store = VectorStoreFactory.create(self.settings, collection_name=self.collection)
        embedding_client = EmbeddingFactory.create(self.settings)
        dense_retriever = create_dense_retriever(settings=self.settings, embedding_client=embedding_client, vector_store=vector_store)
        bm25_indexer = BM25Indexer(index_dir=str(_REPO_ROOT / f"data/db/bm25/{self.collection}"))
        sparse_retriever = create_sparse_retriever(settings=self.settings, bm25_indexer=bm25_indexer, vector_store=vector_store)
        sparse_retriever.default_collection = self.collection
        query_processor = QueryProcessor()
        self.hybrid_search = create_hybrid_search(settings=self.settings, query_processor=query_processor,
                                                   dense_retriever=dense_retriever, sparse_retriever=sparse_retriever)
        self.reranker = create_core_reranker(settings=self.settings)
        self.llm = LLMFactory.create(self.settings)

    def rebuild(self):
        """Re-initialize components (after switching collection)."""
        self.history.clear()
        self._build()

    def retrieve(self, query: str) -> List[Any]:
        results = self.hybrid_search.search(query=query, top_k=self.top_k, filters=None)
        if self.reranker.is_enabled:
            try:
                rr = self.reranker.rerank(query=query, results=results, top_k=self.top_k)
                results = rr.results
            except Exception:
                pass
        return results

    def format_context(self, results: List[Any]) -> str:
        parts = []
        for i, r in enumerate(results, 1):
            meta = r.metadata or {}
            source = meta.get("source_path", "unknown")
            snippet = r.text.strip()
            parts.append(f"[来源 {i}] ({source})\n{snippet}\n")
        return "\n---\n".join(parts)

    def print_sources(self, results: List[Any]):
        if not self.show_source or not results:
            return
        print("\n参考来源:")
        for i, r in enumerate(results, 1):
            meta = r.metadata or {}
            source = meta.get("source_path", "unknown")
            page = meta.get("page_num", "")
            page_info = f" (第 {page} 页)" if page else ""
            score = getattr(r, "score", 0)
            print(f"  [{i}] score={score:.4f} | {source}{page_info}")

    def ask(self, query: str):
        print()
        print(f"[Q] {query}")

        if self.verbose:
            print(f"[*] Collection: {self.collection} | top_k: {self.top_k}")

        # ── Safety: check user query for injection ──
        reason = self.safety.scan_query(query)
        if reason:
            print(f"[BLOCKED] {reason}")
            return

        # Retrieve
        try:
            results = self.retrieve(query)
        except Exception as e:
            print(f"[FAIL] 检索失败: {e}")
            return

        # ── Safety: filter retrieved chunks ──
        clean, blocked = self.safety.filter_chunks(results, return_blocked=True)
        if blocked:
            print(f"[SECURITY] 已过滤 {len(blocked)} 个可疑片段")
            if self.verbose:
                for c, r in blocked:
                    src = getattr(c, "metadata", {}).get("source_path", "?")
                    print(f"    blocked: {src} | {r}")
        results = clean

        if not results:
            print("[INFO] 未找到相关文档（或全部被安全过滤）。")
            context = "(未找到相关文档)"
        else:
            if self.verbose:
                print(f"[*] 检索到 {len(results)} 个片段（已过滤）")
            context = self.format_context(results)

        # Build prompt with context
        user_prompt = f"上下文信息：\n{context}\n\n问题：{query}"

        messages = [Message(role="system", content=SYSTEM_PROMPT)]
        # Include recent conversation history (last 6 turns)
        messages.extend(self.history[-6:])
        messages.append(Message(role="user", content=user_prompt))

        print("[*] 正在生成回答...")
        try:
            response = self.llm.chat(messages=messages)
        except Exception as e:
            print(f"[FAIL] LLM 调用失败: {e}")
            return

        answer = response.content
        print()
        print("=" * 60)
        print(answer)
        print("=" * 60)

        self.print_sources(results)

        # Update history (store short query/response, not the full context)
        self.history.append(Message(role="user", content=query))
        self.history.append(Message(role="assistant", content=answer[:500]))  # keep recent

    def chat_loop(self):
        """Interactive REPL loop."""
        print()
        print("=" * 50)
        print("  Modular RAG 对话模式")
        print("=" * 50)
        print(f"  集合: {self.collection}")
        print(f"  输入问题开始查询，输入 /help 查看命令")
        print()

        while True:
            try:
                raw = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not raw:
                continue

            # Commands
            if raw.startswith("/"):
                cmd = raw[1:].lower()
                if cmd in ("exit", "quit"):
                    break
                elif cmd == "clear":
                    self.history.clear()
                    print("[*] 对话历史已清空。")
                elif cmd.startswith("collection"):
                    parts = cmd.split(maxsplit=1)
                    if len(parts) > 1:
                        self.collection = parts[1]
                        self.rebuild()
                        print(f"[*] 已切换到集合: {self.collection}")
                    else:
                        print(f"[*] 当前集合: {self.collection}")
                elif cmd.startswith("top-k"):
                    parts = cmd.split(maxsplit=1)
                    if len(parts) > 1 and parts[1].isdigit():
                        self.top_k = int(parts[1])
                        print(f"[*] top-k 已设为: {self.top_k}")
                    else:
                        print(f"[*] 当前 top-k: {self.top_k}")
                elif cmd == "help":
                    print()
                    print("命令:")
                    print("  /exit, /quit             退出")
                    print("  /collection <name>       切换集合")
                    print("  /top-k <n>               设置检索数量")
                    print("  /clear                   清空对话历史")
                    print("  /help                    显示此帮助")
                    print()
                else:
                    print(f"[?] 未知命令: {raw}")
                    print("    输入 /help 查看可用命令。")
                continue

            # Normal query
            self.ask(raw)
            print()


def _load_acl(args) -> Optional[AccessControl]:
    """Load ACL if configured and user specified."""
    if not args.user:
        return None
    acl_path = Path(args.acl)
    if not acl_path.exists():
        print(f"[WARN] ACL file not found: {acl_path}, access control disabled")
        return None
    acl = AccessControl(str(acl_path))
    if not acl.is_enabled:
        print("[WARN] ACL file loaded but no users configured")
        return None
    return acl


def _check_permission(acl: Optional[AccessControl], user_id: str, collection: str) -> bool:
    """Check user permission, print message if denied."""
    if acl is None:
        return True
    perm = acl.check_query(user_id, collection)
    if not perm.allowed:
        print(f"[ACCESS DENIED] {perm.reason}")
        user = acl.get_user(user_id)
        if user:
            print(f"    User: {user.name} ({user.role})")
            print(f"    Allowed: {sorted(user.collections)}")
        return False
    return True


def main() -> int:
    args = parse_args()

    # Load config
    try:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[FAIL] Configuration file not found: {config_path}")
            return 2
        settings = load_settings(str(config_path))
    except Exception as e:
        print(f"[FAIL] Failed to load configuration: {e}")
        return 2

    # Load ACL if user specified
    acl = _load_acl(args)
    if acl:
        if args.user and not acl.get_user(args.user):
            print(f"[FAIL] Unknown user: {args.user}")
            return 2
        # Check collection access
        if not _check_permission(acl, args.user or "anonymous", args.collection):
            return 1

    # Interactive chat mode
    if args.chat or not args.query:
        session = RAGSession(settings, args.collection, args.top_k)
        session.show_source = not args.no_source
        session.verbose = args.verbose
        session.chat_loop()
        return 0

    # Single-query mode
    print(f"[*] Query: {args.query}")
    print(f"[*] Collection: {args.collection}")
    if acl and args.user:
        print(f"[*] User: {args.user}")

    session = RAGSession(settings, args.collection, args.top_k)
    session.show_source = not args.no_source
    session.verbose = args.verbose
    session.ask(args.query)

    return 0


if __name__ == "__main__":
    main()
