"""词典检索层：先检索原文，再由调用方组织回答。

设计要点
--------
1. 只有一条检索路径：页面、Agent 工具、以后的 MCP 服务都调用这里。
2. 每次返回都带出处（册号、页码、原书图片），调用方不用再拼。
3. 检索不到就明确拒答，并给出真实存在的相近词，不允许编造。
4. 词典总量只有六千多条，启动时把词条读进内存，检索在本地完成；
   只有内存里命中不足时才走一次向量检索（一次 1.5–5 秒，能省则省）。
"""

from __future__ import annotations

import difflib
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

SCENE_MARKERS = ("场景", "哪些词", "有什么词", "会用到", "相关词", "有关的词", "常用词", "怎么表达")
STOP_TOKENS = ("的", "了", "吗", "呢", "怎么", "如何", "什么", "请问", "帮我", "我想", "手语", "打", "一下", "一个")
TRAILING_PATTERNS = ("的手语怎么打", "手语怎么打", "怎么打", "如何打", "怎么说", "怎么表达", "的手语",
                     "是什么", "什么意思", "怎么用", "怎么说呢", "怎么写")
PINYIN = "a-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü"
SCENE_LEXICON = {
    "医院": ["医院", "看病", "挂号", "医生", "缴费", "取药", "厕所", "住院", "急诊"],
    "办事": ["办事", "身份证", "排队", "表格", "窗口", "签字"],
    "购物": ["购物", "买", "多少钱", "付款", "超市", "商店"],
    "吃饭": ["吃饭", "饭店", "点菜", "多少钱", "水", "谢谢"],
    "交通": ["公交", "地铁", "车站", "买票", "迟到", "路"],
    "学校": ["学校", "上课", "老师", "同学", "作业", "课间"],
}
_INDEX_CACHE: dict[tuple[str, str], list[dict[str, Any]]] = {}
_INDEX_LOCK = threading.Lock()


@dataclass
class Citation:
    id: str
    title: str
    text: str
    book: str = ""
    page: Any = None
    images: list[str] = field(default_factory=list)
    score: float = 0.0
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "book": self.book, "page": self.page,
            "text": self.text[:1400], "images": list(self.images),
            "score": round(self.score, 4), "reason": self.reason,
        }


@dataclass
class Result:
    ok: bool
    mode: str
    question: str = ""
    items: list[Citation] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    plan: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    suggestions: list[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return not self.items

    def payload(self, limit: int = 5) -> dict[str, Any]:
        return {
            "ok": self.ok, "mode": self.mode, "refused": self.refused,
            "message": self.message, "suggestions": list(self.suggestions),
            "methods": list(self.methods), "topic": self.plan.get("topic", ""),
            "items": [item.as_dict() for item in self.items[:limit]],
        }


def _compact(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def _strip_pinyin(text: Any) -> str:
    return re.sub(r"\s+", "", re.sub(rf"[{PINYIN}]+", " ", str(text or "").casefold()))


def _strip_marks(text: str) -> str:
    return re.sub(r"[①②③④⑤⑥⑦⑧⑨⑩]", "", text)


def _title_variants(title: str) -> set[str]:
    base = _compact(title)
    variants: set[str] = set()
    main = _strip_pinyin(re.split(r"[（(]", base, 1)[0])
    main = _strip_marks(main)
    if main:
        variants.add(main)
    for group in re.findall(r"[（(]([^）)]*)[）)]", base):
        for part in re.split(r"[、,，/]", group):
            part = _strip_marks(_strip_pinyin(part))
            if part:
                variants.add(part)
    return {variant for variant in variants if variant}


def title_alias_matches(title: str, term: str) -> bool:
    target = _compact(term)
    return bool(target and target == _strip_marks(target) and target in _title_variants(title))


def _short_title(title: Any) -> str:
    text = re.sub(rf"\s+[{PINYIN}]+$", "", str(title or "").strip())
    return _strip_marks(text).strip()


def _citation(item: dict[str, Any], score: float = 0.0, reason: str = "") -> Citation:
    return Citation(
        id=str(item.get("_id", "")),
        title=item.get("entry_title") or item.get("source_title") or "词条",
        text=str(item.get("text", "")),
        book=str(item.get("book") or ""),
        page=item.get("page"),
        images=[str(path) for path in item.get("image_paths", []) if isinstance(path, str)],
        score=score,
        reason=reason,
    )


def _dedupe(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique = []
    for item in items:
        key = str(item.get("_id", ""))
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _load_collection_index(repository: Any, collection: Any, *, force: bool = False) -> list[dict[str, Any]]:
    key = (getattr(repository, "uri", "") or str(id(collection)), collection.full_name)
    cached = _INDEX_CACHE.get(key)
    if cached is not None and not force:
        return cached
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None and not force:
            return cached
        rows = [dict(document) for document in collection.find(
            {"review_status": "approved"},
            {"entry_title": 1, "text": 1, "book": 1, "page": 1, "image_paths": 1, "source_file": 1},
        )]
        _INDEX_CACHE[key] = rows
        return rows


def load_index(repository: Any, *, force: bool = False) -> list[dict[str, Any]]:
    """把整本词典读进内存（约六千条、十几 MB），之后所有检索都在本地完成。"""
    try:
        return _load_collection_index(repository, repository.knowledge_chunks, force=force)
    except Exception:
        return []


def find_learning_term(repository: Any, term: str) -> Citation | None:
    """为学习写操作匹配审核词典的完整标题、主词或别名。"""
    target = _compact(term)
    if not target:
        return None

    variant_match = None
    best_rank = 0
    numbered = target != _strip_marks(target)
    for row in _load_collection_index(repository, repository.learning_knowledge):
        if not row.get("_id"):
            continue
        title = _compact(row.get("entry_title"))
        main = _strip_pinyin(re.split(r"[（(]", title, maxsplit=1)[0])
        if target == title or target == main:
            return _citation(row)
        if not numbered and target in _title_variants(title):
            rank = 2 if target == _strip_marks(main) else 1
            if rank > best_rank:
                variant_match = _citation(row)
                best_rank = rank
    return variant_match


def _query_tokens(question: str) -> list[str]:
    tokens: list[str] = []
    for chunk in re.split(r"[，。！？、,.!?；;：:\s]+", question):
        chunk = chunk.strip()
        if not chunk:
            continue
        reduced = chunk
        for pattern in TRAILING_PATTERNS:
            if reduced.endswith(pattern):
                reduced = reduced[: -len(pattern)].strip()
                break
        for candidate in (reduced, chunk):
            if candidate and candidate not in tokens and candidate not in STOP_TOKENS:
                tokens.append(candidate)
    return tokens


def _match_title(row: dict[str, Any], token: str) -> float:
    """标题匹配打分：完全等于 4 分，包含 2.5 分，别名也算标题命中。"""
    target = _strip_marks(_compact(token))
    if not target:
        return 0.0
    variants = _title_variants(row.get("entry_title", ""))
    if target in variants:
        return 4.0
    if any(target in variant for variant in variants):
        return 2.5
    return 0.0


def _all_titles(index: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in index:
        title = _short_title(row.get("entry_title"))
        if title and "（原文片段）" not in title and title not in seen:
            seen.append(title)
    return seen


def _suggest(index: list[dict[str, Any]], term: str, limit: int = 8) -> list[str]:
    """给几个真实存在、长度相近的词，让用户可以改查，而不是被丢在原地。"""
    target = _short_title(term)
    if not target:
        return []
    titles = _all_titles(index)
    bounded = [title for title in titles if abs(len(title) - len(target)) <= 1]
    scored: list[tuple[float, str]] = []
    for title in bounded:
        if title == target:
            continue
        ratio = difflib.SequenceMatcher(None, target, title).ratio()
        same_position = sum(1 for a, b in zip(target, title) if a == b)
        shared = len(set(target) & set(title))
        score = ratio * 2 + same_position * 1.2 + shared * 0.4
        if score >= 1.0:
            scored.append((score, title))
    scored.sort(reverse=True)
    return [title for _, title in scored[:limit]]


def lookup(repository: Any, term: str, *, limit: int = 3) -> Result:
    """精确查一个词条：标题或括号里的别名完全一致才算命中。"""
    term = (term or "").strip()
    if not term:
        return Result(ok=False, mode="refused", message="没有给出要查的词语。")

    index = load_index(repository)
    hits = [(row, _match_title(row, term)) for row in index]
    exact = [(row, score) for row, score in ((row, _match_title(row, term)) for row in index) if score >= 4.0]
    if not exact:
        exact = [(row, score) for row, score in hits if score >= 2.5][:limit]

    if exact:
        items = [_citation(row, score=score) for row, score in exact[:limit]]
        return Result(ok=True, mode="exact", question=term, items=items,
                      methods=["词条标题匹配"], message="命中词条标题。")

    return Result(ok=True, mode="refused", question=term, methods=["词条标题匹配"],
                  message="已审核词典里没有这个写法完全一致的词条。",
                  suggestions=_suggest(index, term))


def _scene_terms(question: str, plan: dict[str, Any]) -> list[str]:
    terms = [plan.get("topic", ""), *plan.get("search_terms", [])]
    for key, extra in SCENE_LEXICON.items():
        if key and key in question:
            terms.extend(extra)
            break
    return [term for term in dict.fromkeys(str(item or "").strip() for item in terms) if term]


def search(
    repository: Any,
    question: str,
    *,
    planner: Callable[[str], dict[str, Any]] | None = None,
    embedder: Callable[[list[str]], list[list[float]]] | None = None,
    vector_search: Callable[[list[float]], list[dict[str, Any]]] | None = None,
    min_score: float = 0.42,
    top_k: int = 5,
    scene_top_k: int = 12,
    selector: Callable[[str, list[dict[str, Any]], str], dict[str, Any]] | None = None,
) -> Result:
    """把一句话变成带出处的词条列表；检索不到时明确拒答。"""
    question = (question or "").strip()
    if not question:
        return Result(ok=False, mode="refused", message="没有给出要查的内容。")

    compact = _compact(question)
    plan: dict[str, Any] = {"intent": "", "topic": "", "search_terms": [], "list_title": ""}
    if planner is not None:
        try:
            planned = planner(question)
            if isinstance(planned, dict):
                plan.update({key: planned.get(key) or plan.get(key) for key in plan})
        except Exception:
            pass
    if not plan.get("intent"):
        plan["intent"] = "scenario" if any(marker in compact for marker in SCENE_MARKERS) else "term"
    if not plan.get("search_terms"):
        plan["search_terms"] = [question]

    terms = _scene_terms(question, plan)
    is_scene = any(marker in compact for marker in SCENE_MARKERS) or plan.get("intent") == "scenario"
    tokens = [token for token in dict.fromkeys([*_query_tokens(question), *terms])
              if 2 <= len(token) <= 8 and token not in STOP_TOKENS][:10 if is_scene else 6]
    if not tokens:
        tokens = [question]

    index = load_index(repository)
    methods: list[str] = []
    scores: dict[str, float] = {}

    exact_rows: list[dict[str, Any]] = []
    for token in tokens:
        for row in index:
            score = _match_title(row, token)
            if score >= 4.0:
                exact_rows.append(row)
                scores[str(row.get("_id", ""))] = max(scores.get(str(row.get("_id", "")), 0.0), 4.0)
    if exact_rows:
        methods.append("词条标题精确匹配")

    hit_rows: list[dict[str, Any]] = list(exact_rows)
    methods.append("词条标题包含" if not exact_rows else "词条标题包含")
    for row in index:
        best = max((_match_title(row, token) for token in tokens if len(token) >= 2), default=0.0)
        if best >= 2.5:
            hit_rows.append(row)
            scores[str(row.get("_id", ""))] = max(scores.get(str(row.get("_id", "")), 0.0), best)

    # 精确命中「挂号」时不要再把「挂号信」带出来：那是另一个词。
    exact_tokens = {token for token in tokens
                    if any(_match_title(row, token) >= 4.0 for row in exact_rows)}
    def _shadowed_by_exact(row: dict[str, Any]) -> bool:
        title = _short_title(row.get("entry_title"))
        return any(token != title and title.startswith(token) for token in exact_tokens)

    hit_rows = [row for row in hit_rows if not _shadowed_by_exact(row)]
    rows = _dedupe(hit_rows)

    if (len(rows) < 6 and plan.get("intent") != "scenario"
            and (embedder is not None and vector_search is not None)):
        try:
            vectors = embedder(tokens[:3])
        except Exception:
            vectors = []
        for vector in vectors:
            try:
                found = vector_search(vector) or []
            except Exception:
                continue
            hits = [item for item in found
                    if isinstance(item.get("score"), (int, float)) and item["score"] >= min_score]
            if hits:
                if "向量检索" not in methods:
                    methods.append("向量检索")
                for item in hits:
                    key = str(item.get("_id", ""))
                    scores[key] = max(scores.get(key, 0.0), float(item.get("score", 0.0)))
                rows.extend(hits)
        rows = _dedupe(rows)

    rows = [row for row in rows if "（原文片段）" not in str(row.get("entry_title") or "")]
    if not rows:
        return Result(ok=True, mode="refused", question=question, methods=methods, plan=plan,
                      message="已审核词典里没有检索到相关词条。",
                      suggestions=_suggest(index, tokens[0] if tokens else question))

    # 词条正文命中：标题没命中时，用正文兜一层，但排在标题命中之后。
    text_rows: list[dict[str, Any]] = []
    if len(rows) < 4:
        for row in index:
            if str(row.get("_id", "")) in scores:
                continue
            body = _compact(row.get("text"))
            if any(token in body for token in tokens if len(token) >= 2):
                text_rows.append(row)
                scores[str(row.get("_id", ""))] = 1.0
        if text_rows:
            methods.append("词条正文包含")
            rows = _dedupe(rows + text_rows)

    def _rank_key(item: dict[str, Any]) -> float:
        base = scores.get(str(item.get("_id", "")), 0.0)
        # 词条名越短，越可能是那个词本身（「挂号」优先于「挂号信」）
        title = _short_title(item.get("entry_title"))
        return base - min(len(title), 8) * 0.05

    ranked = sorted(rows, key=_rank_key, reverse=True)

    if plan.get("intent") == "scenario" and selector is not None:
        public = [_citation(row, scores.get(str(row.get("_id", "")), 0.0)) for row in ranked[:24]]
        try:
            selection = selector(question, [item.as_dict() for item in public], plan.get("topic", ""))
        except Exception:
            selection = {}
        picked, reasons = [], {}
        for entry in (selection.get("items") or []):
            picked.append(str(entry.get("id")))
            reasons[str(entry.get("id"))] = str(entry.get("reason") or "")
        if picked:
            by_id = {item.id: item for item in public}
            chosen = []
            for item_id in picked:
                item = by_id.get(item_id)
                if item is not None:
                    item.reason = reasons.get(item_id, "")
                    chosen.append(item)
            if chosen:
                return Result(ok=True, mode="scenario", question=question, items=chosen[:scene_top_k],
                              methods=methods + ["模型挑选"], plan=plan,
                              message=f"从已审核词典中筛出 {len(chosen[:scene_top_k])} 个可能适用于"
                                      f"“{plan.get('topic') or '该场景'}”的词条，请核对。")

    limit = scene_top_k if plan.get("intent") == "scenario" else top_k
    items = []
    seen_titles: set[str] = set()
    for row in ranked:
        title = _short_title(row.get("entry_title"))
        if title in seen_titles:
            continue
        seen_titles.add(title)
        items.append(_citation(row, scores.get(str(row.get("_id", "")), 0.0)))
        if len(items) >= limit:
            break

    mode = "scenario" if plan.get("intent") == "scenario" else (
        "hybrid" if "向量检索" in methods else "keyword")
    message = "按已审核原文检索到以下词条。"
    if plan.get("intent") == "scenario":
        message = f"已审核词典里与“{plan.get('topic') or '该场景'}”相关的词条如下，请核对后使用。"
    return Result(ok=True, mode=mode, question=question, items=items, methods=methods, plan=plan,
                  message=message)
