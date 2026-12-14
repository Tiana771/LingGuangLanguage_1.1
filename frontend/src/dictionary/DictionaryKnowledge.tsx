import { useEffect, useRef, useState, type FormEvent } from "react";
import { errorMessage, request } from "../api";
import type { WordList } from "../learning/learningData";

interface Source {
  id?: string;
  title?: string;
  book?: number | string;
  page?: number | string;
  sourceFile?: string;
  text?: string;
  images?: string[];
  recommendationReason?: string;
}
interface SearchResult { retrieval?: string; message?: string; answerMode?: string; answer?: string; intent?: string; suggestedListTitle?: string; sources?: Source[]; knowledgeApiVersion?: number }
interface HistoryEntry { query: string; savedAt: number; data: SearchResult }
type SaveAction = "favorite" | "plan" | "list";
interface SaveResult { added: number; alreadyPresent?: number; skipped?: number; listId?: string; listTitle?: string }

const KNOWLEDGE_HISTORY_KEY = "linguang.knowledge-search.v1";
const KNOWLEDGE_HISTORY_LIMIT = 20;
const KNOWLEDGE_HISTORY_TTL_MS = 24 * 60 * 60 * 1000;
const historyTime = new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
const retrievalLabels: Record<string, string> = { scenario: "场景候选筛选", exact_title: "词条精确匹配", similar: "相似词推荐", atlas_vector: "语义检索" };

function readHistory(): HistoryEntry[] {
  try {
    const entries = JSON.parse(localStorage.getItem(KNOWLEDGE_HISTORY_KEY) || "[]");
    if (!Array.isArray(entries)) return [];
    const now = Date.now();
    const valid: HistoryEntry[] = entries.filter((entry) => entry && typeof entry.query === "string"
      && Number.isFinite(entry.savedAt) && entry.savedAt <= now && now - entry.savedAt < KNOWLEDGE_HISTORY_TTL_MS && Array.isArray(entry.data?.sources));
    if (valid.length !== entries.length) localStorage.setItem(KNOWLEDGE_HISTORY_KEY, JSON.stringify(valid));
    return valid.slice(0, KNOWLEDGE_HISTORY_LIMIT);
  } catch { return []; }
}

function BookSource({ source, selected, onSelect, apiBase }: { source: Source; selected: boolean; onSelect: (checked: boolean) => void; apiBase: string }) {
  const tags = [source.book ? `第 ${source.book} 册` : "手语词典", source.page ? `PDF 第 ${source.page} 页` : "EPUB 章节", source.sourceFile].filter(Boolean);
  return <li className="book-source"><div className="book-source-body"><div className="book-source-content">
    <label className="book-source-select"><input type="checkbox" value={source.id || ""} data-knowledge-entry-id={source.id || ""} aria-label={`选择词条：${source.title || "词条"}`} checked={selected} disabled={!source.id} onChange={(event) => onSelect(event.currentTarget.checked)} />选择</label>
    <strong>{source.title || "词条片段"}</strong>
    <div className="book-source-tags">{tags.map((tag, index) => <span className="book-source-tag" key={index}>{tag}</span>)}</div>
    <p>{source.text}</p>{source.recommendationReason && <p className="book-source-reason">推荐原因：{source.recommendationReason}</p>}
  </div>
    {!!source.images?.length && <div className="book-source-images">{source.images.map((src, index) => <img className="book-source-image" key={`${src}-${index}`} src={new URL(src, apiBase).href} alt={`${source.title || "词条"}，国家通用手语词典原图`} loading="lazy" />)}</div>}
  </div></li>;
}

export function DictionaryKnowledge({ apiBase, visible }: { apiBase: string; visible: boolean }) {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<SearchResult>();
  const [history, setHistory] = useState(readHistory);
  const [queryStatus, setQueryStatus] = useState("");
  const [searching, setSearching] = useState(false);
  const [badge, setBadge] = useState("检索状态读取中");
  const [importStatus, setImportStatus] = useState("尚未读取导入状态。");
  const [selected, setSelected] = useState(new Set<string>());
  const [lists, setLists] = useState<WordList[]>([]);
  const [listId, setListId] = useState("");
  const [newListTitle, setNewListTitle] = useState("");
  const [saveStatus, setSaveStatus] = useState("");
  const [saving, setSaving] = useState(false);
  const field = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!visible) return;
    const controller = new AbortController();
    fetch(`${apiBase}/api/knowledge/status`, { cache: "no-store", signal: controller.signal }).then(async (response) => {
      const data = await response.json();
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error(data.message || "状态读取失败");
      if (data.knowledgeApiVersion !== 2) throw new Error("当前连到的是旧版词典服务，请更新后端后重试。");
      setBadge(data.retrieval === "exact_title" ? "词条匹配" : data.retrieval === "atlas_vector" ? "语义检索" : "资料查找");
      const dataset = data.collection === "SignKnowledgeChunks_v2" ? "新版词条资料" : "旧版资料";
      setImportStatus(`当前使用${dataset}，已审核 ${data.approvedCount} 条，待审核 ${data.pendingCount} 条。${data.externalProcessingAllowed ? "已允许书籍内容发送到配置的模型服务。" : "当前直接显示原书内容。"}`);
    }).catch((error) => {
      if (controller.signal.aborted) return;
      setBadge("暂不可用");
      setImportStatus(errorMessage(error));
    });
    return () => controller.abort();
  }, [apiBase, visible]);

  function showResult(data: SearchResult, cached = false) {
    setResult(data);
    setSelected(new Set());
    setSaveStatus("");
    const retrieval = retrievalLabels[data.retrieval || ""] || "词条检索";
    setQueryStatus(`${data.message || ""} 检索方式：${retrieval}；${cached ? "已打开本地缓存结果。" : data.answerMode || ""}`);
    if (data.intent === "scenario" && data.suggestedListTitle) setNewListTitle((title) => title.trim() ? title : data.suggestedListTitle || "");
  }

  async function search(event: FormEvent) {
    event.preventDefault();
    if (searching || saving) return;
    const question = query.trim();
    if (!question) { setQueryStatus("先输入你想问的内容。"); field.current?.focus(); return; }
    setSearching(true);
    setQueryStatus("正在检索已审核的书籍内容…");
    setResult(undefined);
    setSelected(new Set());
    try {
      const response = await fetch(`${apiBase}/api/knowledge/search`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
      const data: SearchResult = await response.json();
      if (!response.ok) throw new Error(data.message || "检索失败");
      if (data.knowledgeApiVersion !== 2) throw new Error("当前连到的是旧版词典服务，请更新后端后重试。");
      showResult(data);
      const normalize = (value: string) => value.toLocaleLowerCase().replace(/\s+/g, "");
      const next = [{ query: question, savedAt: Date.now(), data: { ...data, sources: data.sources || [] } }, ...readHistory().filter((entry) => normalize(entry.query) !== normalize(question))].slice(0, KNOWLEDGE_HISTORY_LIMIT);
      setHistory(next);
      try { localStorage.setItem(KNOWLEDGE_HISTORY_KEY, JSON.stringify(next)); } catch { /* Keep the history in memory. */ }
    } catch (error) { setQueryStatus(errorMessage(error)); }
    finally { setSearching(false); }
  }

  async function loadLists(selectId?: string) {
    if (!window.linguangAuth?.requireLogin("knowledge")) return;
    const data = await request<{ lists?: WordList[] }>("/api/learning/lists");
    const available = data.lists || [];
    setLists(available);
    setListId((current) => available.some((list) => list.id === (selectId || current)) ? selectId || current : "");
  }

  async function save(action: SaveAction, create = false) {
    if (saving || !selected.size || !window.linguangAuth?.requireLogin("knowledge")) return;
    const title = create ? newListTitle.trim() : "";
    setSaving(true);
    setSaveStatus("正在保存…");
    try {
      const data = await request<SaveResult>("/api/learning/batch-save", {
        method: "POST", body: JSON.stringify({ action, entryIds: [...selected], listId: action === "list" && !create ? listId : "", listTitle: title }),
      });
      const target = action === "favorite" ? "收藏" : action === "plan" ? "今日学习计划" : `词单“${data.listTitle}”`;
      const existing = data.alreadyPresent ? `，${data.alreadyPresent} 个已存在` : "";
      const skipped = data.skipped ? `，跳过 ${data.skipped} 个不可用词条` : "";
      const message = `已加入${target} ${data.added} 个词${existing}${skipped}`;
      setSaveStatus(`${message}。${action === "plan" ? "前往“手语学习”即可查看。" : ""}`);
      window.linguangToast?.(message);
      if (create) {
        setNewListTitle("");
        try { await loadLists(data.listId); } catch { setSaveStatus(`${message}。词单列表暂未刷新，请重新打开下拉框。`); }
      }
    } catch (error) { setSaveStatus(errorMessage(error)); }
    finally { setSaving(false); }
  }

  const sources = result?.sources || [];
  const selectable = [...new Set(sources.flatMap(({ id }) => id ? [id] : []))];
  const disabled = !selected.size || saving || searching;
  return <section id="book-knowledge-panel" className={`book-knowledge-panel${visible ? "" : " hidden"}`} aria-label="手语书籍知识问答">
    <div className="book-knowledge-heading"><div><div className="section-kicker">国家通用手语词典 <span className="kicker-rule" /></div><h2>问手语知识</h2><p>查单个词，或按场景发现相关词汇；候选词来自已审核词典，可勾选后批量加入学习。</p></div><span id="knowledge-mode-badge" className="demo-tag">{badge}</span></div>
    <form id="book-question-form" className="book-question-form" onSubmit={(event) => void search(event)}><label className="sr-only" htmlFor="book-question">询问手语书籍内容或输入使用场景</label><input ref={field} id="book-question" maxLength={500} placeholder="例如：医院里会用到哪些词？或：谢谢怎么做？" autoComplete="off" value={query} onChange={(event) => setQuery(event.currentTarget.value)} /><button className="button button-primary" type="submit" disabled={searching || saving}>查找 <span aria-hidden="true">→</span></button></form>
    <p id="book-question-status" className="query-feedback" role="status">{queryStatus}</p>
    <section className="knowledge-search-history" aria-labelledby="knowledge-history-title">
      <div className="knowledge-search-history-head"><h3 id="knowledge-history-title">最近搜索</h3><button id="knowledge-history-clear" className="text-button" type="button" disabled={!history.length} onClick={() => { try { localStorage.removeItem(KNOWLEDGE_HISTORY_KEY); } catch { /* Storage may be restricted. */ } setHistory([]); }}>清空</button></div>
      <ol id="knowledge-search-history-list" className="knowledge-search-history-list" aria-label="最近20条词典搜索">{history.map((entry) => <li key={`${entry.savedAt}-${entry.query}`}><button className="knowledge-search-history-item" type="button" aria-label={`打开搜索记录：${entry.query}`} disabled={saving || searching} onClick={() => { setQuery(entry.query); showResult(entry.data, true); }}><span className="knowledge-search-history-query">{entry.query}</span><time dateTime={new Date(entry.savedAt).toISOString()}>{historyTime.format(entry.savedAt)}</time></button></li>)}</ol>
      {!history.length && <p className="knowledge-search-history-empty">还没有搜索记录</p>}
    </section>
    {result?.answer && <div id="book-answer" className="book-answer">{result.answer}</div>}
    {!!sources.length && <section id="knowledge-selection-toolbar" className="knowledge-selection-toolbar" aria-label="批量保存已选词条">
      <div className="knowledge-selection-heading"><label className="knowledge-select-all"><input id="knowledge-select-all" type="checkbox" checked={selectable.length > 0 && selected.size === selectable.length} disabled={!selectable.length || saving} onChange={(event) => setSelected(new Set(event.currentTarget.checked ? selectable : []))} /><span>全选</span></label><strong id="knowledge-selected-count">已选 {selected.size} 个词</strong><span id="knowledge-save-status" role="status">{saveStatus}</span></div>
      <div className="knowledge-selection-actions">
        <button id="knowledge-add-favorites" className="button button-secondary" type="button" disabled={disabled} onClick={() => void save("favorite")}>加入收藏</button>
        <button id="knowledge-add-today-plan" className="button button-primary" type="button" disabled={disabled} onClick={() => void save("plan")}>加入今日学习计划</button>
        <label className="sr-only" htmlFor="knowledge-list-select">选择已有词单</label><select id="knowledge-list-select" value={listId} disabled={saving} onFocus={() => void loadLists().catch((error) => setSaveStatus(errorMessage(error)))} onChange={(event) => setListId(event.currentTarget.value)}><option value="">选择已有词单…</option>{lists.map((list) => <option key={list.id} value={list.id}>{list.title}（{list.entries.length}）</option>)}</select>
        <button id="knowledge-add-list" className="button button-secondary" type="button" disabled={disabled || !listId} onClick={() => void save("list")}>加入词单</button>
        <label className="sr-only" htmlFor="knowledge-new-list-title">新主题词单名称</label><input id="knowledge-new-list-title" maxLength={40} placeholder="新主题，如：医院场景" value={newListTitle} onChange={(event) => setNewListTitle(event.currentTarget.value)} />
        <button id="knowledge-create-topic-list" className="button button-primary" type="button" disabled={disabled || !newListTitle.trim()} onClick={() => void save("list", true)}>新建词单并加入</button>
      </div>
    </section>}
    <ol id="book-sources" className="book-sources">{sources.map((source, index) => <BookSource key={`${source.id}-${index}`} source={source} selected={Boolean(source.id && selected.has(source.id))} apiBase={apiBase} onSelect={(checked) => {
      const id = source.id;
      if (!id || saving) return;
      setSelected((current) => { const next = new Set(current); if (checked) next.add(id); else next.delete(id); return next; });
    }} />)}</ol>
    <details className="book-review-details"><summary>导入与审核状态</summary><p id="book-import-status">{importStatus}</p><a href="/book_review_report.json" target="_blank" rel="noreferrer">查看本地待复核清单</a></details>
  </section>;
}
