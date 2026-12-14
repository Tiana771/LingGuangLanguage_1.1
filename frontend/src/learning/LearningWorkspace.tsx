import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { errorMessage, request } from "../api";
import LearningToday from "./LearningToday";
import { EntryGroups, WordRow, type EntryActions } from "./WordRow";
import { dateLabel, entryPath, loadEntry, sourceLabel, useLearningData, type EntryGroup, type WordList } from "./learningData";
import { LearningStats } from "./LearningStats";

const tabs = [
  ["today", "今日学习"], ["library", "已学词条"], ["favorites", "我的收藏"],
  ["lists", "我的词单"], ["stats", "学习统计"],
] as const;
type View = typeof tabs[number][0];
interface OpenEntry { entry: LearningEntry; actions?: EntryActions; returnLabel: string }
interface ListsResponse { lists?: WordList[]; favorites?: LearningEntry[] }

function EntryDetail({ detail, onClose }: { detail: OpenEntry; onClose: () => void }) {
  const [entry, setEntry] = useState<LearningEntry>();
  const [error, setError] = useState("");
  const [removing, setRemoving] = useState(false);
  const backButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    backButton.current?.focus({ preventScroll: true });
    const shell = document.querySelector<HTMLElement>(".app-shell");
    if (shell) shell.inert = true;
    const closeOnEscape = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", closeOnEscape);
    const controller = new AbortController();
    loadEntry(detail.entry, controller.signal).then((loaded) => {
      if (!controller.signal.aborted) setEntry(loaded);
    }).catch((readError) => {
      if (!controller.signal.aborted) setError(errorMessage(readError));
    });
    return () => {
      controller.abort();
      window.removeEventListener("keydown", closeOnEscape);
      if (shell) shell.inert = false;
    };
  }, [detail, onClose]);

  async function remove() {
    if (!detail.actions || removing) return;
    setRemoving(true);
    setError("");
    try {
      await detail.actions.remove(detail.entry);
      onClose();
    } catch (removeError) {
      setError(errorMessage(removeError));
    } finally {
      setRemoving(false);
    }
  }

  return createPortal(<section id="learning-entry-page" className="learning-entry-page" role="dialog" aria-modal="true" aria-label="手语词条详情">
    <header className="learning-entry-page-head"><button ref={backButton} id="learning-detail-back" className="button button-secondary" type="button" onClick={onClose}>← {detail.returnLabel}</button><span>手语词条</span></header>
    <article id="learning-entry-detail" className="learning-entry-detail">
      {error && <p className="learning-empty" role="alert">{error}</p>}
      {entry ? <>
        <button className="learning-detail-back-inline" type="button" onClick={onClose}>← {detail.returnLabel}</button>
        <h2 id="learning-detail-title" className="learning-detail-title">{entry.title || detail.entry.title}</h2>
        <p className="learning-entry-source">{sourceLabel(entry)}</p>
        <p className="learning-detail-description">{entry.text || "暂无文字说明。"}</p>
        {!!entry.images?.length && <div className="learning-image-gallery">{entry.images.slice(0, 4).map((src, index) => <img className="learning-entry-image" key={`${src}-${index}`} src={src} loading="lazy" alt={`${entry.title}手语词典原图`} onError={(event) => { event.currentTarget.hidden = true; }} />)}</div>}
        <div className="learning-detail-actions">
          {detail.actions && <button className="button button-secondary" type="button" disabled={removing} onClick={() => void remove()}>{detail.actions.removeLabel}</button>}
          <button className="button button-primary" type="button" onClick={onClose}>返回列表</button>
        </div>
      </> : !error && <div className="learning-loading">正在读取词条详情…</div>}
    </article>
  </section>, document.body);
}

function Library({ onOpen, refresh }: { onOpen: (entry: LearningEntry) => void; refresh: number }) {
  const result = useLearningData<{ groups?: EntryGroup[] }>("/api/learning/stats/words?category=learned&days=30", refresh);
  const groups = result?.data?.groups || [];
  return <>
    <div className="learning-section-heading"><div><h2>已学词条</h2><p>按首次学习日期回顾学过的词；点击右侧箭头查看大字说明和原图。</p></div></div>
    <div className="learning-learned-groups">
      {!result ? <div className="learning-loading">正在读取已学词条…</div> : result.error || !groups.length
        ? <div className="learning-empty">{result.error || "还没有已学词条。完成一次今日学习后，词条会出现在这里。"}</div>
        : <EntryGroups groups={groups} onOpen={onOpen} learned />}
    </div>
  </>;
}

function Lists({ favorites, onOpen, refresh }: {
  favorites: boolean;
  onOpen: (entry: LearningEntry, actions?: EntryActions) => void;
  refresh: number;
}) {
  const [revision, setRevision] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const result = useLearningData<ListsResponse>("/api/learning/lists", refresh + revision);

  async function changeList(method: string, title?: string, item?: WordList) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await request(item ? `/api/learning/lists/${encodeURIComponent(item.id)}` : "/api/learning/lists", { method, body: title ? JSON.stringify({ title }) : undefined });
      setRevision((value) => value + 1);
      window.linguangToast?.(method === "DELETE" ? `已删除词单“${item?.title}”` : method === "PATCH" ? `词单已重命名为“${title}”` : `已新建词单“${title}”`);
    } catch (writeError) {
      setError(errorMessage(writeError));
    } finally {
      setBusy(false);
    }
  }

  function entryActions(item?: WordList): EntryActions {
    return {
      removeLabel: item ? "从词单移除" : "取消收藏",
      returnLabel: item ? "返回我的词单" : "返回我的收藏",
      async remove(entry) {
        if (item) await request(`/api/learning/lists/${encodeURIComponent(item.id)}/entries/${encodeURIComponent(entry.id)}`, { method: "DELETE" });
        else await request(`${entryPath(entry)}/favorite`, { method: "POST", body: JSON.stringify({ favorite: false }) });
        setRevision((value) => value + 1);
        window.linguangToast?.(`${item ? "已从词单移除" : "已取消收藏"}“${entry.title}”`);
      },
    };
  }

  const dates = new Map<string, EntryGroup>();
  for (const entry of result?.data?.favorites || []) {
    const date = entry.favoritedAt || "";
    const label = dateLabel(date);
    const group = dates.get(label) || { date, entries: [] };
    group.entries.push(entry);
    dates.set(label, group);
  }

  return <>
    <div className="learning-section-heading"><div><h2>{favorites ? "我的收藏" : "我的词单"}</h2><p>{favorites ? "按收藏日期浏览；收藏与词单分别管理。" : "把想练习的词语按主题整理起来。"}</p></div>
      {!favorites && <button id="learning-create-list" className="button button-primary" type="button" disabled={busy} onClick={() => {
        const title = window.prompt("给词单起个名字，例如：日常问候")?.trim();
        if (title) void changeList("POST", title);
      }}>＋ 新建词单</button>}
    </div>
    {error && <p className="learning-status is-error" role="alert">{error}</p>}
    <div className={favorites ? "learning-favorites-list" : "learning-custom-lists"}>
      {!result ? <div className="learning-loading">正在读取{favorites ? "收藏" : "词单"}…</div>
        : result.error ? <div className="learning-empty">{result.error}</div>
          : favorites ? dates.size ? <EntryGroups groups={[...dates.values()]} onOpen={onOpen} actions={entryActions()} />
            : <div className="learning-empty">还没有收藏。可以在手语词典中收藏想学的词。</div>
            : result.data?.lists?.length ? result.data.lists.map((item) => <details className="learning-list-group learning-custom-list" key={item.id}>
              <summary className="learning-custom-list-summary">{item.title}（{item.entries.length}）</summary>
              <div className="learning-list-heading">
                <button className="text-button" type="button" disabled={busy} onClick={() => {
                  const title = window.prompt("输入新的词单名称", item.title)?.trim();
                  if (title && title !== item.title) void changeList("PATCH", title, item);
                }}>重命名</button>
                <button className="text-button" type="button" disabled={busy} onClick={() => {
                  if (window.confirm(`删除词单“${item.title}”？词条收藏和学习记录不会删除。`)) void changeList("DELETE", undefined, item);
                }}>删除词单</button>
              </div>
              {item.entries.length ? item.entries.map((entry) => <WordRow key={entry.id} entry={entry} onOpen={onOpen} actions={entryActions(item)} />)
                : <p className="learning-empty-inline">这个词单还没有词条。可在手语词典中添加。</p>}
            </details>) : <div className="learning-empty">还没有主题词单。可以新建词单，再从手语词典添加词语。</div>}
    </div>
  </>;
}

export default function LearningWorkspace({ refresh }: { refresh: number }) {
  const [view, setView] = useState<View>("today");
  const [todayRefresh, setTodayRefresh] = useState(0);
  const [statsDays, setStatsDays] = useState(7);
  const [detail, setDetail] = useState<OpenEntry>();
  const previousRefresh = useRef(refresh);
  const detailScroll = useRef(0);
  const returnFocus = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (previousRefresh.current === refresh) return;
    previousRefresh.current = refresh;
    setDetail(undefined);
  }, [refresh]);

  function selectTab(next: View) {
    setView(next);
    if (next === "today") setTodayRefresh((value) => value + 1);
  }

  function onTabKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const nextIndex = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: tabs.length - 1 }[event.key];
    if (nextIndex === undefined) return;
    event.preventDefault();
    const [next] = tabs[(nextIndex + tabs.length) % tabs.length];
    selectTab(next);
    document.getElementById(`learning-tab-${next}`)?.focus();
  }

  function onOpen(entry: LearningEntry, actions?: EntryActions) {
    detailScroll.current = window.scrollY;
    returnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const viewLabel = tabs.find(([key]) => key === view)?.[1];
    setDetail({ entry, actions, returnLabel: actions?.returnLabel || `返回${viewLabel}` });
  }

  const onClose = useCallback(() => {
    setDetail(undefined);
    requestAnimationFrame(() => {
      (returnFocus.current?.isConnected ? returnFocus.current : document.getElementById(`learning-tab-${view}`))?.focus({ preventScroll: true });
      window.scrollTo(0, detailScroll.current);
    });
  }, [view]);

  return <>
    <section className={`learning-page${detail ? " hidden" : ""}`} aria-label="手语学习">
      <nav className="learning-tabs" role="tablist" aria-label="学习页面">
        {tabs.map(([key, label], index) => <button className={`learning-tab${view === key ? " active" : ""}`} key={key} id={`learning-tab-${key}`} type="button" role="tab" aria-selected={view === key} aria-controls={`learning-${key}-view`} data-learning-view={key} tabIndex={view === key ? 0 : -1} onClick={() => selectTab(key)} onKeyDown={(event) => onTabKey(event, index)}>{label}</button>)}
      </nav>
      {tabs.map(([key]) => <section className={`learning-view${view === key ? "" : " hidden"}`} id={`learning-${key}-view`} key={key} role="tabpanel" aria-labelledby={`learning-tab-${key}`}>
        {key === "today" && <LearningToday refresh={refresh + todayRefresh} active={view === "today"} />}
        {view === key && key === "library" && <Library refresh={refresh} onOpen={onOpen} />}
        {view === key && (key === "lists" || key === "favorites") && <Lists refresh={refresh} favorites={key === "favorites"} onOpen={onOpen} />}
        {view === key && key === "stats" && <LearningStats refresh={refresh} days={statsDays} onDays={setStatsDays} onOpen={onOpen} />}
      </section>)}
    </section>
    {detail && <EntryDetail detail={detail} onClose={onClose} />}
  </>;
}
