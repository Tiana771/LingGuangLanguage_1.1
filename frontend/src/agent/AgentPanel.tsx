import { useEffect, useRef, useState, type FormEvent } from "react";
import { createPortal } from "react-dom";
import { EvidenceCards, type AgentCard } from "./EvidenceCards";

interface AgentPanelProps {
  apiBase: string;
  visible: boolean;
}

interface AgentStep {
  id: number;
  label: string;
  detail: string;
  state: "running" | "done";
  open: boolean;
  confirmation?: {
    actionId: string;
    term: string;
    list?: string;
    when?: string;
    kind: ConfirmationKind;
  };
}

interface AgentRun {
  question?: string;
  answer?: string;
  createdAt?: string;
  durationMs?: number;
  tools?: unknown[];
}

interface Reminder {
  id: string;
  title?: string;
  whenText?: string;
  quote?: string;
}

interface EventPayload extends Record<string, unknown> {
  name?: string;
  text?: string;
  raw_arguments?: string;
  took_ms?: number;
  ok?: boolean;
  count?: number;
  titles?: string[];
  pending?: boolean;
  action_id?: string;
  term?: string;
  list?: string;
  kind?: string;
  error?: string;
  message?: string;
  argument?: string;
  when?: string;
  cards?: AgentCard[];
  elapsed_ms?: number;
  tools?: number;
}

interface AgentStreamState {
  nextStepId: number;
  runningStepId: number | null;
  failed: boolean;
}

type ConfirmationKind = "plan" | "wordbook" | "reminder";

const TOOL_LABELS: Record<string, string> = {
  lookup_term: "查词典",
  search_scene: "按场景检索",
  get_sign_video: "调取示范视频",
  search_records: "查沟通记录",
  get_learning_stats: "看学习记录",
  add_to_plan: "加入今日计划",
  add_to_wordbook: "加入词单",
  create_wordbook: "新建词单",
  add_reminder: "记待办",
  list_reminders: "看待办",
  show_big_text: "显示大字",
};

const WRITE_TOOLS = new Set(["add_to_plan", "add_to_wordbook", "add_reminder", "show_big_text"]);
const SUGGESTED_QUESTIONS = ["谢谢的手语怎么打", "去医院看病会用到哪些词", "复诊的手语怎么打"];
const STREAM_SEPARATOR = /\r?\n\r?\n/;

function messageForToolResult(payload: EventPayload): string {
  const name = String(payload.name || "");
  const label = TOOL_LABELS[name] || name;
  if (name === "show_big_text") {
    const display = document.querySelector("#response-display");
    const target = document.querySelector("#response-display-text");
    const shown = Boolean(payload.ok && display && target);
    if (shown && target && display) {
      target.textContent = String(payload.text || "");
      display.classList.remove("hidden");
    }
    return shown ? `已显示大字：${String(payload.text || "")}` : "未能显示大字";
  }

  if (name === "create_wordbook") {
    return payload.ok ? `已新建词单：${payload.list || payload.text || ""}` : `新建词单：${payload.error || "失败"}`;
  }
  if (WRITE_TOOLS.has(name)) {
    if (payload.pending && typeof payload.action_id === "string") return `${label}：待确认`;
    return `${label}：${payload.ok ? "已准备" : String(payload.error || "失败")}`;
  }

  if (!payload.ok) return `${label}：未成功${payload.error ? `（${payload.error}）` : ""}`;
  const titles = Array.isArray(payload.titles) && payload.titles.length ? ` · ${payload.titles.join("、")}` : "";
  return `${label}：找到 ${Number(payload.count || 0)} 条${titles}`;
}

function parseEvent(block: string): { event: string; payload: EventPayload } | null {
  let event = "";
  let data = "";
  block.split(/\r?\n/).forEach((line) => {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data += line.slice(5).trim();
  });
  if (!event) return null;
  try {
    return { event, payload: JSON.parse(data) as EventPayload };
  } catch {
    return null;
  }
}

function historyTime(value?: string): string {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(date);
}

function agentHeaders(): Headers {
  const headers = new Headers({ "Content-Type": "application/json" });
  if (window.LINGUANG_CSRF_TOKEN) headers.set("X-CSRF-Token", window.LINGUANG_CSRF_TOKEN);
  return headers;
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, { credentials: "same-origin", ...options });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(String(data?.message || data?.error || `请求失败（HTTP ${response.status}）`));
  return data as T;
}

export default function AgentPanel({ apiBase, visible }: AgentPanelProps) {
  const [open, setOpen] = useState(false);
  const [question, setQuestion] = useState("");
  const [questionEcho, setQuestionEcho] = useState("");
  const [answer, setAnswer] = useState("");
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [cards, setCards] = useState<AgentCard[]>([]);
  const [status, setStatus] = useState("问一个词，或描述一个场景。");
  const [statusIsError, setStatusIsError] = useState(false);
  const [running, setRunning] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [history, setHistory] = useState<AgentRun[]>([]);
  const [reminders, setReminders] = useState<Reminder[]>([]);
  const [remindersError, setRemindersError] = useState(false);
  const [updatingReminder, setUpdatingReminder] = useState<string | null>(null);
  const [expandedQuotes, setExpandedQuotes] = useState<Set<string>>(new Set());
  const turns = useRef<Array<{ role: "user" | "assistant"; content: string }>>([]);
  const stepCounter = useRef(0);
  const streamedAnswer = useRef("");
  const inputRef = useRef<HTMLInputElement>(null);
  const ballRef = useRef<HTMLButtonElement>(null);
  const drawerOpen = visible && open;

  function closeDrawer() {
    setOpen(false);
    ballRef.current?.focus();
  }

  useEffect(() => {
    if (!visible) setOpen(false);
  }, [visible]);

  useEffect(() => {
    if (!drawerOpen) return;
    const timer = window.setTimeout(() => inputRef.current?.focus(), 100);
    void loadReminders();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeDrawer();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [drawerOpen]);

  useEffect(() => {
    const count = document.querySelector("#reminder-count");
    if (count) count.textContent = String(reminders.length);
  }, [reminders.length]);

  async function loadReminders() {
    try {
      const data = await requestJson<{ items?: Reminder[] }>(`${apiBase}/api/reminders`);
      setReminders(Array.isArray(data.items) ? data.items : []);
      setRemindersError(false);
    } catch {
      setRemindersError(true);
    }
  }

  function resetRun(nextQuestion: string) {
    setQuestionEcho(nextQuestion);
    setSteps([]);
    setCards([]);
    setAnswer("");
    setStatus("正在处理…");
    setStatusIsError(false);
  }

  function processBlock(block: string, state: AgentStreamState) {
    const parsed = parseEvent(block);
    if (!parsed) return;
    const { event, payload } = parsed;

    if (event === "tool_start") {
      const id = state.nextStepId++;
      state.runningStepId = id;
      setSteps((current) => current.concat({
        id,
        label: `正在${TOOL_LABELS[String(payload.name || "")] || String(payload.name || "执行操作")}…`,
        detail: typeof payload.raw_arguments === "string" ? payload.raw_arguments : "",
        state: "running",
        open: false,
      }));
      return;
    }

    if (event === "tool_result") {
      const id = state.runningStepId ?? state.nextStepId++;
      state.runningStepId = null;
      const name = String(payload.name || "");
      const term = String(payload.term || "");
      const kind: ConfirmationKind = name === "add_reminder" || payload.kind === "reminder"
        ? "reminder"
        : name === "add_to_wordbook" || payload.kind === "wordbook" ? "wordbook" : "plan";
      const confirmation = payload.pending && typeof payload.action_id === "string"
        ? {
            actionId: payload.action_id,
            term,
            list: typeof payload.list === "string" ? payload.list : undefined,
            when: typeof payload.when === "string" ? payload.when : undefined,
            kind,
          }
        : undefined;
      const duration = `耗时 ${Number(payload.took_ms || 0)}ms`;
      const detail = payload.argument ? `${payload.argument}\n${duration}` : duration;
      const label = confirmation ? `${TOOL_LABELS[name] || name}：待确认` : messageForToolResult(payload);
      setSteps((current) => {
        const index = current.findIndex((step) => step.id === id);
        if (index < 0) return current.concat({ id, label, detail, state: "done", open: false, confirmation });
        return current.map((step) => step.id === id ? {
          ...step, label, detail: step.detail ? `${step.detail}\n${duration}` : detail, state: "done", confirmation,
        } : step);
      });
      return;
    }

    if (event === "token") {
      const token = String(payload.text || "");
      streamedAnswer.current += token;
      setAnswer((current) => current + token);
    } else if (event === "cards") {
      setCards(Array.isArray(payload.cards) ? payload.cards : []);
    } else if (event === "error") {
      state.failed = true;
      setStatus(`出错：${String(payload.message || "请求失败")}`);
      setStatusIsError(true);
    } else if (event === "done" && !state.failed) {
      setStatus(`用时 ${(Number(payload.elapsed_ms || 0) / 1000).toFixed(1)} 秒 · ${Number(payload.tools || 0)} 次工具调用`);
      setStatusIsError(false);
    }
  }

  async function ask(rawQuestion: string) {
    const nextQuestion = rawQuestion.trim();
    if (!nextQuestion || running) return;
    setRunning(true);
    resetRun(nextQuestion);
    const streamState: AgentStreamState = { nextStepId: stepCounter.current, runningStepId: null, failed: false };
    streamedAnswer.current = "";
    try {
      const response = await fetch(`${apiBase}/api/agent/probe`, {
        method: "POST",
        credentials: "same-origin",
        headers: agentHeaders(),
        body: JSON.stringify({ question: nextQuestion, history: turns.current.slice(-8) }),
      });
      if (response.status === 503) {
        setStatus("AI 能力暂未开启。");
        return;
      }
      if (!response.ok || !response.body) {
        setStatus(`请求失败（HTTP ${response.status}）。`);
        setStatusIsError(true);
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        pending += decoder.decode(chunk.value, { stream: true });
        let separator = STREAM_SEPARATOR.exec(pending);
        while (separator) {
          processBlock(pending.slice(0, separator.index), streamState);
          pending = pending.slice(separator.index + separator[0].length);
          separator = STREAM_SEPARATOR.exec(pending);
        }
      }
      pending += decoder.decode();
      if (pending.trim()) processBlock(pending, streamState);
      stepCounter.current = streamState.nextStepId;
      if (streamedAnswer.current) {
        turns.current.push({ role: "user", content: nextQuestion }, { role: "assistant", content: streamedAnswer.current });
        if (turns.current.length > 8) turns.current = turns.current.slice(-8);
      }
    } catch {
      setStatus("连接中断，请重试。");
      setStatusIsError(true);
    } finally {
      setRunning(false);
    }
  }

  async function commitAction(stepId: number, actionId: string, term: string, kind: ConfirmationKind) {
    setSteps((current) => current.map((step) => step.id === stepId ? { ...step, confirmation: undefined, label: `正在加入「${term}」…` } : step));
    try {
      const data = await requestJson<{ ok?: boolean; error?: string; kind?: string; term?: string; list?: string; alreadyPresent?: boolean }>(
        `${apiBase}/api/agent/commit`,
        { method: "POST", headers: agentHeaders(), body: JSON.stringify({ action_id: actionId }) },
      );
      if (!data.ok) throw new Error(data.error || "操作失败");
      let label = "已加入今日计划";
      if (kind === "reminder") {
        label = `已记下：${data.term || term}`;
        setStatus("已完成 · 到时间前会出现在待办里");
        await loadReminders();
      } else if (kind === "wordbook") {
        label = data.alreadyPresent ? `「${data.term || term}」已在词单「${data.list || ""}」里` : `已把「${data.term || term}」加入词单「${data.list || ""}」`;
        setStatus("已完成 · 打开「手语学习 → 我的词单」可以看到它");
      } else {
        label = data.alreadyPresent ? `「${data.term || term}」已在今日计划里` : `已把「${data.term || term}」加入今日计划`;
        setStatus("已完成 · 打开「手语学习」可以看到它");
      }
      setSteps((current) => current.map((step) => step.id === stepId ? { ...step, label } : step));
    } catch (error) {
      const message = error instanceof Error ? error.message : "加入失败，请重试";
      setSteps((current) => current.map((step) => step.id === stepId ? { ...step, label: `加入失败：${message}` } : step));
    }
  }

  async function reminderAction(reminderId: string, action: "done" | "delete") {
    if (updatingReminder) return;
    setUpdatingReminder(reminderId);
    try {
      await requestJson(`${apiBase}/api/reminders/${encodeURIComponent(reminderId)}/${action}`, { method: "POST", headers: agentHeaders() });
      await loadReminders();
    } catch {
      setStatus("待办操作失败，请稍后重试。");
      setStatusIsError(true);
    } finally {
      setUpdatingReminder(null);
    }
  }

  async function toggleHistory() {
    if (historyOpen) {
      setHistoryOpen(false);
      return;
    }
    setHistoryOpen(true);
    setHistoryLoading(true);
    try {
      const data = await requestJson<{ runs?: AgentRun[] }>(`${apiBase}/api/agent/runs`);
      setHistory(Array.isArray(data.runs) ? data.runs : []);
    } catch {
      setHistory([]);
      setStatus("读取历史失败，请稍后重试。");
      setStatusIsError(true);
    } finally {
      setHistoryLoading(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = question.trim();
    if (!value || running) return;
    setQuestion("");
    void ask(value);
  }

  function toggleQuote(reminderId: string) {
    setExpandedQuotes((current) => {
      const next = new Set(current);
      if (next.has(reminderId)) next.delete(reminderId);
      else next.add(reminderId);
      return next;
    });
  }

  const reminderRoot = document.querySelector("#reminder-react-root");
  const reminderContent = (
    <>
      <p className="reminder-empty" hidden={reminders.length > 0 && !remindersError}>
        {remindersError ? "待办读取失败，重新打开助手可重试。" : "还没有待办。对 AI 助手说“帮我记个待办”。"}
      </p>
      <ol className="reminder-list" aria-live="polite">
        {reminders.map((item) => {
          const quoteOpen = expandedQuotes.has(item.id);
          return <li className="reminder-item" key={item.id}>
            <p className="reminder-item-title">{item.title || "（没写要做什么）"}</p>
            <p className="reminder-item-when">{item.whenText || "时间没写"}</p>
            <p className="reminder-item-quote" hidden={!quoteOpen}>{item.quote || ""}</p>
            <div className="reminder-actions">
              <button type="button" disabled={!item.quote} onClick={() => toggleQuote(item.id)}>{quoteOpen ? "收起原文" : "看原文"}</button>
              <button type="button" disabled={updatingReminder !== null} onClick={() => void reminderAction(item.id, "done")}>完成</button>
              <button className="danger" type="button" disabled={updatingReminder !== null} onClick={() => void reminderAction(item.id, "delete")}>删除</button>
            </div>
          </li>;
        })}
      </ol>
    </>
  );

  return <>
    <div className="agent-ball-wrap">
      <button ref={ballRef} className={`agent-ball${visible ? "" : " hidden"}`} type="button" aria-label={drawerOpen ? "关闭 AI 助手" : "打开 AI 助手"} aria-expanded={drawerOpen} aria-controls="agent-drawer" onClick={() => setOpen((current) => !current)}>
        <svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3.5 13.6 8l4.4 1.6-4.4 1.6L12 15.7l-1.6-4.5L6 9.6 10.4 8Z"/><path d="M17.5 15.5l.7 1.9 1.8.7-1.8.7-.7 1.9-.7-1.9-1.8-.7 1.8-.7Z"/></svg>
      </button>
    </div>

    <aside id="agent-drawer" className={`agent-drawer${drawerOpen ? " open" : ""}`} aria-hidden={!drawerOpen} aria-label="AI 助手">
      <header className="agent-drawer-head">
        <div><strong>AI 助手</strong><p>可以查词条、按场景找词、调取示范视频。</p></div>
        <div className="agent-head-actions">
          <button className="text-button" type="button" aria-label="查看历史记录" onClick={() => void toggleHistory()}>{historyOpen ? "收起" : "历史"}</button>
          <button className="text-button" type="button" aria-label="关闭 AI 助手面板" onClick={closeDrawer}>关闭</button>
        </div>
      </header>

      <div className="agent-drawer-body" id="agent-drawer-body">
        {historyOpen && <div className="agent-history" id="agent-history">
          {historyLoading ? <p className="agent-history-empty">加载中…</p> : history.length === 0 ? <p className="agent-history-empty">还没有记录。问一个问题就会出现在这里。</p> : history.map((run, index) => <button className="agent-history-item" key={`${run.createdAt || "run"}-${index}`} type="button" onClick={() => { setHistoryOpen(false); setQuestion(run.question || ""); inputRef.current?.focus(); }}>
            <span className="q">{run.question || "（未记录问题）"}</span>
            <span className="meta">{historyTime(run.createdAt)} · {(run.tools || []).length} 次工具调用 · {(Number(run.durationMs || 0) / 1000).toFixed(1)} 秒</span>
            <span className="a">{run.answer || ""}</span>
          </button>)}
        </div>}
        {questionEcho && <div className="agent-question-echo">{questionEcho}</div>}
        <div className="agent-steps">
          {steps.map((step) => <div className={`agent-step ${step.state}${step.open ? " open" : ""}`} key={step.id}>
            <span className="agent-step-dot" />
            <button className="agent-step-label" type="button" onClick={() => setSteps((current) => current.map((item) => item.id === step.id ? { ...item, open: !item.open } : item))}>{step.label}</button>
            <pre className="agent-step-detail">{step.detail}</pre>
            {step.confirmation && <div className="agent-confirm">
              <span>{step.confirmation.kind === "reminder" ? `要把「${step.confirmation.term}」记成待办吗？${step.confirmation.when ? `（${step.confirmation.when}）` : ""}` : step.confirmation.kind === "wordbook" ? `要把「${step.confirmation.term}」加入词单「${step.confirmation.list || "AI 词单"}」吗？` : `要把「${step.confirmation.term}」加入今日计划吗？`}</span>
              <button className="agent-confirm-yes" type="button" onClick={() => void commitAction(step.id, step.confirmation!.actionId, step.confirmation!.term, step.confirmation!.kind)}>{step.confirmation.kind === "reminder" ? "确认记下" : step.confirmation.kind === "wordbook" ? "确认加入词单" : "确认加入"}</button>
              <button className="agent-confirm-no" type="button" onClick={() => setSteps((current) => current.map((item) => item.id === step.id ? { ...item, confirmation: undefined, label: "已取消加入" } : item))}>不用了</button>
            </div>}
          </div>)}
        </div>
        <EvidenceCards cards={cards} />
        <div className="agent-answer">{answer}</div>
      </div>

      <div className={`agent-status${statusIsError ? " error" : ""}`} role="status" aria-live="polite">{status}</div>
      <div className="agent-chips">{SUGGESTED_QUESTIONS.map((item) => <button className="agent-chip" type="button" key={item} onClick={() => { setQuestion(item); inputRef.current?.focus(); }}>{item}</button>)}</div>
      <form className="agent-form" id="agent-form" onSubmit={handleSubmit}>
        <label className="sr-only" htmlFor="agent-question">向 AI 助手提问</label>
        <input ref={inputRef} id="agent-question" type="text" maxLength={500} placeholder="例如：谢谢的手语怎么打" autoComplete="off" value={question} onChange={(event) => setQuestion(event.currentTarget.value)} />
        <button className="button button-primary" id="agent-send" type="submit" disabled={running || !question.trim()}>发送</button>
      </form>
    </aside>
    {reminderRoot && createPortal(reminderContent, reminderRoot)}
  </>;
}
