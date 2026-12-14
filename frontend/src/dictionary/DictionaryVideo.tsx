import { useEffect, useRef, useState, type FormEvent } from "react";
import { errorMessage } from "../api";

interface Term {
  term: string;
  explanation?: string;
  sign_description?: string;
  status?: string;
  video_url?: string;
}
interface Recognition {
  lang: string;
  interimResults: boolean;
  onresult: ((event: { results: { transcript: string }[][] }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  start(): void;
  abort(): void;
}
type Result = { title: string; message?: string; candidates?: Term[]; term?: Term };
const initial = { title: "输入词语开始查询", message: "输入词语或句子，查看已审核的文字说明和示范视频。" };

function Video({ src }: { src: string }) {
  const video = useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = useState(false);
  return <>
    <video className={`sign-video${failed ? " hidden" : ""}`} ref={video} controls preload="metadata" src={src} onError={() => setFailed(true)} />
    {failed && <><p className="video-error">视频加载失败，请检查素材文件后重试。</p><button className="text-button" type="button" onClick={() => { setFailed(false); video.current?.load(); }}>重试加载</button></>}
  </>;
}

export function DictionaryVideo({ apiBase, visible, onKnowledge }: { apiBase: string; visible: boolean; onKnowledge: () => void }) {
  const [terms, setTerms] = useState<Term[]>([]);
  const [query, setQuery] = useState("");
  const [feedback, setFeedback] = useState("");
  const [result, setResult] = useState<Result>(initial);
  const field = useRef<HTMLInputElement>(null);
  const pending = useRef<AbortController>();
  const recognition = useRef<Recognition>();
  const termsLoaded = useRef(false);

  useEffect(() => {
    if (!visible || termsLoaded.current) return;
    const controller = new AbortController();
    fetch(`${apiBase}/api/terms`, { signal: controller.signal }).then(async (response) => {
      if (!response.ok) throw new Error("词条服务暂不可用");
      const data = await response.json();
      if (!controller.signal.aborted) {
        termsLoaded.current = true;
        setTerms(data.terms || []);
      }
    }).catch((error) => {
      if (!controller.signal.aborted) setFeedback(errorMessage(error));
    });
    return () => controller.abort();
  }, [apiBase, visible]);

  useEffect(() => {
    if (!visible) return;
    const stopSpeech = () => {
      if (!recognition.current) return;
      recognition.current.onresult = recognition.current.onerror = null;
      recognition.current.abort();
      recognition.current = undefined;
    };
    window.addEventListener("pagehide", stopSpeech);
    return () => { stopSpeech(); window.removeEventListener("pagehide", stopSpeech); };
  }, [visible]);
  useEffect(() => () => pending.current?.abort(), []);

  async function lookup(text: string) {
    if (!text.trim()) {
      setFeedback("请先输入词语或问题。");
      field.current?.focus();
      return;
    }
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setFeedback("");
    setResult({ title: "正在查询", message: "正在查找词条…" });
    try {
      const response = await fetch(`${apiBase}/api/terms/match`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }), signal: controller.signal,
      });
      const payload = await response.json();
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error(payload.message || "词条服务暂不可用");
      if (payload.match_status === "matched") setResult({ title: "词条匹配", term: payload.term_data });
      else if (["ambiguous", "confirmation_required"].includes(payload.status)) setResult({ title: payload.message, candidates: payload.candidates });
      else setResult({ title: "当前暂未收录", message: "没有匹配到当前词表，请尝试单个词语或已配置别名。" });
    } catch (error) {
      if (controller.signal.aborted) return;
      setResult({ title: "查询暂不可用", message: errorMessage(error) });
      setFeedback("你输入的文字仍保留在输入框中。");
    }
  }

  function startSpeech() {
    const browser = window as Window & { SpeechRecognition?: new () => Recognition; webkitSpeechRecognition?: new () => Recognition };
    const SpeechRecognition = browser.SpeechRecognition || browser.webkitSpeechRecognition;
    if (!SpeechRecognition) { setFeedback("此浏览器不支持语音输入，请直接使用文字查询。"); return; }
    if (recognition.current) {
      recognition.current.onresult = recognition.current.onerror = null;
      recognition.current.abort();
    }
    const recognizer = new SpeechRecognition();
    recognition.current = recognizer;
    recognizer.lang = "zh-CN";
    recognizer.interimResults = false;
    recognizer.onresult = (event) => { setQuery(event.results[0][0].transcript); setFeedback("语音已转为文字，请检查后点击查询。"); };
    recognizer.onerror = (event) => setFeedback(event.error === "not-allowed" ? "麦克风权限未获允许，仍可使用文字查询。" : "语音输入暂不可用，请改用文字查询。");
    try { recognizer.start(); setFeedback("正在听取语音…"); }
    catch { setFeedback("语音输入暂不可用，请直接使用文字查询。"); }
  }

  const entry = result.term;
  function onSubmit(event: FormEvent) { event.preventDefault(); void lookup(query); }
  return <div className={`lookup-main${visible ? "" : " hidden"}`}>
    <div className="mode-switch" id="lookup-mode-switch" role="group" aria-label="查询模式">
      <button className="mode-button active" type="button" data-mode="video">查手语视频</button>
      <button className="mode-button" type="button" data-mode="knowledge" onClick={onKnowledge}>问手语知识</button>
    </div>
    <form id="query-form" className="query-form" onSubmit={onSubmit}>
      <label className="sr-only" htmlFor="query-input">输入词语或问题</label><span className="search-icon" aria-hidden="true">⌕</span>
      <input ref={field} id="query-input" type="text" placeholder="输入一个词语，例如：谢谢" autoComplete="off" value={query} onChange={(event) => setQuery(event.currentTarget.value)} />
      <button type="button" className="mic-button" id="mic-button" aria-label="语音输入" title="语音输入" onClick={startSpeech}>●</button>
      <button type="submit" className="button button-primary query-submit">查询 <span aria-hidden="true">→</span></button>
    </form>
    <div className="query-hint" id="query-hint">语音会先转成可编辑文字，再由你确认查询。</div>
    <div id="query-feedback" className="query-feedback" role="status">{feedback}</div>
    <div className="result-heading"><div className="section-kicker" id="result-label">词条匹配</div></div>
    <div id="lookup-result" className="lookup-result" aria-live="polite">
      {entry ? <article className="entry-card"><div className="entry-card-head"><strong>{entry.term}</strong><span className="review-badge">词条匹配</span></div>
        <div className="entry-body">{entry.explanation && <p className="entry-explanation">{entry.explanation}</p>}{entry.sign_description && <p className="entry-sign-description">{entry.sign_description}</p>}
          <label>示范视频</label>{entry.status === "ready" && entry.video_url ? <Video key={entry.video_url} src={new URL(entry.video_url, apiBase).href} /> : <div className="video-placeholder">示范视频待补充</div>}
        </div></article> : <div className={`lookup-empty${result.candidates ? " candidate-results" : ""}`}>
          {!result.candidates && <span className="empty-search" aria-hidden="true">⌕</span>}<strong>{result.title}</strong>{result.message && <p>{result.message}</p>}
          {result.candidates?.map((candidate) => <button className="term-chip" key={candidate.term} type="button" onClick={() => setResult({ title: "词条匹配", term: candidate })}>查看“{candidate.term}”</button>)}
        </div>}
    </div>
    <div className="candidate-section"><div className="candidate-heading"><span>候选词条</span><small>点击填入查询</small></div><div className="term-list" id="term-list">
      {terms.map((term) => <button type="button" className="term-chip" key={term.term} onClick={() => { setQuery(term.term); void lookup(term.term); }}>{term.term}</button>)}
    </div></div>
  </div>;
}
