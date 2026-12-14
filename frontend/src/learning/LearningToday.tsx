import { useCallback, useEffect, useRef, useState } from "react";
import { request } from "../api";
import { StudyCard, type Rating } from "./StudyCard";

type QueueFilter = "all" | "new" | "review";

interface TodayResponse {
  due?: LearningEntry[];
  new?: LearningEntry[];
  todayRepeat?: LearningEntry[];
  counts?: {
    today?: string;
    streak?: number;
    completed?: number;
    due?: number;
    new?: number;
  };
  settings?: { dailyNewTarget?: number };
}

interface ReviewResponse {
  duplicate?: boolean;
  dayComplete?: boolean;
  repeatToday?: boolean;
  masterySuccesses?: number;
  masteryRequired?: number;
}

function wordLabel(title: string): string {
  return String(title || "").split(" ")[0];
}

function interleaveQueue(data: TodayResponse): LearningEntry[] {
  const initial = [...(data.due || []), ...(data.new || [])];
  const repeats = [...(data.todayRepeat || [])];
  const queue: LearningEntry[] = [];
  while (initial.length) {
    queue.push(...initial.splice(0, 2));
    const repeat = repeats.shift();
    if (repeat) queue.push(repeat);
  }
  return queue.concat(repeats);
}

export default function LearningToday({ refresh, active }: { refresh: number; active: boolean }) {
  const [queue, setQueue] = useState<LearningEntry[]>([]);
  const [cardIndex, setCardIndex] = useState(0);
  const [filter, setFilter] = useState<QueueFilter>("all");
  const [revealed, setRevealed] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [today, setToday] = useState("今天");
  const [streak, setStreak] = useState(0);
  const [completed, setCompleted] = useState(0);
  const [dailyTarget, setDailyTarget] = useState(5);
  const [queueSummary, setQueueSummary] = useState("");
  const busy = useRef(false);
  const refreshQueued = useRef(false);

  const readPlan = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await request<TodayResponse>("/api/learning/today");
      const nextQueue = interleaveQueue(data);
      setQueue(nextQueue);
      setCardIndex(0);
      setFilter("all");
      setRevealed(false);
      setToday(data.counts?.today || "今天");
      setStreak(Number(data.counts?.streak || 0));
      setCompleted(Number(data.counts?.completed || 0));
      setDailyTarget(Number(data.settings?.dailyNewTarget || 5));
      setQueueSummary(`待复习 ${data.counts?.due || 0} 个 · 新词 ${data.counts?.new || 0} 个`);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "今日学习计划读取失败。");
    } finally {
      setLoading(false);
    }
  }, []);

  const loadToday = useCallback(async () => {
    if (busy.current) {
      refreshQueued.current = true;
      return;
    }
    busy.current = true;
    try {
      do {
        refreshQueued.current = false;
        await readPlan();
      } while (refreshQueued.current);
    } finally {
      busy.current = false;
    }
  }, [readPlan]);

  useEffect(() => {
    if (active) void loadToday();
  }, [active, loadToday, refresh]);

  const visibleCardIndex = cardIndex;
  const currentEntry = queue[visibleCardIndex] || null;

  function setQueuePosition(index: number, nextFilter: QueueFilter = filter) {
    setFilter(nextFilter);
    setCardIndex(index);
    setRevealed(false);
  }

  function startGroup(nextFilter: Exclude<QueueFilter, "all">) {
    const nextIndex = queue.findIndex((entry) => Boolean(entry.isNew) === (nextFilter === "new"));
    if (nextIndex >= 0) setQueuePosition(nextIndex, nextFilter);
  }

  function advance(queueAfterReview = queue, fromIndex = visibleCardIndex) {
    for (let index = fromIndex + 1; index < queueAfterReview.length; index += 1) {
      const matches = filter === "all" || Boolean(queueAfterReview[index].isNew) === (filter === "new");
      if (matches) {
        setCardIndex(index);
        setRevealed(false);
        return;
      }
    }
    setCardIndex(queueAfterReview.length);
    setRevealed(false);
  }

  async function changeDailyTarget(value: number) {
    if (busy.current) return;
    busy.current = true;
    setSaving(true);
    const previousValue = dailyTarget;
    setDailyTarget(value);
    setError("");
    try {
      await request("/api/learning/settings", {
        method: "PUT",
        body: JSON.stringify({ dailyNewTarget: value }),
      });
      refreshQueued.current = true;
    } catch (updateError) {
      setDailyTarget(previousValue);
      setError(updateError instanceof Error ? updateError.message : "每日新词数量保存失败。");
    } finally {
      busy.current = false;
      setSaving(false);
      if (refreshQueued.current) void loadToday();
    }
  }

  async function submitReview(entry: LearningEntry, rating: Rating) {
    if (busy.current) return;
    busy.current = true;
    setSaving(true);
    setError("");
    try {
      const eventId = globalThis.crypto?.randomUUID?.()
        || `${Date.now()}_${Math.random().toString(36).slice(2, 12)}`;
      const result = await request<ReviewResponse>("/api/learning/review", {
        method: "POST",
        body: JSON.stringify({ entryId: entry.id, rating, eventId }),
      });
      if (result.dayComplete && !result.duplicate) setCompleted((value) => value + 1);

      let nextQueue = queue;
      if (result.repeatToday) {
        const repeatedEntry = {
          ...entry,
          todayRepeat: true,
          masterySuccesses: result.masterySuccesses,
          masteryRequired: result.masteryRequired,
        };
        const nextOtherCard = queue.findIndex((item, index) => index > visibleCardIndex && item.id !== entry.id);
        const insertAt = Math.min(
          queue.length,
          Math.max(visibleCardIndex + 2, nextOtherCard < 0 ? queue.length : nextOtherCard + 2),
        );
        nextQueue = queue.slice();
        nextQueue.splice(insertAt, 0, repeatedEntry);
        setQueue(nextQueue);
        setQueueSummary(`待复习 ${Math.max(0, nextQueue.length - visibleCardIndex - 1)} 个（含稍后重练）`);
      }
      advance(nextQueue);
    } catch (reviewError) {
      setError(reviewError instanceof Error ? reviewError.message : "练习反馈保存失败，请重试。");
    } finally {
      busy.current = false;
      setSaving(false);
      if (refreshQueued.current) void loadToday();
    }
  }

  const newEntries = queue.map((entry, index) => ({ entry, index })).filter(({ entry }) => entry.isNew);
  const reviewEntries = queue.map((entry, index) => ({ entry, index })).filter(({ entry }) => !entry.isNew);

  return (
    <>
      {error && <p className="learning-status is-error" role="alert">{error}</p>}
      <div className="learning-overview">
        <div><span className="learning-label">今天</span><strong>{today}</strong></div>
        <div><span className="learning-label">连续学习</span><strong>{streak} 天</strong></div>
        <div><span className="learning-label">今天已完成</span><strong>{completed}</strong></div>
        <label className="learning-target">每日新词
          <select aria-label="每日新词数量" value={dailyTarget} disabled={loading || saving} onChange={(event) => void changeDailyTarget(Number(event.currentTarget.value))}>
            <option value="3">3 个</option><option value="5">5 个</option><option value="10">10 个</option>
          </select>
        </label>
      </div>

      <div className="learning-session-heading">
        <div><h2>今天要学</h2><p>{loading ? "正在读取今日计划…" : queueSummary}</p></div>
        <button className="button button-secondary" type="button" disabled={loading || saving} onClick={() => void loadToday()}>刷新计划</button>
      </div>

      {loading ? <div className="learning-loading">正在读取今日学习计划…</div> : <>
        {queue.length > 0 && <div className="learning-queue-panel">
          {[{ key: "new" as const, title: "新词", rows: newEntries }, { key: "review" as const, title: "旧词", rows: reviewEntries }].map((group) => (
            <section className="queue-group" key={group.key}>
              <div className="queue-head">
                <strong className="queue-title">{group.title}</strong>
                <span className="queue-count">{group.rows.length} 个</span>
                {group.rows.length > 0 && <button className="text-button queue-start" type="button" disabled={saving} onClick={() => startGroup(group.key)}>从{group.title}开始</button>}
              </div>
              <div className="queue-chips">
                {group.rows.length === 0 ? <span className="queue-empty">这一组暂时没有</span> : group.rows.map(({ entry, index }) => (
                  <button
                    className={`queue-chip${index === visibleCardIndex ? " is-current" : ""}`}
                    key={`${entry.id}-${index}`}
                    title={entry.title}
                    type="button"
                    disabled={saving}
                    onClick={() => setQueuePosition(index, filter === "all" ? "all" : group.key)}
                  >{wordLabel(entry.title)}</button>
                ))}
              </div>
            </section>
          ))}
        </div>}

        <div className="learning-card-area">
          {currentEntry ? (
            <StudyCard
              entry={currentEntry}
              position={visibleCardIndex + 1}
              total={queue.length}
              revealed={revealed}
              saving={saving}
              onReveal={() => setRevealed(true)}
              onRate={(rating) => void submitReview(currentEntry, rating)}
              onPractice={window.linguangPractice?.supports(currentEntry.title) ? () => window.linguangPractice?.open(currentEntry) : undefined}
            />
          ) : !error && <div className="learning-empty"><strong>今天的学习完成了</strong><p>可以去手语词典收藏新词，或查看学习统计。</p></div>}
        </div>
      </>}
    </>
  );
}
