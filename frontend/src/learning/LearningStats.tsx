import { useState, type CSSProperties } from "react";
import { EntryGroups } from "./WordRow";
import { useLearningData, type EntryGroup } from "./learningData";

const categories = [
  ["今日已学", "todayWords", "today"], ["练习次数", "practiceCount", "all"], ["记得", "remembered", "remembered"],
  ["有点模糊", "fuzzy", "fuzzy"], ["忘记了", "forgot", "forgot"], ["待复习", "due", "due"],
] as const;
type Category = typeof categories[number][2];
interface StatsResponse {
  totals?: Partial<Record<typeof categories[number][1], number>>;
  chart?: { date: string; total: number }[];
  hardWords?: (LearningEntry & { reason: string })[];
}

function StatWords({ category, title, days, refresh, onClose, onOpen }: {
  category: Category; title: string; days: number; refresh: number; onClose: () => void; onOpen: (entry: LearningEntry) => void;
}) {
  const result = useLearningData<{ groups?: EntryGroup[] }>(`/api/learning/stats/words?category=${category}&days=${days}`, refresh);
  const groups = result?.data?.groups || [];
  return <section id="learning-stat-details" className="learning-stat-details" aria-live="polite">
    <button id="learning-stat-detail-close" className="text-button learning-stat-detail-close" type="button" onClick={onClose}>收起</button>
    <div id="learning-stat-detail-content">
      {!result ? <div className="learning-loading">正在读取“{title}”词汇…</div> : result.error ? <div className="learning-empty">{result.error}</div> : <>
        <h3 className="learning-stat-detail-title">{title}对应的词汇</h3>
        {groups.length ? <EntryGroups groups={groups} today={category === "today"} onOpen={onOpen} /> : <p className="learning-empty-inline">这个统计周期内没有对应词汇。</p>}
      </>}
    </div>
  </section>;
}

export function LearningStats({ refresh, days, onDays, onOpen }: {
  refresh: number; days: number; onDays: (days: number) => void; onOpen: (entry: LearningEntry) => void;
}) {
  const [selected, setSelected] = useState<Category>();
  const result = useLearningData<StatsResponse>(`/api/learning/stats?days=${days}`, refresh);
  const chart = result?.data?.chart || [];
  const hardest = result?.data?.hardWords || [];
  const max = Math.max(1, ...chart.map((day) => day.total));

  return <>
    <div className="learning-section-heading">
      <div><h2>学习统计</h2><p>根据你提交的复习反馈统计，不代表完整掌握程度。</p></div>
      <div className="learning-range" role="group" aria-label="统计周期">{[7, 30].map((range) => <button key={range} type="button" className={range === days ? "active" : ""} data-stats-days={range} aria-pressed={range === days} onClick={() => { setSelected(undefined); onDays(range); }}>近 {range} 天</button>)}</div>
    </div>
    {result?.data && <>
      <div id="learning-stat-totals" className="learning-stat-totals">{categories.map(([label, key, category]) => <button key={category} type="button" className="learning-stat" aria-expanded={selected === category} onClick={() => setSelected(selected === category ? undefined : category)}><span className="learning-label">{label}</span><strong>{result.data?.totals?.[key] || 0}</strong></button>)}</div>
      {selected && <StatWords category={selected} title={categories.find((item) => item[2] === selected)?.[0] || ""} days={days} refresh={refresh} onClose={() => setSelected(undefined)} onOpen={onOpen} />}
    </>}
    <div className="learning-chart-section"><h3>每日练习</h3>
      {!result ? <div className="learning-loading">正在读取统计…</div> : result.error ? <div className="learning-empty" role="alert">{result.error}</div>
        : <div id="learning-chart" className="learning-chart" role="img" aria-label={`每日练习次数，${chart.map((day) => `${day.date} ${day.total}次`).join("，")}`} style={{ gridTemplateColumns: `repeat(${Math.max(1, chart.length)}, minmax(12px, 1fr))` }}>
          {chart.map((day) => <div className="learning-chart-day" key={day.date} title={`${day.date}：${day.total} 次`}><span className="learning-chart-value">{day.total}</span><div className="learning-chart-bar" aria-hidden="true" style={{ "--bar-height": `${Math.max(day.total ? 5 : 2, day.total / max * 100)}%` } as CSSProperties} /><span className="learning-chart-date">{day.date.slice(5)}</span></div>)}
        </div>}
    </div>
    {result?.data && <div className="learning-list-group"><h3>需要多复习</h3><div className="learning-hard-words">
      {hardest.length ? hardest.map((entry) => <button className="learning-hard-word" key={entry.id} type="button" onClick={() => onOpen(entry)}>{entry.title} · {entry.reason}</button>) : <p className="learning-empty-inline">今天没有忘记的词，也没有连续多天答错的词。</p>}
    </div></div>}
  </>;
}
