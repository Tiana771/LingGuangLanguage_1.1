import { useEffect, useRef } from "react";

export type Rating = "forgot" | "fuzzy" | "remembered";

interface StudyCardProps {
  entry: LearningEntry;
  position: number;
  total: number;
  revealed: boolean;
  saving: boolean;
  onReveal: () => void;
  onRate: (rating: Rating) => void;
  onPractice?: () => void;
}

const RATINGS: Array<{ value: Rating; label: string }> = [
  { value: "forgot", label: "忘记了" },
  { value: "fuzzy", label: "有点模糊" },
  { value: "remembered", label: "记得" },
];

export function StudyCard({ entry, position, total, revealed, saving, onReveal, onRate, onPractice }: StudyCardProps) {
  const answer = useRef<HTMLDivElement>(null);
  const book = entry.book ? `第 ${entry.book} 册` : "词典";
  const page = entry.page ? `第 ${entry.page} 页` : entry.anchor || "";
  const remaining = Math.max(0, (entry.masteryRequired || 0) - (entry.masterySuccesses || 0));

  useEffect(() => {
    if (revealed) answer.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [revealed]);

  return (
    <article className="learning-study-card">
      <div className="learning-card-top">
        <span className={`learning-kind ${entry.isNew ? "is-new" : "is-review"}`}>{entry.isNew ? "新词" : "复习"}</span>
        <span className="learning-progress">{position} / {total}</span>
      </div>
      <h3 className="learning-word">{entry.title}</h3>
      <p className="learning-card-source">{[book, page].filter(Boolean).join(" · ")}</p>
      {entry.todayRepeat && <p className="learning-mastery-progress">这个词还需要连续答对 {remaining} 次</p>}
      <div className="learning-action-row">
        {!revealed && <button className="button button-primary learning-reveal" type="button" onClick={onReveal}>查看动作说明</button>}
        {onPractice && <button className="button learning-practice" type="button" disabled={saving} onClick={onPractice}>跟我做</button>}
      </div>
      {revealed && <div ref={answer} className="learning-answer">
        <p className="learning-original-text">{entry.text || "词条暂时没有文字说明。"}</p>
        {!!entry.images?.length && <div className="learning-image-gallery">
          {entry.images.slice(0, 4).map((image, index) => (
            <img className="learning-entry-image" key={`${image}-${index}`} src={image}
              alt={`${entry.title}手语词典原图`} loading="lazy" onError={(event) => { event.currentTarget.hidden = true; }} />
          ))}
        </div>}
        <p className="learning-feedback-prompt">回想动作后，选择你这次记得的程度：</p>
        <div className="learning-rating-buttons">
          {RATINGS.map(({ value, label }) => (
            <button className={`learning-rating rating-${value}`} key={value} type="button"
              disabled={saving} onClick={() => onRate(value)}>{saving ? "正在保存…" : label}</button>
          ))}
        </div>
      </div>}
    </article>
  );
}
