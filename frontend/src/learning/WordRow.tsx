import { useState } from "react";
import { errorMessage } from "../api";
import { dateLabel, loadEntry, sourceLabel, type EntryGroup } from "./learningData";

export interface EntryActions {
  removeLabel: string;
  returnLabel: string;
  remove: (entry: LearningEntry) => Promise<void>;
}

export function WordRow({ entry, onOpen, actions }: {
  entry: LearningEntry;
  onOpen: (entry: LearningEntry, actions?: EntryActions) => void;
  actions?: EntryActions;
}) {
  const [expanded, setExpanded] = useState(false);
  const [preview, setPreview] = useState<LearningEntry>();
  const [loading, setLoading] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [error, setError] = useState("");

  async function togglePreview() {
    setExpanded(!expanded);
    if (expanded || preview || loading) return;
    setLoading(true);
    setError("");
    try {
      setPreview(await loadEntry(entry));
    } catch (readError) {
      setError(errorMessage(readError));
    } finally {
      setLoading(false);
    }
  }

  async function remove() {
    if (!actions || removing) return;
    setRemoving(true);
    try {
      await actions.remove(entry);
    } catch (removeError) {
      window.linguangToast?.(errorMessage(removeError));
    } finally {
      setRemoving(false);
    }
  }

  return <div className="learning-history-word">
    <div className="learning-history-word-line">
      <button className="learning-history-word-button" type="button" aria-label={`展开${entry.title}的简要说明`} aria-expanded={expanded} onClick={() => void togglePreview()}>{entry.title}</button>
      <button className="learning-word-detail-button" type="button" title="打开大字详情" aria-label={`打开${entry.title}的大字详情`} onClick={() => onOpen(entry, actions)}>›</button>
      {actions && <button className="learning-word-remove" type="button" disabled={removing} onClick={() => void remove()}>{actions.removeLabel}</button>}
    </div>
    {expanded && <div className="learning-history-word-preview" aria-live="polite">
      {preview ? <><span className="learning-word-preview-source">{sourceLabel(preview)}</span><p className="learning-word-preview-description">{preview.text || "暂无文字说明。"}</p></>
        : <span className="learning-word-preview-loading">{error || "正在读取词语说明…"}</span>}
    </div>}
  </div>;
}

export function EntryGroups({ groups, onOpen, actions, learned = false, today = false }: {
  groups: EntryGroup[];
  onOpen: (entry: LearningEntry, actions?: EntryActions) => void;
  actions?: EntryActions;
  learned?: boolean;
  today?: boolean;
}) {
  return <>{groups.map((group) => <details className={learned ? "learning-learned-date" : "learning-date-group"} key={`${group.date}-${group.type || ""}`}>
    <summary className="learning-date-heading">{today ? (group.type === "new" ? "今日新词" : "今日复习") : dateLabel(group.date)}（{group.entries.length}）</summary>
    <div className="learning-date-entries">{group.entries.map((entry) => <WordRow key={entry.id} entry={entry} onOpen={onOpen} actions={actions} />)}</div>
  </details>)}</>;
}

