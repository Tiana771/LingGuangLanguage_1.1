import { useEffect, useState } from "react";
import { errorMessage, request } from "../api";

export interface EntryGroup {
  date: string;
  type?: string;
  entries: LearningEntry[];
}

export interface WordList {
  id: string;
  title: string;
  entries: LearningEntry[];
}

export function dateLabel(value?: string) {
  if (!value || value === "逾期") return value || "日期未记录";
  const date = new Date(value.length === 10 ? `${value}T12:00:00` : value);
  if (Number.isNaN(date.getTime())) return "日期未记录";
  if (date.toDateString() === new Date().toDateString()) return "今天";
  return `${date.getFullYear()}年${date.getMonth() + 1}月${date.getDate()}日`;
}

export function sourceLabel(entry: LearningEntry) {
  return [entry.book ? `第 ${entry.book} 册` : "词典", entry.page ? `第 ${entry.page} 页` : entry.anchor].filter(Boolean).join(" · ");
}

export function entryPath(entry: LearningEntry) {
  return `/api/learning/entries/${encodeURIComponent(entry.id)}`;
}

export async function loadEntry(entry: LearningEntry, signal?: AbortSignal) {
  if (entry.text && Array.isArray(entry.images)) return entry;
  const result = await request<{ entry?: LearningEntry }>(entryPath(entry), { signal });
  return result.entry || entry;
}

export function useLearningData<T>(path: string, refresh = 0) {
  const [result, setResult] = useState<{ path: string; refresh: number; data?: T; error?: string }>();
  useEffect(() => {
    const controller = new AbortController();
    request<T>(path, { signal: controller.signal }).then((data) => {
      if (!controller.signal.aborted) setResult({ path, refresh, data });
    }).catch((error) => {
      if (!controller.signal.aborted) setResult({ path, refresh, error: errorMessage(error) });
    });
    return () => controller.abort();
  }, [path, refresh]);
  return result?.path === path && result.refresh === refresh ? result : undefined;
}

