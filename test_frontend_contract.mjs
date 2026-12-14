import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const read = (path) => readFile(new URL(path, import.meta.url), "utf8");
const [index, css, communication, auth, app, speechRetry, learningToday, shell, communicationPanel, authDialog, recognitionPanel, knowledge, profile, learning, learningData, wordRow, stats] = await Promise.all([
  read("./index.html"), read("./styles.css"), read("./communication_assistant.mjs"), read("./auth_client.mjs"),
  read("./app.js"), read("./speech_retry.mjs"), read("./frontend/src/learning/LearningToday.tsx"),
  read("./frontend/src/shell/AppShell.tsx"), read("./frontend/src/communication/CommunicationPanel.tsx"),
  read("./frontend/src/shell/AuthDialog.tsx"), read("./frontend/src/recognition/RecognitionPanel.tsx"),
  read("./frontend/src/dictionary/DictionaryKnowledge.tsx"), read("./frontend/src/profile/Profile.tsx"),
  read("./frontend/src/learning/LearningWorkspace.tsx"), read("./frontend/src/learning/learningData.ts"),
  read("./frontend/src/learning/WordRow.tsx"), read("./frontend/src/learning/LearningStats.tsx"),
]);
const html = [index, shell, communicationPanel, authDialog, recognitionPanel, knowledge, profile, learning, stats].join("\n");

const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]));
for (const [, id] of communication.matchAll(/el\("#([a-z0-9-]+)"\)/g)) {
  assert.ok(ids.has(id), `communication client references missing #${id}`);
}
for (const [, id] of auth.matchAll(/el\("#([a-z0-9-]+)"\)/g)) {
  assert.ok(ids.has(id), `auth client references missing #${id}`);
}

assert.match(html, /id="communication-record-layout"/);
assert.match(html, /id="history-assistant-panel"/);
assert.match(css, /\.communication-record-layout\.is-history-assistant\s+\.communication-record-detail/);
assert.match(communication, /currentHistorySources = sources/);
assert.match(communication, /data-conversation-id/);
assert.match(auth, /credentials: "same-origin"/);
assert.match(auth, /requireLoginAtStart = options\.requireLoginAtStart === true/);
assert.match(auth, /if \(requireLoginAtStart && !currentUser\) return/);
assert.match(auth, /auth-close.*classList\.toggle\("hidden", requireLoginAtStart && !currentUser\)/);
assert.doesNotMatch(auth, /X-Linguang-User-ID/);
assert.match(html, /data-mode="profile"/);
assert.match(html, /id="profile-avatar-file"/);
assert.match(html, /id="account-logout"/);
assert.match(app, /profilePanel\.classList\.toggle\("hidden", mode !== "profile"\)/);
assert.match(app, /requireLoginAtStart: true/);
assert.match(html, /id="knowledge-search-history-list"/);
assert.match(html, /id="knowledge-history-clear"/);
assert.match(html, /id="knowledge-selection-toolbar"/);
assert.match(html, /id="knowledge-add-favorites"/);
assert.match(html, /id="knowledge-add-today-plan"/);
assert.match(html, /id="app-toast"/);
assert.match(html, /id="knowledge-list-select"/);
assert.match(html, /id="knowledge-create-topic-list"/);
assert.match(knowledge, /data-knowledge-entry-id/);
assert.match(knowledge, /\/api\/learning\/batch-save/);
assert.match(knowledge, /save\("plan"\)/);
assert.match(knowledge, /requireLogin\("knowledge"\)/);
assert.match(css, /\.knowledge-selection-toolbar\{/);
assert.match(css, /\.book-source-select input/);
assert.match(knowledge, /KNOWLEDGE_HISTORY_LIMIT = 20/);
assert.match(knowledge, /KNOWLEDGE_HISTORY_TTL_MS = 24 \* 60 \* 60 \* 1000/);
assert.match(knowledge, /showResult\(entry\.data, true\)/);
assert.match(knowledge, /localStorage\.removeItem\(KNOWLEDGE_HISTORY_KEY\)/);
assert.match(html, /id="transcript-speech-status"/);
assert.match(communication, /className = "transcript-speak"/);
assert.match(communication, /renderTranscriptText\(editor, block\.text \|\| ""\)/);
assert.match(communication, /语音服务连接中断/);
assert.match(communication, /已确认的字幕已保留/);
assert.match(communication, /speechRetryDelay\("network"/);
assert.match(speechRetry, /MAX_SPEECH_NETWORK_RETRIES = RETRY_DELAYS_MS\.length/);
assert.match(knowledge, /className="book-source-body"/);
assert.match(knowledge, /className="book-source-tag"/);
assert.match(css, /\.book-source-body\{display:grid;grid-template-columns:minmax\(0,1fr\) minmax\(180px,\.72fr\)/);
assert.match(css, /\.ai-actions\{position:sticky/);
assert.match(html, /id="learning-panel"/);
assert.match(learning, /\["today", "今日学习"\]/);
assert.match(html, /id="learning-entry-page"/);
assert.match(html, /id="learning-detail-back"/);
assert.match(html, /id="learning-stat-detail-close"/);
assert.match(learning, /\["favorites", "我的收藏"\]/);
assert.match(learning, /role="tabpanel"/);
assert.doesNotMatch(html, /本地演示数据|视频和词条数据由 data\/sign-entries\.json/);
assert.doesNotMatch(html, /id="lookup-aside"|id="aside-title"|id="aside-copy"|id="term-count"/);
assert.doesNotMatch(app, /词条由 Flask 本地接口提供|Atlas 向量检索/);
assert.match(wordRow, /learning-history-word-preview/);
assert.match(wordRow, /learning-word-detail-button/);
assert.match(wordRow, /learning-word-remove/);
assert.match(learning, /function EntryDetail/);
assert.match(learning, /id="learning-detail-back"[^>]+onClick=\{onClose\}/);
assert.match(learning, /function Lists/);
assert.match(learning, /\/api\/learning\/stats\/words\?category=learned/);
assert.match(wordRow, /今日新词/);
assert.match(wordRow, /今日复习/);
assert.match(learningToday, /\/api\/learning\/review/);
assert.match(learningData, /\/api\/learning\/entries/);
assert.match(learning, /EntryGroups groups=\{\[\.\.\.dates.values\(\)\]\}/);
assert.match(stats, /\/api\/learning\/stats\/words\?category=/);
assert.match(app, /\/api\/predict/);
assert.match(learningToday, /masteryRequired/);
console.log("Frontend DOM contract checks passed");
