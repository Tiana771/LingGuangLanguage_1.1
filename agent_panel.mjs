// AI 助手抽屉：右下角悬浮球 + 右侧面板。
// 只负责界面与流式解析，检索、工具调用与写操作都在服务端完成。

const TOOL_LABELS = {
  lookup_term: "查词典",
  search_scene: "按场景检索",
  get_sign_video: "调取示范视频",
  add_to_plan: "加入今日计划",
  add_to_wordbook: "加入词单",
  create_wordbook: "新建词单",
  add_reminder: "记待办",
  list_reminders: "看待办",
  show_big_text: "显示大字",
  get_learning_stats: "看学习记录",
};

const WRITE_TOOLS = new Set(["add_to_plan", "add_to_wordbook", "add_reminder", "show_big_text"]);
const SEP = String.fromCharCode(10, 10);

export function initializeAgentPanel({ apiBase = "" } = {}) {
  const ball = document.querySelector("#agent-ball");
  const drawer = document.querySelector("#agent-drawer");
  if (!ball || !drawer) return;

  const closeButton = drawer.querySelector("#agent-close");
  const form = drawer.querySelector("#agent-form");
  const input = drawer.querySelector("#agent-question");
  const sendButton = drawer.querySelector("#agent-send");
  const stepsBox = drawer.querySelector("#agent-steps");
  const cardsBox = drawer.querySelector("#agent-cards");
  const answerBox = drawer.querySelector("#agent-answer");
  const statusBox = drawer.querySelector("#agent-status");
  const historyButton = drawer.querySelector("#agent-history-toggle");
  const historyBox = drawer.querySelector("#agent-history");
  const questionEcho = drawer.querySelector("#agent-question-echo");
  // 待办块在沟通助手的左侧记录栏，不在抽屉内部。
  const reminderList = document.querySelector("#reminder-list");
  const reminderCount = document.querySelector("#reminder-count");
  const reminderEmpty = document.querySelector("#reminder-empty");

  let running = false;
  let turns = [];

  function open() {
    drawer.classList.add("open");
    loadReminders();
    drawer.setAttribute("aria-hidden", "false");
    ball.setAttribute("aria-expanded", "true");
    window.setTimeout(() => input.focus(), 120);
  }

  function close() {
    drawer.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
    ball.setAttribute("aria-expanded", "false");
    ball.focus();
  }

  function toggle() {
    drawer.classList.contains("open") ? close() : open();
  }

  function showBigText(value) {
    const display = document.querySelector("#response-display");
    const target = document.querySelector("#response-display-text");
    if (!display || !target) return false;
    target.textContent = value;
    display.classList.remove("hidden");
    return true;
  }

  function addStep(text) {
    const row = document.createElement("div");
    row.className = "agent-step running";
    const dot = document.createElement("span");
    dot.className = "agent-step-dot";
    const label = document.createElement("button");
    label.type = "button";
    label.className = "agent-step-label";
    label.textContent = text;
    const detail = document.createElement("pre");
    detail.className = "agent-step-detail";
    label.addEventListener("click", () => row.classList.toggle("open"));
    row.append(dot, label, detail);
    stepsBox.append(row);
    return row;
  }

  function renderCards(cards) {
    cardsBox.replaceChildren();
    (cards || []).forEach((card) => {
      const item = document.createElement("article");
      item.className = "agent-card";
      if (card.video) {
        const video = document.createElement("video");
        video.src = card.video;
        video.controls = true;
        video.preload = "metadata";
        video.className = "agent-card-video";
        item.append(video);
      } else if (Array.isArray(card.images) && card.images.length) {
        const image = document.createElement("img");
        image.src = card.images[0];
        image.loading = "lazy";
        image.alt = card.title || "词典插图";
        image.className = "agent-card-image";
        item.append(image);
      }
      const body = document.createElement("div");
      body.className = "agent-card-body";
      const meta = document.createElement("div");
      meta.className = "agent-card-meta";
      meta.textContent =
        [card.book ? `第 ${card.book} 册` : "", card.page ? `第 ${card.page} 页` : ""]
          .filter(Boolean)
          .join(" · ") || "已审核词典";
      const name = document.createElement("div");
      name.className = "agent-card-name";
      name.textContent = card.title || "";
      body.append(meta, name);
      if (card.text) {
        const desc = document.createElement("p");
        desc.className = "agent-card-desc";
        desc.textContent = card.text;
        body.append(desc);
      }
      item.append(body);
      cardsBox.append(item);
    });
  }

  async function commit(row, actionId, label, term) {
    const bar = row.querySelector(".agent-confirm");
    if (bar) bar.remove();
    label.textContent = `正在加入「${term}」…`;
    try {
      const response = await fetch(`${apiBase}/api/agent/commit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action_id: actionId }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.ok) {
        label.textContent = `加入失败：${data.error || `HTTP ${response.status}`}`;
        return;
      }
      if (data.kind === "reminder") {
        loadReminders();
        label.textContent = `已记下：${data.term}${data.list ? `（${data.list}）` : ""}`;
        statusBox.textContent = "已完成 · 到时间前会出现在待办里";
      } else if (data.kind === "wordbook") {
        label.textContent = data.alreadyPresent
          ? `「${data.term}」已在词单「${data.list}」里`
          : `已把「${data.term}」加入词单「${data.list}」`;
        statusBox.textContent = "已完成 · 打开「手语学习 → 我的词单」可以看到它";
      } else {
        label.textContent = data.alreadyPresent
          ? `「${data.term}」已在今日计划里`
          : `已把「${data.term}」加入今日计划`;
        statusBox.textContent = "已完成 · 打开「手语学习」可以看到它";
      }
      window.dispatchEvent(new CustomEvent("linguang:plan-updated"));
    } catch (error) {
      label.textContent = "加入失败，请重试";
    }
  }

  function renderConfirm(row, payload, isWordbook = false, isReminder = false) {
    const bar = document.createElement("div");
    bar.className = "agent-confirm";
    const text = document.createElement("span");
    text.textContent = isReminder
      ? `要把「${payload.term}」记成待办吗？${payload.when ? `（${payload.when}）` : ""}`
      : isWordbook
        ? `要把「${payload.term}」加入词单「${payload.list || "AI 词单"}」吗？`
        : `要把「${payload.term}」加入今日计划吗？`;
    const yes = document.createElement("button");
    yes.type = "button";
    yes.className = "agent-confirm-yes";
    yes.textContent = isReminder ? "确认记下" : isWordbook ? "确认加入词单" : "确认加入";
    const no = document.createElement("button");
    no.type = "button";
    no.className = "agent-confirm-no";
    no.textContent = "不用了";
    const label = row.querySelector(".agent-step-label");
    yes.addEventListener("click", () => commit(row, payload.action_id, label, payload.term));
    no.addEventListener("click", () => {
      bar.remove();
      label.textContent = "已取消加入";
    });
    bar.append(text, yes, no);
    row.append(bar);
  }

  function reset() {
    if (questionEcho) {
      questionEcho.hidden = true;
      questionEcho.textContent = "";
    }
    stepsBox.replaceChildren();
    cardsBox.replaceChildren();
    answerBox.textContent = "";
    statusBox.textContent = "正在处理…";
    statusBox.classList.remove("error");
  }

  function handleBlock(block, state) {
    let event = "";
    let data = "";
    block.split(String.fromCharCode(10)).forEach((row) => {
      if (row.startsWith("event:")) event = row.slice(6).trim();
      else if (row.startsWith("data:")) data += row.slice(5).trim();
    });
    if (!event) return;
    let payload = {};
    try {
      payload = JSON.parse(data);
    } catch {
      return;
    }

    if (event === "tool_start") {
      state.running = addStep(`正在${TOOL_LABELS[payload.name] || payload.name}…`);
      state.running.querySelector(".agent-step-detail").textContent = payload.raw_arguments || "";
    } else if (event === "tool_result") {
      const row = state.running || addStep("");
      state.running = null;
      row.classList.remove("running");
      row.classList.add("done");
      const label = TOOL_LABELS[payload.name] || payload.name;
      const labelNode = row.querySelector(".agent-step-label");
      const detail = row.querySelector(".agent-step-detail");
      detail.textContent = `${payload.raw_arguments || ""}耗时 ${payload.took_ms}ms`;

      if (WRITE_TOOLS.has(payload.name)) {
        if (payload.name === "show_big_text") {
          const shown = payload.ok && showBigText(payload.text || "");
          labelNode.textContent = shown ? `已显示大字：${payload.text}` : "未能显示大字";
        } else if (payload.pending && payload.action_id) {
          const isWordbook = payload.name === "add_to_wordbook" || payload.kind === "wordbook";
          const isReminder = payload.name === "add_reminder" || payload.kind === "reminder";
          labelNode.textContent = isReminder ? "记待办：待确认"
            : isWordbook ? "加入词单：待确认" : "加入今日计划：待确认";
          renderConfirm(row, payload, isWordbook, isReminder);
        } else if (payload.name === "create_wordbook") {
          labelNode.textContent = payload.ok
            ? `已新建词单：${payload.list || payload.text || ""}`
            : `新建词单：${payload.error || "失败"}`;
        } else if (payload.name === "add_to_wordbook") {
          labelNode.textContent = `加入词单：${payload.ok ? "已准备" : payload.error || "失败"}`;
        } else {
          labelNode.textContent = `加入今日计划：${payload.ok ? "已准备" : payload.error || "失败"}`;
        }
      } else if (payload.ok) {
        const titles = Array.isArray(payload.titles) && payload.titles.length ? ` · ${payload.titles.join("、")}` : "";
        labelNode.textContent = `${label}：找到 ${payload.count || 0} 条${titles}`;
        detail.textContent += ` · 命中 ${payload.count || 0} 条`;
      } else {
        labelNode.textContent = `${label}：未成功${payload.error ? `（${payload.error}）` : ""}`;
      }
    } else if (event === "token") {
      state.text += payload.text || "";
      answerBox.textContent = state.text;
    } else if (event === "cards") {
      renderCards(payload.cards);
    } else if (event === "error") {
      statusBox.textContent = `出错：${payload.message || ""}`;
      statusBox.classList.add("error");
    } else if (event === "done") {
      const seconds = (payload.elapsed_ms / 1000).toFixed(1);
      statusBox.textContent = `用时 ${seconds} 秒 · ${payload.tools} 次工具调用`;
      statusBox.classList.remove("error");
    }
  }


  function formatRunTime(value) {
    if (!value) return "";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "";
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
  }

  function renderHistory(runs) {
    if (!runs.length) {
      historyBox.innerHTML = '<p class="agent-history-empty">还没有记录。问一个问题就会出现在这里。</p>';
      return;
    }
    historyBox.innerHTML = "";
    runs.forEach((run) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "agent-history-item";
      const question = document.createElement("span");
      question.className = "q";
      question.textContent = run.question || "（未记录问题）";
      const meta = document.createElement("span");
      meta.className = "meta";
      const seconds = ((run.durationMs || 0) / 1000).toFixed(1);
      const tools = (run.tools || []).length;
      meta.textContent = `${formatRunTime(run.createdAt)} · ${tools} 次工具调用 · ${seconds} 秒`;
      const answer = document.createElement("span");
      answer.className = "a";
      answer.textContent = run.answer || "";
      button.append(question, meta, answer);
      button.addEventListener("click", () => {
        historyBox.hidden = true;
        historyButton.textContent = "历史";
        input.value = run.question || "";
        input.focus();
      });
      historyBox.appendChild(button);
    });
  }

  async function toggleHistory() {
    if (!historyBox.hidden) {
      historyBox.hidden = true;
      historyButton.textContent = "历史";
      return;
    }
    historyBox.hidden = false;
    historyButton.textContent = "收起";
    historyBox.innerHTML = '<p class="agent-history-empty">加载中…</p>';
    try {
      const response = await fetch(`${apiBase}/api/agent/runs`, { credentials: "same-origin" });
      const data = await response.json();
      renderHistory((data && data.runs) || []);
    } catch (error) {
      historyBox.innerHTML = '<p class="agent-history-empty">读取历史失败，请稍后重试。</p>';
    }
  }

  // 待办：列表、完成、删除、看原文。读取走 /api/reminders，写入在工具确认时完成。
  function reminderItem(item) {
    const row = document.createElement("li");
    row.className = "reminder-item";

    const title = document.createElement("p");
    title.className = "reminder-item-title";
    title.textContent = item.title || "（没写要做什么）";

    const when = document.createElement("p");
    when.className = "reminder-item-when";
    when.textContent = item.whenText || "时间没写";

    const actions = document.createElement("div");
    actions.className = "reminder-actions";

    const quote = document.createElement("p");
    quote.className = "reminder-item-quote";
    quote.textContent = item.quote || "";
    quote.hidden = true;

    const look = document.createElement("button");
    look.type = "button";
    look.textContent = "看原文";
    look.addEventListener("click", () => {
      if (!item.quote) {
        look.disabled = true;
        return;
      }
      quote.hidden = !quote.hidden;
      look.textContent = quote.hidden ? "看原文" : "收起原文";
    });

    const done = document.createElement("button");
    done.type = "button";
    done.textContent = "完成";
    done.addEventListener("click", async () => {
      done.disabled = true;
      await reminderAction(item.id, "done");
    });

    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "删除";
    remove.addEventListener("click", async () => {
      remove.disabled = true;
      await reminderAction(item.id, "delete");
    });

    if (!item.id) {
      done.disabled = true;
      remove.disabled = true;
    }
    actions.append(look, done, remove);
    row.append(title, when, quote, actions);
    return row;
  }

  async function reminderAction(id, action) {
    try {
      const response = await fetch(`${apiBase}/api/reminders/${encodeURIComponent(id)}/${action}`, {
        method: "POST",
        credentials: "same-origin",
      });
      if (!response.ok) statusBox.textContent = "这个待办没处理成功，请稍后重试";
    } catch (error) {
      statusBox.textContent = "网络异常，待办没处理成功";
    }
    await loadReminders();
  }

  async function loadReminders() {
    if (!reminderList) return;
    try {
      const response = await fetch(`${apiBase}/api/reminders`, { credentials: "same-origin" });
      const data = await response.json().catch(() => ({}));
      const items = (data && data.items) || [];
      reminderList.replaceChildren(...items.map(reminderItem));
      if (reminderCount) reminderCount.textContent = String(items.length);
      if (reminderEmpty) reminderEmpty.hidden = items.length > 0;
    } catch (error) {
      if (reminderEmpty) {
        reminderEmpty.hidden = false;
        reminderEmpty.textContent = "待办读取失败，刷新页面试试";
      }
    }
  }

  async function ask(question) {
    if (running || !question) return;
    running = true;
    sendButton.disabled = true;
    reset();
    if (questionEcho) {
      questionEcho.textContent = question;
      questionEcho.hidden = false;
    }
    const state = { text: "", running: null };
    try {
      const response = await fetch(`${apiBase}/api/agent/probe`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history: turns.slice(-8) }),
      });
      if (response.status === 503) {
        statusBox.textContent = "AI 能力暂未开启。";
        return;
      }
      if (!response.ok || !response.body) {
        statusBox.textContent = `请求失败（HTTP ${response.status}）。`;
        statusBox.classList.add("error");
        return;
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        pending += decoder.decode(chunk.value, { stream: true });
        let index = pending.indexOf(SEP);
        while (index >= 0) {
          handleBlock(pending.slice(0, index), state);
          pending = pending.slice(index + SEP.length);
          index = pending.indexOf(SEP);
        }
      }
      if (state.text) {
        turns.push({ role: "user", content: question });
        turns.push({ role: "assistant", content: state.text });
        if (turns.length > 8) turns = turns.slice(-8);
      }
    } catch (error) {
      statusBox.textContent = "连接中断，请重试。";
      statusBox.classList.add("error");
    } finally {
      running = false;
      sendButton.disabled = false;
    }
  }

  historyButton.addEventListener("click", toggleHistory);
  ball.addEventListener("click", toggle);
  closeButton.addEventListener("click", close);
  drawer.addEventListener("keydown", (event) => {
    if (event.key === "Escape") close();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question) return;
    input.value = "";
    ask(question);
  });
  drawer.querySelectorAll("[data-agent-chip]").forEach((chip) => {
    chip.addEventListener("click", () => {
      input.value = chip.dataset.agentChip;
      input.focus();
    });
  });

  window.linguangAgent = {
    show() {
      ball.classList.remove("hidden");
    },
    hide() {
      ball.classList.add("hidden");
      if (drawer.classList.contains("open")) close();
    },
  };
}
