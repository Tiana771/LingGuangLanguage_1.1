export function CommunicationPanel() {
  return (
    <section className="workspace communication-workspace hidden" id="communication-panel" aria-label="沟通助手">
      <aside className="communication-records">
        <div className="communication-records-head">
          <div>
            <div className="section-kicker">沟通记录 <span className="kicker-rule"></span></div>
            <p id="record-count" className="record-count">正在读取云端记录</p>
          </div>
          <div className="communication-record-commands">
            <button className="icon-command" id="history-assistant-open" type="button" aria-label="问我的记录" title="问我的记录">⌕</button>
            <button className="icon-command" id="communication-new" type="button" aria-label="新建沟通" title="新建沟通">+</button>
          </div>
        </div>
        <label className="sr-only" htmlFor="record-search">搜索沟通记录</label>
        <input id="record-search" className="record-search" type="search" placeholder="搜索记录内容" autoComplete="off" />
        <ol id="communication-record-list" className="communication-record-list" aria-label="账号沟通记录"></ol>
        <section className="reminder-block" id="reminder-block" aria-label="待办">
          <div className="reminder-head">
            <span className="section-kicker">待办 <span className="kicker-rule"></span></span>
            <span className="reminder-count" id="reminder-count"></span>
          </div>
          <div id="reminder-react-root"></div>
        </section>
        <div className="record-storage-note">沟通记录保存在你的账号中，不保存原始录音。<button className="text-button" id="communication-clear-all" type="button">清空全部记录</button></div>
      </aside>

      <section className="communication-detail" aria-label="当前沟通内容">
        <div id="communication-empty" className="communication-empty">
          <div className="communication-empty-mark" aria-hidden="true">▤</div>
          <strong>开始一段沟通</strong>
          <p>开启麦克风后，对方说的话会逐步显示为字幕。</p>
          <button className="button button-primary" id="communication-start-empty" type="button">开始收听</button>
        </div>
        <div className="communication-record-layout hidden" id="communication-record-layout">
        <article id="communication-record-detail" className="communication-record-detail">
          <header className="communication-detail-head">
            <div>
              <label className="sr-only" htmlFor="communication-title">记录标题</label>
              <input id="communication-title" className="communication-title" type="text" maxLength={80} aria-label="记录标题" />
              <p id="communication-timestamp" className="communication-timestamp"></p>
            </div>
            <div className="detail-head-actions">
              <button className="text-button" id="communication-delete" type="button">删除记录</button>
            </div>
          </header>
          <div className="listening-toolbar">
            <span id="speech-status" className="speech-status" role="status" aria-live="polite">麦克风未开启</span>
            <div className="listening-actions">
              <button className="button button-secondary" id="communication-add-block" type="button" title="新增语音框">＋ 新增语音框</button>
              <button className="button button-primary" id="communication-start" type="button">开始收听</button>
              <button className="button button-secondary hidden" id="communication-pause" type="button">暂停</button>
              <button className="button button-secondary hidden" id="communication-resume" type="button">继续</button>
              <button className="text-button hidden" id="communication-stop" type="button">结束收听</button>
            </div>
          </div>
            <p className="speech-disclosure">Edge 的语音识别可能通过浏览器语音服务处理音频。系统不保存原始录音；字幕保存在你的账号中。</p>
          <p id="transcript-speech-status" className="transcript-speech-status" role="status" aria-live="polite"></p>
          <div id="communication-transcript" className="communication-transcript" aria-live="polite"></div>
          <div id="speech-interim" className="speech-interim hidden" aria-live="polite"></div>
          <div className="ai-actions">
            <p id="ai-selection-status" aria-live="polite">先在字幕中选择要处理的文字；所选内容会发送给 DeepSeek。</p>
            <div className="ai-action-buttons">
              <button className="button button-secondary" id="communication-summarize" type="button">总结重点</button>
              <button className="button button-secondary" id="communication-reply" type="button">生成回复建议</button>
              <button className="button button-stop hidden" id="communication-cancel-ai" type="button">停止生成</button>
            </div>
          </div>
          <section id="summary-output" className="ai-output hidden" aria-labelledby="summary-heading">
            <div className="ai-output-heading">
              <strong id="summary-heading">沟通重点</strong>
              <div className="reply-actions"><span id="summary-state" className="ai-output-state"></span><button className="text-button" id="summary-save-to-block" type="button" disabled>存入语音框</button></div>
            </div>
            <label className="sr-only" htmlFor="summary-text">沟通重点，可编辑</label>
            <textarea id="summary-text" rows={4} placeholder="AI 总结将显示在这里"></textarea>
          </section>
          <section id="reply-output" className="ai-output hidden" aria-labelledby="reply-heading">
            <div className="ai-output-heading">
              <strong id="reply-heading">建议回复</strong>
              <div className="reply-actions"><span id="reply-state" className="ai-output-state"></span><button className="text-button" id="reply-save-to-block" type="button" disabled>存入语音框</button><button className="text-button" id="reply-copy" type="button">复制</button></div>
            </div>
            <label className="sr-only" htmlFor="reply-text">建议回复，可编辑</label>
            <textarea id="reply-text" rows={3} placeholder="AI 回复建议将显示在这里"></textarea>
            <div className="speech-output-controls" role="group" aria-label="回复语音朗读控制">
              <button className="button button-secondary" id="reply-speak" type="button" title="朗读当前回复">▶ 朗读</button>
              <button className="button button-secondary" id="reply-speech-pause" type="button" disabled>暂停</button>
              <button className="button button-secondary" id="reply-speech-resume" type="button" disabled>继续</button>
              <button className="text-button" id="reply-speech-stop" type="button" disabled>停止</button>
              <span id="reply-speech-status" className="ai-output-state" role="status" aria-live="polite"></span>
            </div>
            <p className="reply-note">确认并修改后，可把屏幕给对方查看。</p>
          </section>
          <section className="direct-reply-panel" aria-labelledby="direct-reply-title">
            <div className="ai-output-heading"><strong id="direct-reply-title">直接回应</strong><span className="ai-output-state">可直接输入，不必生成 AI 建议</span></div>
            <label className="sr-only" htmlFor="direct-reply-text">输入要展示或朗读的回应</label>
            <textarea id="direct-reply-text" rows={3} placeholder="输入你想让对方看到或听到的话"></textarea>
            <div className="quick-phrases" role="group" aria-label="常用短语">
              <button type="button" data-quick-phrase="请说慢一点">请说慢一点</button>
              <button type="button" data-quick-phrase="请再说一遍">请再说一遍</button>
              <button type="button" data-quick-phrase="请把重点写下来">请把重点写下来</button>
              <button type="button" data-quick-phrase="谢谢，我明白了">谢谢，我明白了</button>
            </div>
            <div className="direct-reply-actions">
              <button className="button button-secondary" id="direct-reply-display" type="button">大字展示</button>
              <button className="button button-secondary" id="direct-reply-speak" type="button">▶ 朗读</button>
              <span id="direct-reply-status" className="ai-output-state" role="status" aria-live="polite"></span>
            </div>
          </section>
          <section id="history-assistant-panel" className="history-assistant hidden" aria-labelledby="history-assistant-title">
            <div className="history-assistant-heading">
              <div><h2 id="history-assistant-title">问我的沟通记录</h2><p>仅检索当前账号保存的沟通记录；回答附带原文来源。</p></div>
              <button className="text-button" id="history-assistant-close" type="button">返回沟通</button>
            </div>
            <form id="history-assistant-form" className="history-assistant-form">
              <label className="sr-only" htmlFor="history-assistant-question">查找或询问历史沟通记录</label>
              <input id="history-assistant-question" maxLength={500} placeholder="例如：上次约图书馆是什么时候？" autoComplete="off" />
              <button className="button button-primary" id="history-assistant-submit" type="submit">查找</button>
            </form>
            <p className="history-assistant-disclosure">仅查找当前账号保存的沟通记录，并展示相关原文。</p>
            <div id="history-assistant-status" className="history-assistant-status" role="status" aria-live="polite"></div>
            <div id="history-assistant-answer" className="history-assistant-answer hidden"></div>
            <ol id="history-assistant-sources" className="history-assistant-sources"></ol>
            <ol id="history-assistant-chat-list" className="history-assistant-chat-list" aria-label="历史问答"></ol>
          </section>
        </article>
        <aside className="transcript-navigation" aria-label="转写片段导航">
          <ol id="transcript-map" className="transcript-map"></ol>
        </aside>
        </div>
      </section>
    </section>
  );
}
