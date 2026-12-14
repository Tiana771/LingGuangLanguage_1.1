import { RecognitionPanel } from "../recognition/RecognitionPanel";
import { CommunicationPanel } from "../communication/CommunicationPanel";
import { AuthDialog } from "./AuthDialog";

export function AppShell() {
  return (
    <>
      <div className="app-shell recognize-mode">
        <aside className="sidebar">
          <a className="brand" href="./" aria-label="聆光手语首页">
            <img className="brand-mark" src="./assets/linguang-mark.svg" alt="" />
            <span><strong>聆光手语</strong><small>无障碍沟通平台</small></span>
          </a>
          <div className="side-label">工作区</div>
          <nav className="nav-list" aria-label="工作区">
            <button className="nav-item active" data-mode="recognize"><span className="nav-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><rect x="3.5" y="6" width="13" height="12" rx="2"/><path d="m16.5 10 4-2v8l-4-2z"/></svg></span><span>手语识别</span><kbd>01</kbd></button>
            <button className="nav-item" data-mode="learning"><span className="nav-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M4 5.5c3.3-.8 5.9-.3 8 1.4v12c-2.1-1.7-4.7-2.2-8-1.4zM20 5.5c-3.3-.8-5.9-.3-8 1.4v12c2.1-1.7 4.7-2.2 8-1.4z"/><path d="M12 7v12"/></svg></span><span>手语学习</span><kbd>02</kbd></button>
            <button className="nav-item" data-mode="video"><span className="nav-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><rect x="3.5" y="5.5" width="17" height="13" rx="2"/><path d="m10 9 5 3-5 3z"/></svg></span><span>查手语视频</span><kbd>03</kbd></button>
            <button className="nav-item" data-mode="knowledge"><span className="nav-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M4 5.5c3.3-.8 5.9-.3 8 1.4v12c-2.1-1.7-4.7-2.2-8-1.4zM20 5.5c-3.3-.8-5.9-.3-8 1.4v12c2.1-1.7 4.7-2.2 8-1.4z"/><path d="M12 7v12"/></svg></span><span>问手语知识</span><kbd>04</kbd></button>
            <button className="nav-item" data-mode="communication"><span className="nav-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5H5l1.5-3A7.5 7.5 0 1 1 20 11.5Z"/><path d="M8.5 11.5h7"/></svg></span><span>沟通助手</span><kbd>05</kbd></button>
            <button className="nav-item" data-mode="profile"><span className="nav-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3.2"/><path d="M5.5 20a6.5 6.5 0 0 1 13 0"/></svg></span><span>个人中心</span></button>
          </nav>
          <div className="sidebar-bottom">
            <div className="privacy-note"><span className="privacy-dot"></span><span>隐私优先<small>摄像头仅在你允许后开启</small></span></div>
            <div className="version">原型预览 <span>0.1.0</span></div>
          </div>
        </aside>

        <main className="main-content">
          <div className="ambient-willow" aria-hidden="true">
            <img src="./assets/willow-canopy.svg" alt="" draggable={false} />
          </div>
          <header className="topbar">
            <a className="mobile-brand" href="./" aria-label="聆光手语首页"><img className="brand-mark" src="./assets/linguang-mark.svg" alt="" /><strong>聆光手语</strong></a>
            <div className="breadcrumb">工作区 <span>/</span> <strong id="breadcrumb-current">手语识别</strong></div>
            <div className="topbar-tools">
              <button className="account-control" id="account-control" type="button" aria-label="登录或打开个人中心"><span className="account-avatar" id="account-avatar" aria-hidden="true">◉</span><span id="account-name">登录 / 注册</span></button>
            </div>
          </header>
          <div className="mobile-navigation">
            <label className="sr-only" htmlFor="mobile-workspace">切换工作区</label>
            <select id="mobile-workspace">
              <option value="recognize">手语识别</option>
              <option value="learning">手语学习</option>
              <option value="video">查手语视频</option>
              <option value="knowledge">问手语知识</option>
              <option value="communication">沟通助手</option>
              <option value="profile">个人中心</option>
            </select>
          </div>

          <div className="page-wrap">
            <section className="page-heading">
              <div>
                <p className="eyebrow">无障碍沟通工具 <span className="eyebrow-line"></span> <span id="page-eyebrow-detail">限定词表</span></p>
                <h1 id="page-title">手语识别</h1>
                <p className="page-description" id="page-description">在画面中比划，查看系统识别到的手语词汇。</p>
              </div>
            </section>

            <RecognitionPanel />

            <section className="workspace lookup-workspace hidden" id="lookup-panel" aria-label="手语词典"></section>

            <div className="hidden" id="learning-panel"></div>

            <CommunicationPanel />

            <section className="profile-page hidden" id="profile-panel" aria-label="个人中心"></section>

            <footer className="page-footer"><span>聆光手语 · 无障碍沟通平台</span><span>限定词表识别 <i></i> 不构成完整手语翻译</span></footer>
          </div>
        </main>
      </div>
      <AuthDialog />

      <div id="response-display" className="response-display hidden" role="dialog" aria-modal="true" aria-labelledby="response-display-text">
        <button id="response-display-close" className="response-display-close" type="button" aria-label="关闭大字展示">×</button>
        <p id="response-display-text"></p>
      </div>
      <div id="agent-react-root"></div>

      <div id="app-toast" className="app-toast" role="status" aria-live="polite" aria-atomic="true"></div>
    </>
  );
}
