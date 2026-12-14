export function RecognitionPanel() {
  return (
    <section className="workspace" id="recognize-panel">
      <div className="camera-column">
        <div className="camera-frame" id="camera-frame">
          <video id="camera-video" autoPlay playsInline muted></video>
          <canvas id="hand-overlay" aria-hidden="true"></canvas>
          <div className="camera-placeholder" id="camera-placeholder">
            <div className="camera-symbol"><span></span></div>
            <strong id="camera-title">摄像头尚未开启</strong>
            <p id="camera-copy">面对摄像头比划，系统会尝试识别词汇。</p>
            <button className="button button-primary" id="camera-start"><span className="button-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><rect x="3.5" y="6" width="13" height="12" rx="2"/><path d="m16.5 10 4-2v8l-4-2z"/></svg></span> 开启摄像头</button>
          </div>
          <div className="camera-top-label"><span className="live-dot"></span><span id="camera-state">预览未启动</span></div>
          <div className="camera-corner camera-corner-tl"></div><div className="camera-corner camera-corner-tr"></div>
          <div className="camera-corner camera-corner-bl"></div><div className="camera-corner camera-corner-br"></div>
        </div>
        <div className="camera-foot">
          <button className="text-button" id="camera-stop" disabled>关闭摄像头</button>
        </div>
      </div>
      <div className="result-column">
        <div className="section-kicker">识别结果 <span className="kicker-rule"></span></div>
        <div className="model-status">
          <div className="status-icon">!</div>
          <div><strong id="model-status-title">正在检查识别功能</strong></div>
        </div>
        <div className="result-empty">
          <div className="waveform" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
            <strong id="recognition-result">准备好后开始比划</strong>
            <p id="recognition-note">把手放进画面，系统会帮你识别词语。</p>
        </div>
        <section className="recognition-history" aria-labelledby="history-title">
          <div className="history-heading">
            <div className="section-kicker" id="history-title">本轮识别记录 <span className="kicker-rule"></span></div>
            <div className="history-actions">
              <button className="text-button" id="history-undo" type="button" disabled>撤销上一个</button>
              <button className="text-button" id="history-clear" type="button" disabled>清空</button>
            </div>
          </div>
          <p className="history-caption">仅记录稳定识别的词语，不自动翻译成完整句子。</p>
          <ol id="recognition-history-list" className="history-list" aria-live="polite">
            <li className="history-empty">本轮还没有识别结果</li>
          </ol>
        </section>
        <section className="sign-guidance" aria-labelledby="guidance-title">
          <div className="section-kicker" id="guidance-title">动作提示 <span className="kicker-rule"></span></div>
          <ul>
            <li>按当前词语需要的手势完成动作，不要求所有词都使用双手。</li>
            <li>动作自然、完整，稍慢一些并保持在画面内。</li>
            <li>保证光线充足，避免手部被遮挡或快速出框。</li>
          </ul>
        </section>
        <div className="pipeline">
          <div className="section-kicker">识别流程 <span className="kicker-rule"></span></div>
          <div className="pipeline-row"><span className="step-number" aria-hidden="true">1</span><span className="pipeline-label">摄像头与双手关键点</span><b className="step-state" id="pipeline-hands">等待开启</b></div>
          <div className="pipeline-row"><span className="step-number" aria-hidden="true">2</span><span className="pipeline-label">60 帧时序缓存与模型推理</span><b className="step-state" id="pipeline-inference">等待开启</b></div>
          <div className="pipeline-row"><span className="step-number" aria-hidden="true">3</span><span className="pipeline-label">置信度判断与文字播报</span><b className="step-state" id="pipeline-result">等待结果</b></div>
        </div>
      </div>
    </section>
  );
}
