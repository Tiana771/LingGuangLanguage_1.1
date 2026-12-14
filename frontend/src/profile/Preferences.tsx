import { useEffect, useRef, useState } from "react";

const fontSizes = [12, 14, 16, 18, 20, 22, 24];
const fontKey = "linguang-app-font-size";
const voiceKey = "linguang-speech-voice-uri";

function read(key: string) {
  try { return localStorage.getItem(key) || ""; } catch { return ""; }
}

function readFontSize() {
  const value = read(fontKey);
  const parsed = ({ small: 12, medium: 14, large: 16 } as Record<string, number>)[value] || Number(value);
  return fontSizes.includes(parsed) ? parsed : 14;
}

export function Preferences({ visible }: { visible: boolean }) {
  const [fontSize, setFontSize] = useState(readFontSize);
  const [voiceUri, setVoiceUri] = useState(() => read(voiceKey));
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [status, setStatus] = useState("");
  const preview = useRef<SpeechSynthesisUtterance>();
  const synth = window.speechSynthesis;
  const supported = Boolean(synth && window.SpeechSynthesisUtterance);

  useEffect(() => {
    if (!supported) return;
    const load = () => setVoices(synth.getVoices().slice().sort((left, right) => Number(!left.lang.toLowerCase().startsWith("zh")) - Number(!right.lang.toLowerCase().startsWith("zh")) || left.lang.localeCompare(right.lang) || left.name.localeCompare(right.name)));
    load();
    synth.addEventListener?.("voiceschanged", load);
    const timer = window.setTimeout(load, 500);
    return () => { window.clearTimeout(timer); synth.removeEventListener?.("voiceschanged", load); };
  }, [supported, synth]);

  useEffect(() => {
    if (visible || !preview.current) return;
    const active = preview.current;
    preview.current = undefined;
    active.onend = active.onerror = null;
    synth.cancel();
    setStatus("");
  }, [visible, synth]);

  const selected = voices.find((voice) => voice.voiceURI === voiceUri) || voices[0];
  return <section className="profile-section" aria-labelledby="settings-title">
    <div className="profile-section-heading"><div><h2 id="settings-title">偏好设置</h2><p>调整系统文字和回复朗读方式。</p></div></div>
    <div className="settings-section"><label className="settings-field" htmlFor="app-font-size"><span>全站字号</span><select id="app-font-size" aria-describedby="font-size-preview" value={fontSize} onChange={(event) => {
      const next = Number(event.currentTarget.value);
      setFontSize(next);
      document.body.style.setProperty("--app-font-scale", String(next / 14));
      try { localStorage.setItem(fontKey, String(next)); } catch { /* Keep the new size for this session. */ }
    }}>{fontSizes.map((size) => <option key={size} value={size}>{size} px</option>)}</select></label><div className="font-size-preview" id="font-size-preview" style={{ fontSize }}>文字显示预览</div></div>
    <div className="settings-section voice-settings-section"><div><h3>语音朗读</h3><p>选择当前设备提供的语音音色。回复只会在你主动点击“朗读”后播放。</p></div>
      <label className="settings-field" htmlFor="speech-voice-select"><span>语音音色</span><select id="speech-voice-select" aria-describedby="speech-voice-status" value={selected?.voiceURI || ""} disabled={!selected} onChange={(event) => {
        const value = event.currentTarget.value;
        setVoiceUri(value);
        window.linguangVoice = value;
        setStatus("");
        try { localStorage.setItem(voiceKey, value); } catch { setStatus("所选音色仅在本次打开期间生效。"); }
      }}>{voices.length ? voices.map((voice) => <option key={voice.voiceURI} value={voice.voiceURI}>{voice.name} ({voice.lang || "未知语言"})</option>) : <option value="">{supported ? "暂无可用音色" : "浏览器不支持语音朗读"}</option>}</select></label>
      <div className="voice-preview-row"><button className="button button-secondary" id="speech-voice-preview" type="button" disabled={!selected} onClick={() => {
        if (!selected) return;
        const utterance = new SpeechSynthesisUtterance("你好，这是一段语音试听。");
        utterance.voice = selected;
        utterance.lang = selected.lang || "zh-CN";
        preview.current = utterance;
        synth.cancel();
        setStatus("正在朗读…");
        const done = (message: string) => { if (preview.current === utterance) { preview.current = undefined; setStatus(message); } };
        utterance.onend = () => done("朗读完成。");
        utterance.onerror = (event) => done(event.error === "canceled" || event.error === "interrupted" ? "朗读已停止。" : "朗读失败，请检查设备音量和语音服务。");
        synth.speak(utterance);
      }}>▶ 试听音色</button><span id="speech-voice-status" className="settings-help" role="status">{status || (selected ? `${voices.length} 个可用音色；音色由当前浏览器和设备提供。` : supported ? "当前设备暂无可用音色。" : "当前浏览器不支持语音朗读。")}</span></div>
    </div>
  </section>;
}
