import { useEffect, useRef, useState, type FormEvent } from "react";
import { errorMessage, request } from "../api";
import { Preferences } from "./Preferences";

export interface UserProfile { username: string; displayName?: string; bio?: string; avatar?: string }

async function prepareAvatar(file: File) {
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) throw new Error("请选择 JPEG、PNG 或 WebP 图片。");
  if (file.size > 10 * 1024 * 1024) throw new Error("原始图片不能超过 10 MB。");
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 512 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  try { canvas.getContext("2d")?.drawImage(bitmap, 0, 0, canvas.width, canvas.height); }
  finally { bitmap.close(); }
  let quality = 0.88;
  let encoded = canvas.toDataURL("image/jpeg", quality);
  while (encoded.length > 340_000 && quality > 0.45) {
    quality -= 0.1;
    encoded = canvas.toDataURL("image/jpeg", quality);
  }
  if (encoded.length > 340_000) throw new Error("图片压缩后仍过大，请选择更小的图片。");
  return encoded;
}

export default function Profile({ user, visible, onSaved, onLogout }: {
  user: UserProfile; visible: boolean; onSaved: (user: UserProfile) => void; onLogout: () => Promise<void>;
}) {
  const [displayName, setDisplayName] = useState(user.displayName || user.username);
  const [bio, setBio] = useState(user.bio || "");
  const [avatar, setAvatar] = useState(user.avatar || "");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [profileReady, setProfileReady] = useState(false);
  const [passwordStatus, setPasswordStatus] = useState("");
  const [changingPassword, setChangingPassword] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const upload = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!visible || profileReady) return;
    const controller = new AbortController();
    request<{ profile: UserProfile }>("/api/auth/profile", { signal: controller.signal }).then(({ profile }) => {
      if (controller.signal.aborted) return;
      setDisplayName(profile.displayName || profile.username);
      setBio(profile.bio || "");
      setAvatar(profile.avatar || "");
      onSaved(profile);
      setProfileReady(true);
    }).catch((error) => { if (!controller.signal.aborted) setStatus(errorMessage(error)); });
    return () => controller.abort();
  }, [onSaved, profileReady, visible]);

  async function saveProfile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !profileReady) return;
    setBusy(true);
    setStatus("正在保存…");
    try {
      const { profile } = await request<{ profile: UserProfile }>("/api/auth/profile", { method: "PUT", body: JSON.stringify({ displayName, bio, avatar }) });
      setDisplayName(profile.displayName || profile.username);
      setBio(profile.bio || "");
      setAvatar(profile.avatar || "");
      onSaved(profile);
      setStatus("资料已保存。");
    } catch (error) { setStatus(errorMessage(error)); }
    finally { setBusy(false); }
  }

  async function updatePassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (changingPassword) return;
    const target = event.currentTarget;
    const form = new FormData(target);
    setChangingPassword(true);
    setPasswordStatus("正在更新…");
    try {
      const data = await request<{ message?: string }>("/api/auth/password", {
        method: "POST", body: JSON.stringify({ currentPassword: form.get("currentPassword"), newPassword: form.get("newPassword") }),
      });
      setPasswordStatus(data.message || "密码已更新。");
      target.reset();
    } catch (error) { setPasswordStatus(errorMessage(error)); }
    finally { setChangingPassword(false); }
  }

  return <>
    <section className="profile-section profile-overview" aria-labelledby="profile-page-title">
      <div className="profile-section-heading"><div><h2 id="profile-page-title">个人资料</h2><p>资料和头像保存在当前账号中。</p></div><button className="button button-secondary" id="account-logout" type="button" disabled={leaving} onClick={async () => {
        if (!window.confirm("退出登录？沟通记录仍保存在账号中。")) return;
        setLeaving(true);
        try { await onLogout(); } catch (error) { setStatus(errorMessage(error)); setLeaving(false); }
      }}>退出登录</button></div>
      <div className="profile-editor">
        <div className="avatar-editor"><div className="avatar-preview" id="profile-avatar-preview">{avatar ? <img src={avatar} alt={`${displayName || user.username}头像`} /> : <span aria-hidden="true">{[...(displayName || user.username || "◉")][0]}</span>}</div>
          <input ref={upload} id="profile-avatar-file" className="sr-only" type="file" tabIndex={-1} aria-label="选择头像文件" accept="image/jpeg,image/png,image/webp" disabled={busy || !profileReady} onChange={async (event) => {
            const target = event.currentTarget;
            const file = target.files?.[0];
            target.value = "";
            if (!file || busy) return;
            setBusy(true);
            setStatus("正在处理头像…");
            try { setAvatar(await prepareAvatar(file)); setStatus("头像已准备，点击保存资料后生效。"); }
            catch (error) { setStatus(errorMessage(error)); }
            finally { setBusy(false); }
          }} />
          <button className="button button-secondary" id="profile-avatar-choose" type="button" disabled={busy || !profileReady} onClick={() => upload.current?.click()}>上传头像</button>
          <button className="text-button" id="profile-avatar-remove" type="button" disabled={busy || !profileReady} onClick={() => { setAvatar(""); setStatus("头像已移除，点击保存资料后生效。"); }}>移除头像</button><small>JPEG、PNG 或 WebP，最大 256 KB</small>
        </div>
        <form id="profile-form" className="profile-form" onSubmit={(event) => void saveProfile(event)}>
          <label><span>用户名</span><input id="profile-username" type="text" value={user.username} readOnly aria-describedby="profile-username-help" /><small id="profile-username-help">用于登录，当前不可修改</small></label>
          <label><span>昵称</span><input id="profile-display-name" name="displayName" maxLength={40} required value={displayName} disabled={busy || !profileReady} onChange={(event) => setDisplayName(event.currentTarget.value)} /></label>
          <label><span>个人简介</span><textarea id="profile-bio" name="bio" rows={3} maxLength={240} placeholder="写一句介绍" value={bio} disabled={busy || !profileReady} onChange={(event) => setBio(event.currentTarget.value)} /></label>
          <div className="profile-form-actions"><span id="profile-status" className="settings-help" role="status">{status}</span><button className="button button-primary" type="submit" disabled={busy || !profileReady}>保存资料</button></div>
        </form>
      </div>
    </section>
    <Preferences visible={visible} />
    <section className="profile-section account-settings-section" id="account-settings-section" aria-labelledby="password-title">
      <div className="profile-section-heading"><div><h2 id="password-title">账号安全</h2><p>账号仅使用用户名和密码；当前版本不提供邮箱或手机号找回。</p></div></div>
      <form id="password-change-form" className="password-change-form" onSubmit={(event) => void updatePassword(event)}>
        <label><span>当前密码</span><input name="currentPassword" type="password" autoComplete="current-password" required /></label>
        <label><span>新密码</span><input name="newPassword" type="password" minLength={8} autoComplete="new-password" required /></label>
        <button className="button button-primary" type="submit" disabled={changingPassword}>更新密码</button><span id="password-change-status" className="settings-help" role="status">{passwordStatus}</span>
      </form>
    </section>
  </>;
}
