export function AuthDialog() {
  return (
    <div id="auth-dialog" className="auth-dialog hidden" role="dialog" aria-modal="true" aria-labelledby="auth-title">
      <div className="auth-dialog-panel">
        <div className="auth-dialog-heading"><div><h2 id="auth-title">登录沟通助手</h2><p id="auth-description">登录后安全保存你的沟通记录。</p></div><button id="auth-close" className="text-button" type="button" aria-label="关闭登录窗口">关闭</button></div>
        <div className="auth-tabs" role="group" aria-label="账号操作"><button type="button" data-auth-mode="login" className="active">登录</button><button type="button" data-auth-mode="register">注册</button></div>
        <form id="auth-form">
          <label><span>用户名</span><input name="username" minLength={3} maxLength={32} autoComplete="username" required /></label>
          <label><span>密码</span><input name="password" type="password" minLength={8} maxLength={256} autoComplete="current-password" required /></label>
          <p id="auth-status" className="auth-status" role="status" aria-live="polite"></p>
          <button className="button button-primary" id="auth-submit" type="submit">登录</button>
        </form>
        <p className="auth-footnote">不收集手机号或邮箱；忘记密码暂不支持自助找回。</p>
      </div>
    </div>
  );
}
