export function request<T>(path: string, options?: RequestInit): Promise<T> {
  if (!window.linguangRequest) return Promise.reject(new Error("登录状态暂不可用，请重新登录。"));
  return window.linguangRequest(path, options) as Promise<T>;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "服务暂不可用，请稍后重试。";
}
