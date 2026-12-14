import type { Root } from "react-dom/client";
import type { UserProfile } from "./profile/Profile";

let agentRoot: Root | null = null;
let learningRoot: Root | null = null;
let dictionaryRoot: Root | null = null;
let profileRoot: Root | null = null;
let learningRefresh = 0;
let latestAgentVisibility = false;

export async function mountApp(element: HTMLElement): Promise<void> {
  const [{ createRoot }, { flushSync }, { AppShell }] = await Promise.all([
    import("react-dom/client"), import("react-dom"), import("./shell/AppShell"),
  ]);
  const root = createRoot(element);
  flushSync(() => root.render(<AppShell />));
}

export async function setAgentPanelVisible(visible: boolean, apiBase: string): Promise<void> {
  latestAgentVisibility = visible;
  if (!visible && !agentRoot) return;

  const element = document.querySelector("#agent-react-root");
  if (!element) return;
  const [{ createRoot }, { default: AgentPanel }] = await Promise.all([
    import("react-dom/client"),
    import("./agent/AgentPanel"),
  ]);
  agentRoot ??= createRoot(element);
  agentRoot.render(<AgentPanel apiBase={apiBase} visible={latestAgentVisibility} />);
}

export async function mountLearning(): Promise<void> {
  const element = document.querySelector("#learning-panel");
  if (!element) return;
  const [{ createRoot }, { default: LearningWorkspace }] = await Promise.all([
    import("react-dom/client"),
    import("./learning/LearningWorkspace"),
  ]);
  learningRoot ??= createRoot(element);
  learningRoot.render(<LearningWorkspace refresh={++learningRefresh} />);
}

export async function mountDictionary(mode: () => string, apiBase: string): Promise<void> {
  const element = document.querySelector("#lookup-panel");
  if (!element) return;
  const [{ createRoot }, { DictionaryVideo }, { DictionaryKnowledge }] = await Promise.all([
    import("react-dom/client"),
    import("./dictionary/DictionaryVideo"),
    import("./dictionary/DictionaryKnowledge"),
  ]);
  dictionaryRoot ??= createRoot(element);
  dictionaryRoot.render(<>
    <DictionaryKnowledge apiBase={apiBase} visible={mode() === "knowledge"} />
    <DictionaryVideo apiBase={apiBase} visible={mode() === "video"} onKnowledge={() => window.linguangNavigate?.("knowledge")} />
  </>);
}

export async function mountProfile(visible: () => boolean, user: UserProfile, onSaved: (user: UserProfile) => void, onLogout: () => Promise<void>): Promise<void> {
  const element = document.querySelector("#profile-panel");
  if (!element) return;
  const [{ createRoot }, { default: Profile }] = await Promise.all([
    import("react-dom/client"), import("./profile/Profile"),
  ]);
  profileRoot ??= createRoot(element);
  profileRoot.render(<Profile user={user} visible={visible()} onSaved={onSaved} onLogout={onLogout} />);
}
