export {};

declare global {
  interface Window {
    LINGUANG_CSRF_TOKEN?: string;
    linguangRequest?: (path: string, options?: RequestInit) => Promise<unknown>;
    linguangPractice?: {
      open: (entry: LearningEntry) => void;
      supports: (title: string) => boolean;
    };
    linguangToast?: (message: string) => void;
    linguangAuth?: { requireLogin: (destination?: string) => boolean };
    linguangNavigate?: (mode: string) => void;
    linguangVoice?: string;
  }

  interface LearningEntry {
    id: string;
    title: string;
    text?: string;
    images?: string[];
    book?: number | string;
    page?: number | string;
    anchor?: string;
    isNew?: boolean;
    todayRepeat?: boolean;
    masterySuccesses?: number;
    masteryRequired?: number;
    favoritedAt?: string;
  }
}
