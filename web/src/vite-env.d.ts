/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "true" in `--mode mock` builds: the MSW mock layer answers /api in the browser. */
  readonly VITE_MOCK_API?: string;
  /** API base path (default "/api"). */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
