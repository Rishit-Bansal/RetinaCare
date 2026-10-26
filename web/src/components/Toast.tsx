import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from 'react';
import * as RadixToast from '@radix-ui/react-toast';
import { CheckCircle2, X } from 'lucide-react';

interface ToastItem {
  id: number;
  title: string;
  description?: string;
}

interface ToastContextValue {
  notify: (title: string, description?: string) => void;
}

const ToastContext = createContext<ToastContextValue>({ notify: () => undefined });

/** Small confirmation toasts ("Photo replaced and checked again"). Announced politely to screen readers. */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);

  const notify = useCallback((title: string, description?: string) => {
    setItems((prev) => [...prev.slice(-2), { id: Date.now() + Math.random(), title, description }]);
  }, []);

  const value = useMemo(() => ({ notify }), [notify]);

  return (
    <ToastContext.Provider value={value}>
      <RadixToast.Provider swipeDirection="down" duration={5000}>
        {children}
        {items.map((t) => (
          <RadixToast.Root
            key={t.id}
            className="card flex items-start gap-3 p-4 shadow-lift"
            onOpenChange={(open) => {
              if (!open) setItems((prev) => prev.filter((x) => x.id !== t.id));
            }}
          >
            <CheckCircle2 aria-hidden="true" className="mt-0.5 h-5 w-5 shrink-0 text-ok" strokeWidth={2.5} />
            <div className="flex-1">
              <RadixToast.Title className="font-semibold text-ink">{t.title}</RadixToast.Title>
              {t.description && (
                <RadixToast.Description className="mt-1 text-sm text-muted">{t.description}</RadixToast.Description>
              )}
            </div>
            <RadixToast.Close
              aria-label="Dismiss"
              className="-m-2 inline-flex min-h-[2.75rem] min-w-[2.75rem] items-center justify-center rounded-lg text-muted hover:bg-surface-2"
            >
              <X aria-hidden="true" className="h-5 w-5" />
            </RadixToast.Close>
          </RadixToast.Root>
        ))}
        <RadixToast.Viewport className="fixed bottom-24 left-1/2 z-50 flex w-[min(28rem,calc(100vw-2rem))] -translate-x-1/2 flex-col gap-2 outline-none md:bottom-6" />
      </RadixToast.Provider>
    </ToastContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useToast(): ToastContextValue {
  return useContext(ToastContext);
}
