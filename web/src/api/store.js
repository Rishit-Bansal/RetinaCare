/**
 * A tiny data cache with two hooks, `useQuery` and `useMutation` (replaces a full data-fetching library).
 *
 * - Every query has a string key ("me", "screening/s-1", ...). Components that use the same key share one cached
 *   result and one in-flight request.
 * - A cached result is reused while it is younger than `staleTime`; after that the next component that mounts with
 *   that key fetches it again.
 * - `invalidate(key or "prefix/")` marks matching results as old and refetches the ones that are on screen now.
 * - `onError` sees every failed query and mutation (the app uses it to sign out on a 401).
 * - Failed requests are retried `retries` times (default 2), except 4xx replies, which will not change on retry.
 */
import { createContext, createElement, useCallback, useContext, useEffect, useRef, useState, useSyncExternalStore } from 'react';

const EMPTY = Object.freeze({ status: 'idle', data: undefined, hasData: false, error: null, updatedAt: 0 });

function isClientError(error) {
  return typeof error?.status === 'number' && error.status >= 400 && error.status < 500;
}

export function createQueryStore({ onError, retries = 2, retryDelayMs = 800 } = {}) {
  const entries = new Map(); // key -> { status, data, hasData, error, updatedAt }
  const inflight = new Map(); // key -> Promise
  const fetchers = new Map(); // key -> last fetcher used for that key
  const observers = new Map(); // key -> number of mounted components using it
  const listeners = new Set();

  const emit = () => listeners.forEach((l) => l());
  const get = (key) => entries.get(key) ?? EMPTY;
  const patch = (key, values) => {
    entries.set(key, { ...get(key), ...values });
    emit();
  };

  const store = {
    get,
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },

    reportError(error) {
      onError?.(error, store);
    },

    /** Fetch `key` (deduplicated: callers share an in-flight request). Resolves to the data; never rejects. */
    fetch(key, fetcher = fetchers.get(key)) {
      if (!fetcher) return Promise.resolve(undefined);
      fetchers.set(key, fetcher);
      if (inflight.has(key)) return inflight.get(key);
      patch(key, { status: 'loading', error: null });
      const run = async () => {
        for (let attempt = 0; ; attempt += 1) {
          try {
            return await fetcher();
          } catch (error) {
            if (attempt >= retries || isClientError(error)) throw error;
            await new Promise((resolve) => setTimeout(resolve, retryDelayMs * (attempt + 1)));
          }
        }
      };
      const promise = run()
        .then((data) => {
          if (inflight.get(key) === promise) patch(key, { status: 'success', data, hasData: true, error: null, updatedAt: Date.now() });
          return data;
        })
        .catch((error) => {
          if (inflight.get(key) === promise) patch(key, { status: 'error', error, updatedAt: Date.now() });
          store.reportError(error);
          return undefined;
        })
        .finally(() => {
          if (inflight.get(key) === promise) inflight.delete(key);
        });
      inflight.set(key, promise);
      return promise;
    },

    /** A component starts using `key`: fetch unless a fresh result is cached. Returns the clean-up function. */
    observe(key, fetcher, staleTime) {
      observers.set(key, (observers.get(key) ?? 0) + 1);
      fetchers.set(key, fetcher);
      const entry = get(key);
      const fresh = entry.status === 'success' && Date.now() - entry.updatedAt < staleTime;
      if (!fresh && !inflight.has(key)) store.fetch(key, fetcher);
      return () => observers.set(key, (observers.get(key) ?? 1) - 1);
    },

    /** Put data in the cache directly (e.g. the signed-in user after login). */
    setData(key, data) {
      inflight.delete(key);
      patch(key, { status: 'success', data, hasData: true, error: null, updatedAt: Date.now() });
    },

    /**
     * Mark results as old and refetch those that are on screen. `target` ending in "/" is a prefix
     * ("screenings/" = every screening list); otherwise it is one exact key ("screening/s-1").
     */
    invalidate(target) {
      const matches = (key) => (target.endsWith('/') ? key.startsWith(target) : key === target);
      const jobs = [];
      for (const key of [...entries.keys()]) {
        if (!matches(key)) continue;
        entries.set(key, { ...get(key), updatedAt: 0 });
        inflight.delete(key);
        if ((observers.get(key) ?? 0) > 0) jobs.push(store.fetch(key));
      }
      emit();
      return Promise.all(jobs);
    },

    /** Forget cached results (all of them, or those whose key passes `test`). */
    remove(test = () => true) {
      for (const key of [...entries.keys()]) {
        if (!test(key)) continue;
        entries.delete(key);
        inflight.delete(key);
      }
      emit();
    },
  };
  return store;
}

const StoreContext = createContext(null);

export function QueryStoreProvider({ store, children }) {
  return createElement(StoreContext.Provider, { value: store }, children);
}

export function useQueryStore() {
  const store = useContext(StoreContext);
  if (!store) throw new Error('useQueryStore must be used inside <QueryStoreProvider>');
  return store;
}

/**
 * Read `key` from the cache, fetching it with `fetcher` when needed.
 * Returns `{ data, error, isPending, isError, refetch }`: `isPending` until the first result arrives,
 * `isError` when the last request failed. With `keepPrevious`, the last result stays visible while a new key loads.
 */
export function useQuery(key, fetcher, { enabled = true, staleTime = 30_000, keepPrevious = false } = {}) {
  const store = useQueryStore();
  const activeKey = enabled ? key : null;
  const entry = useSyncExternalStore(store.subscribe, () => (activeKey ? store.get(activeKey) : EMPTY));
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const previous = useRef(undefined);
  if (entry.hasData) previous.current = entry.data;

  useEffect(() => {
    if (!activeKey) return undefined;
    return store.observe(activeKey, () => fetcherRef.current(), staleTime);
  }, [store, activeKey, staleTime]);

  const refetch = useCallback(() => (activeKey ? store.fetch(activeKey, () => fetcherRef.current()) : Promise.resolve()), [store, activeKey]);
  const hasData = entry.hasData || (keepPrevious && previous.current !== undefined);
  const isError = entry.status === 'error';
  return {
    data: entry.hasData ? entry.data : keepPrevious ? previous.current : undefined,
    error: entry.error,
    isPending: !hasData && !isError,
    isError,
    refetch,
  };
}

/**
 * Run a write request. `mutate(vars, { onSuccess, onError, onSettled })` fires and forgets; `mutateAsync(vars)`
 * returns a promise. `onSuccess(data, vars, store)` / `onSettled(store)` given to the hook run first (cache updates).
 */
export function useMutation(fn, { onSuccess, onSettled } = {}) {
  const store = useQueryStore();
  const [state, setState] = useState({ status: 'idle', error: null, data: undefined });
  const latest = useRef({ fn, onSuccess, onSettled });
  latest.current = { fn, onSuccess, onSettled };

  const mutateAsync = useCallback(
    async (vars, callbacks = {}) => {
      setState({ status: 'pending', error: null, data: undefined });
      let data;
      try {
        data = await latest.current.fn(vars);
      } catch (error) {
        store.reportError(error);
        latest.current.onSettled?.(store);
        setState({ status: 'error', error, data: undefined });
        callbacks.onError?.(error);
        callbacks.onSettled?.();
        throw error;
      }
      await latest.current.onSuccess?.(data, vars, store);
      latest.current.onSettled?.(store);
      setState({ status: 'success', error: null, data });
      callbacks.onSuccess?.(data);
      callbacks.onSettled?.();
      return data;
    },
    [store],
  );

  const mutate = useCallback((vars, callbacks) => void mutateAsync(vars, callbacks).catch(() => undefined), [mutateAsync]);

  return {
    mutate,
    mutateAsync,
    data: state.data,
    error: state.error,
    isPending: state.status === 'pending',
    isError: state.status === 'error',
  };
}
