/**
 * Data hooks used by the screens (cache + loading states over ./client, built on ./store).
 */
import * as api from './client';
import { useMutation, useQuery } from './store';

/** Cache keys. `invalidate('screenings/')` refreshes every screening list; `invalidate(keys.patient(id))` one baby. */
export const keys = {
  me: 'me',
  health: 'health',
  recent: (limit) => `screenings/recent/${limit}`,
  screening: (id) => `screening/${id}`,
  patients: (q) => `patients/${q}`,
  patient: (id) => `patient/${id}`,
  modelCard: 'model-card',
};

const MINUTE = 60_000;

/** Store option: a 401 from any request means the session ended, so the app returns to sign in. */
export function signOutOnUnauthorized(error, store) {
  if (api.isApiError(error) && error.status === 401) store.setData(keys.me, null);
}

export function useMe() {
  return useQuery(keys.me, () => api.getMe(), { staleTime: 5 * MINUTE });
}

export function useHealth() {
  return useQuery(keys.health, () => api.getHealth(), { staleTime: MINUTE });
}

export function useLogin() {
  return useMutation((input) => api.login(input), {
    onSuccess: (user, _input, store) => store.setData(keys.me, user),
  });
}

export function useRegister() {
  return useMutation((input) => api.register(input), {
    onSuccess: (user, _input, store) => store.setData(keys.me, user),
  });
}

export function useLogout() {
  return useMutation(() => api.logout(), {
    onSettled: (store) => {
      // Drop every cached record of the previous user (the health check is not user data).
      store.remove((key) => key !== keys.health);
      store.setData(keys.me, null);
    },
  });
}

export function useRecentScreenings(limit = 10) {
  return useQuery(keys.recent(limit), () => api.listScreenings(limit), { staleTime: 30_000 });
}

export function useScreening(id) {
  return useQuery(keys.screening(id ?? ''), () => api.getScreening(id), { enabled: !!id, staleTime: MINUTE });
}

export function usePatientSearch(query) {
  const q = query.trim();
  return useQuery(keys.patients(q), () => api.listPatients(q), { staleTime: 30_000, keepPrevious: true });
}

export function usePatient(id) {
  return useQuery(keys.patient(id ?? ''), () => api.getPatient(id), { enabled: !!id, staleTime: 30_000 });
}

export function useCreatePatient() {
  return useMutation((input) => api.createPatient(input), {
    onSuccess: (_patient, _input, store) => {
      void store.invalidate('patients/');
    },
  });
}

function storeScreening(store, s) {
  store.setData(keys.screening(s.id), s);
  void store.invalidate('screenings/');
  if (s.patientId) void store.invalidate(keys.patient(s.patientId));
}

export function useCreateScreening() {
  return useMutation((input) => api.createScreening(input), {
    onSuccess: (s, _input, store) => storeScreening(store, s),
  });
}

export function useRetake(screeningId) {
  return useMutation(({ imageId, file }) => api.retakeImage(screeningId, imageId, file), {
    onSuccess: async (s, _vars, store) => {
      if (s) storeScreening(store, s);
      // Always refetch: the API may return only the new result.
      await store.invalidate(keys.screening(screeningId));
    },
  });
}

export function useModelCard() {
  return useQuery(keys.modelCard, () => api.getModelCard(), { staleTime: 5 * MINUTE });
}
