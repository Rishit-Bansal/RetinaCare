/**
 * TanStack Query hooks (cache + loading states) over ./client.
 */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import * as api from './client';
import type { CreatePatientInput, CreateScreeningInput, LoginInput, Screening, User } from './types';

export const qk = {
  me: ['me'] as const,
  health: ['health'] as const,
  recent: (limit: number) => ['screenings', 'recent', limit] as const,
  screening: (id: string) => ['screening', id] as const,
  patients: (q: string) => ['patients', q] as const,
  patient: (id: string) => ['patient', id] as const,
  modelCard: ['model-card'] as const,
};

export function useMe() {
  return useQuery({
    queryKey: qk.me,
    queryFn: ({ signal }) => api.getMe(signal),
    staleTime: 5 * 60_000,
  });
}

export function useHealth() {
  return useQuery({
    queryKey: qk.health,
    queryFn: ({ signal }) => api.getHealth(signal),
    staleTime: 60_000,
    retry: false,
  });
}

export function useLogin() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: LoginInput) => api.login(input),
    onSuccess: (user: User) => {
      qc.setQueryData(qk.me, user);
    },
  });
}

export function useLogout() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.logout(),
    onSettled: () => {
      qc.clear();
      qc.setQueryData(qk.me, null);
    },
  });
}

export function useRecentScreenings(limit = 10) {
  return useQuery({
    queryKey: qk.recent(limit),
    queryFn: ({ signal }) => api.listScreenings(limit, signal),
    staleTime: 30_000,
  });
}

export function useScreening(id: string | undefined) {
  return useQuery({
    queryKey: qk.screening(id ?? ''),
    queryFn: ({ signal }) => api.getScreening(id as string, signal),
    enabled: !!id,
    staleTime: 60_000,
  });
}

export function usePatientSearch(query: string) {
  return useQuery({
    queryKey: qk.patients(query.trim()),
    queryFn: ({ signal }) => api.listPatients(query, signal),
    placeholderData: keepPreviousData,
    staleTime: 30_000,
  });
}

export function usePatient(id: string | undefined) {
  return useQuery({
    queryKey: qk.patient(id ?? ''),
    queryFn: ({ signal }) => api.getPatient(id as string, signal),
    enabled: !!id,
    staleTime: 30_000,
  });
}

export function useCreatePatient() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: CreatePatientInput) => api.createPatient(input),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['patients'] }),
  });
}

function storeScreening(qc: ReturnType<typeof useQueryClient>, s: Screening): void {
  qc.setQueryData(qk.screening(s.id), s);
  void qc.invalidateQueries({ queryKey: ['screenings'] });
  if (s.patientId) void qc.invalidateQueries({ queryKey: qk.patient(s.patientId) });
}

export function useCreateScreening() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: CreateScreeningInput) => api.createScreening(input),
    onSuccess: (s) => storeScreening(qc, s),
  });
}

export function useRetake(screeningId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ imageId, file }: { imageId: string; file: File }) => api.retakeImage(screeningId, imageId, file),
    onSuccess: async (s) => {
      if (s) storeScreening(qc, s);
      // Always refetch: the API may return only the new result.
      await qc.invalidateQueries({ queryKey: qk.screening(screeningId) });
    },
  });
}

export function useModelCard() {
  return useQuery({
    queryKey: qk.modelCard,
    queryFn: ({ signal }) => api.getModelCard(signal),
    staleTime: 5 * 60_000,
  });
}
