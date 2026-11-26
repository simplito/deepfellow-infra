import { useSyncExternalStore } from "react";

// "rollback" is a client-side-only label (ServicesList.tsx) - the backend never sends it.
export type InstallStage = "install" | "download" | "rollback";

// What a starting model container is doing (vLLM), sent in the install stage's progress `data`.
export type StartupInfo = {
  elapsedS: number;
  lastLog: string | null;
  phase: string | null;
};

export type InstallProgress = {
  stage: InstallStage;
  value: number;
  startup?: StartupInfo;
};

export function parseStartupInfo(data: unknown): StartupInfo | undefined {
  if (typeof data !== "object" || data === null) return undefined;
  const record = data as Record<string, unknown>;
  const elapsed = record.elapsed_s;
  if (typeof elapsed !== "number" || !Number.isFinite(elapsed))
    return undefined;
  return {
    elapsedS: elapsed,
    lastLog: typeof record.last_log === "string" ? record.last_log : null,
    phase: typeof record.phase === "string" ? record.phase : null,
  };
}

function sameStartup(a: StartupInfo | undefined, b: StartupInfo | undefined) {
  return (
    a?.elapsedS === b?.elapsedS &&
    a?.lastLog === b?.lastLog &&
    a?.phase === b?.phase
  );
}

const STAGE_ORDER: Record<InstallStage, number> = {
  download: 0,
  install: 1,
  rollback: 2,
};

type Snapshot = {
  services: Record<string, InstallProgress | undefined>;
  models: Record<string, InstallProgress | undefined>;
};

let snapshot: Snapshot = {
  services: {},
  models: {},
};

const listeners = new Set<() => void>();

function emit() {
  for (const listener of listeners) listener();
}

export function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getSnapshot(): Snapshot {
  return snapshot;
}

function setSnapshot(next: Snapshot) {
  snapshot = next;
  emit();
}

export function normalizeProgress(
  progress: InstallProgress | undefined,
): InstallProgress | undefined {
  if (!progress) return undefined;
  const value = progress.value;
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  // Value is expected to be 0..1; clamp to avoid UI flicker on bad input.
  const clamped = Math.min(1, Math.max(0, value));
  if (clamped === value) return progress;
  return { ...progress, value: clamped };
}

function shouldIgnoreProgressUpdate(
  prev: InstallProgress | undefined,
  next: InstallProgress | undefined,
): boolean {
  if (!prev || !next) return false;

  // Keep stage monotonic (download -> install). This avoids UI getting stuck
  // when a secondary progress stream reports an earlier stage after we already
  // advanced to a later one.
  const prevStageOrder = STAGE_ORDER[prev.stage] ?? 0;
  const nextStageOrder = STAGE_ORDER[next.stage] ?? 0;
  if (nextStageOrder < prevStageOrder) return true;

  // Within the same stage, never allow the value to decrease. This prevents
  // the visible "jumping" caused by simulation ticks and real SSE events racing
  // each other — whichever source is ahead wins, and lower values are dropped.
  if (nextStageOrder === prevStageOrder && next.value < prev.value) return true;

  return false;
}

function modelKey(serviceId: string, modelId: string) {
  return `${serviceId}::${modelId}`;
}

export function setServiceInstallProgress(
  serviceId: string,
  progress: InstallProgress | undefined,
) {
  const next = normalizeProgress(progress);
  const prev = snapshot.services[serviceId];
  if (shouldIgnoreProgressUpdate(prev, next)) return;
  if (prev?.stage === next?.stage && prev?.value === next?.value) return;
  setSnapshot({
    ...snapshot,
    services: {
      ...snapshot.services,
      [serviceId]: next,
    },
  });
}

export function clearServiceInstallProgress(serviceId: string) {
  const next = { ...snapshot.services };
  delete next[serviceId];
  setSnapshot({
    ...snapshot,
    services: next,
  });
}

export function setModelInstallProgress(
  serviceId: string,
  modelId: string,
  progress: InstallProgress | undefined,
) {
  const key = modelKey(serviceId, modelId);
  const prev = snapshot.models[key];
  const normalized = normalizeProgress(progress);
  // Startup info outlives value-only updates (simulation ticks) within the same stage, until the stage completes.
  const startup =
    normalized && normalized.value >= 1
      ? undefined
      : (normalized?.startup ??
        (prev?.stage === normalized?.stage ? prev?.startup : undefined));
  const next = normalized && startup ? { ...normalized, startup } : normalized;
  if (shouldIgnoreProgressUpdate(prev, next)) {
    // The value may lag behind the simulated one, but the startup info is still news.
    if (prev && next?.startup && prev.stage === next.stage) {
      if (sameStartup(prev.startup, next.startup)) return;
      setSnapshot({
        ...snapshot,
        models: {
          ...snapshot.models,
          [key]: { ...prev, startup: next.startup },
        },
      });
    }
    return;
  }
  if (
    prev?.stage === next?.stage &&
    prev?.value === next?.value &&
    sameStartup(prev?.startup, next?.startup)
  )
    return;
  setSnapshot({
    ...snapshot,
    models: {
      ...snapshot.models,
      [key]: next,
    },
  });
}

export function clearModelInstallProgress(serviceId: string, modelId: string) {
  const key = modelKey(serviceId, modelId);
  const next = { ...snapshot.models };
  delete next[key];
  setSnapshot({
    ...snapshot,
    models: next,
  });
}

export function useInstallProgressSnapshot(): Snapshot {
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}

export function useModelInstallProgress(
  serviceId: string,
  modelId: string,
): InstallProgress | undefined {
  const key = modelKey(serviceId, modelId);
  return useSyncExternalStore(
    subscribe,
    () => getSnapshot().models[key],
    () => getSnapshot().models[key],
  );
}
