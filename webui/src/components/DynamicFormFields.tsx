/*
DeepFellow Software Framework.
Copyright © 2025 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/
import { GpuAllocationBar } from "@/components/GpuAllocationBar";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { apiClient } from "@/deepfellow/client";
import type { GpuStats, SpecField } from "@/deepfellow/types";
import { getInternetAccessNotice } from "@/utils/container-internet-access";
import { useQuery } from "@tanstack/react-query";
import {
  CheckIcon,
  ChevronsUpDownIcon,
  InfoIcon,
  Loader2Icon,
  RotateCcwIcon,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ListInput } from "./ListInput";
import { MapInput } from "./MapInput";

export interface DynamicFormFieldsProps {
  fields: SpecField[];
  formData: Record<string, unknown>;
  errors: Record<string, string>;
  onChange: (name: string, value: unknown) => void;
  /** Service type; drives the internet access notice and docker tag lookups. */
  serviceId?: string;
  /** Model being edited; passed to docker tag lookups. */
  modelId?: string;
  /** Field names to render read-only (grayed out) - e.g. `id` while editing, since the backend
   * rejects changing it there and only allows a new one via duplicate. */
  disabledFields?: string[];
  /** The raw spec the form was opened with (e.g. an installed model's persisted install options),
   * including keys no rendered field covers - lets a field reflect legacy values it replaced. */
  initialData?: Record<string, unknown>;
}

interface DockerTagsFieldProps {
  field: SpecField;
  value: string;
  onChange: (value: string) => void;
  serviceId: string;
  hardware: string | undefined;
  modelId: string | undefined;
}

function DockerTagsField({
  field,
  value,
  onChange,
  serviceId,
  hardware,
  modelId,
}: DockerTagsFieldProps) {
  const [open, setOpen] = useState(false);
  const [tags, setTags] = useState<string[]>([]);
  const [defaultTag, setDefaultTag] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(false);
  const previousHardware = useRef(hardware);

  useEffect(() => {
    if (previousHardware.current !== hardware) {
      previousHardware.current = hardware;
      onChange("");
    }
  }, [hardware, onChange]);

  const fetchTags = useCallback(async () => {
    setLoading(true);
    setError(false);
    try {
      const result = await apiClient.getDockerTags(
        serviceId,
        hardware,
        field.name,
        modelId,
      );
      setError(result.registry_unavailable);
      setTags(result.tags);
      setDefaultTag(result.default);
    } catch {
      setError(true);
      setTags([]);
    } finally {
      setLoading(false);
    }
  }, [serviceId, hardware, field.name, modelId]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(false);
    void apiClient.getDockerTags(serviceId, hardware, field.name, modelId).then(
      (result) => {
        if (!cancelled) {
          setError(result.registry_unavailable);
          setTags(result.tags);
          setDefaultTag(result.default);
          setLoading(false);
        }
      },
      () => {
        if (!cancelled) {
          setError(true);
          setTags([]);
          setLoading(false);
        }
      },
    );
    return () => {
      cancelled = true;
    };
  }, [serviceId, hardware, field.name, modelId]);

  const busy = loading;

  if (error && tags.length === 0) {
    return (
      <div className="flex gap-2">
        <Input
          id={field.name}
          placeholder={field.placeholder || "e.g. 0.20.4"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
        />
        <button
          type="button"
          onClick={fetchTags}
          disabled={busy}
          className="shrink-0 p-2 rounded-md border border-input bg-background hover:bg-accent hover:text-accent-foreground disabled:opacity-50"
          title="Retry fetching tags"
        >
          {busy ? (
            <Loader2Icon className="size-4 animate-spin" />
          ) : (
            <RotateCcwIcon className="size-4" />
          )}
        </button>
      </div>
    );
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          role="combobox"
          aria-expanded={open}
          aria-controls="version-listbox"
          className="flex h-9 w-full items-center justify-between rounded-md border border-input bg-background px-3 py-2 text-sm shadow-sm ring-offset-background placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
          disabled={busy}
        >
          <span className={value ? "" : "text-muted-foreground"}>
            {loading
              ? "Loading tags…"
              : value ||
                (defaultTag ? `${defaultTag} (current)` : "Select version…")}
          </span>
          {loading ? (
            <Loader2Icon className="ml-2 size-4 shrink-0 animate-spin opacity-50" />
          ) : (
            <ChevronsUpDownIcon className="ml-2 size-4 shrink-0 opacity-50" />
          )}
        </button>
      </PopoverTrigger>
      <PopoverContent className="w-[300px] p-0" align="start">
        <Command>
          <CommandInput placeholder="Search tags…" />
          <CommandList
            id="version-listbox"
            onWheel={(e) => e.nativeEvent.stopPropagation()}
          >
            <CommandEmpty>No tags found.</CommandEmpty>
            <CommandGroup>
              {tags.map((tag) => (
                <CommandItem
                  key={tag}
                  value={tag}
                  onSelect={(selected) => {
                    onChange(selected === value ? "" : selected);
                    setOpen(false);
                  }}
                >
                  {tag}
                  {!value && tag === defaultTag && (
                    <span className="ml-auto text-muted-foreground text-xs">
                      current
                    </span>
                  )}
                  {value === tag && <CheckIcon className="ml-auto size-4" />}
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}

interface GpuPriorityFieldProps {
  value: unknown;
  onChange: (value: number | undefined) => void;
  serviceId: string;
  modelId: string | undefined;
  initialData: Record<string, unknown> | undefined;
}

/** Parses a persisted 0-1 fraction, which may be a string since specs are stored as raw request bodies. */
function parseFraction(raw: unknown): number | undefined {
  if (raw === undefined || raw === null || raw === "") return undefined;
  const parsed = typeof raw === "number" ? raw : Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

/** gparted-style bar plus slider for the `gpu_priority` field: existing installed GPU models render
 * as fixed, read-only segments (resizing them would require restarting an already-running model),
 * and this model's own share is carved out of whatever VRAM is currently free. */
function GpuPriorityField({
  value,
  onChange,
  serviceId,
  modelId,
  initialData,
}: GpuPriorityFieldProps) {
  const modelsQuery = useQuery({
    queryKey: ["admin", "services", serviceId, "models"],
    queryFn: () => apiClient.listAdminServiceModels(serviceId),
  });
  const gpuStatsQuery = useQuery<GpuStats | null>({
    queryKey: ["admin", "settings", "hardware", "gpu-stats"],
    queryFn: () => apiClient.getGpuStats(),
    retry: false,
  });

  const models = modelsQuery.data?.list ?? [];
  const segments = models
    .filter(
      (model) =>
        model.id !== modelId &&
        model.installed &&
        typeof model.vram_estimate_gb === "number",
    )
    .map((model) => ({
      id: model.id,
      label: model.id,
      gb: model.vram_estimate_gb ?? 0,
    }));
  // When editing an installed model, the backend uninstalls it before sizing the reinstall, so its
  // own live usage is about to be freed - don't count it against the free space in the preview.
  const selfGb =
    models.find((model) => model.id === modelId && model.installed)
      ?.vram_estimate_gb ?? 0;
  const priority = parseFraction(value);
  const initialPriority = parseFraction(initialData?.gpu_priority);
  // Left unchanged on an edit, the backend reuses the model's persisted utilization instead of
  // re-deriving it from live free VRAM - so preview its current size, not a recomputed one.
  const fixedGb =
    priority !== undefined && priority === initialPriority && selfGb > 0
      ? selfGb
      : undefined;
  const legacyUtilization = parseFraction(initialData?.gpu_memory_utilization);
  const totalGb = gpuStatsQuery.data?.total_vram_gb ?? 0;
  const usedGb =
    gpuStatsQuery.data != null
      ? Math.max(0, gpuStatsQuery.data.used_vram_gb - selfGb)
      : undefined;

  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
        <span>GPU allocation for this install</span>
        <TooltipProvider>
          <Tooltip>
            <TooltipTrigger asChild>
              <button
                type="button"
                aria-label="About the GPU share"
                className="inline-flex rounded-sm focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
              >
                <InfoIcon className="size-3.5" />
              </button>
            </TooltipTrigger>
            <TooltipContent className="max-w-xs">
              The share is a percentage of the VRAM that is free when the model
              starts, so other models&apos; values never need recomputing.
              Already-running models keep their current allocation. At 100%, the
              model takes all currently-free VRAM (minus a safety margin), the
              same as the default. Left unset, the model&apos;s default GPU
              share is used
              {legacyUtilization !== undefined
                ? ", or here its legacy fixed value"
                : ""}
              .
            </TooltipContent>
          </Tooltip>
        </TooltipProvider>
      </div>
      <GpuAllocationBar
        segments={segments}
        totalGb={totalGb}
        usedGb={usedGb}
        newModel={{
          label: modelId ?? "New model",
          priority,
          fixedGb,
          legacyUtilization,
          onPriorityChange: onChange,
        }}
      />
      {!gpuStatsQuery.isLoading && totalGb <= 0 && (
        <p className="text-xs text-muted-foreground">
          No GPU VRAM info available - the share will be applied to the
          backend's default GPU share.
        </p>
      )}
    </div>
  );
}

export function DynamicFormFields({
  fields,
  formData,
  errors,
  onChange,
  serviceId,
  modelId,
  disabledFields,
  initialData,
}: DynamicFormFieldsProps) {
  const visibleFields = useMemo(
    () =>
      fields.filter((field) => {
        if (!field.display) return true;
        const [name, value] = field.display.split("=");
        return name && value ? formData[name] === value : true;
      }),
    [fields, formData],
  );

  return (
    <>
      {visibleFields.map((field) => {
        const isDisabled = disabledFields?.includes(field.name) ?? false;
        return (
          <div
            key={field.name}
            className="grid gap-2"
            data-field-name={field.name}
          >
            <Label htmlFor={field.name}>
              {field.description}
              {field.required && (
                <span className="text-destructive text-sm ml-1">*</span>
              )}
              {!field.required && (
                <span className="text-muted-foreground text-sm ml-1">
                  (optional)
                </span>
              )}
            </Label>
            {field.type === "docker-tags" && serviceId ? (
              <DockerTagsField
                field={field}
                value={(formData[field.name] as string | undefined) ?? ""}
                onChange={(v) => onChange(field.name, v)}
                serviceId={serviceId}
                hardware={
                  field.depends_on
                    ? (formData[field.depends_on] as string | undefined)
                    : undefined
                }
                modelId={modelId}
              />
            ) : field.type === "gpu-priority" && serviceId ? (
              <GpuPriorityField
                value={formData[field.name]}
                onChange={(v) => onChange(field.name, v)}
                serviceId={serviceId}
                modelId={modelId}
                initialData={initialData}
              />
            ) : field.type === "bool" ? (
              <div className="flex items-center space-x-2">
                <Checkbox
                  id={field.name}
                  checked={formData[field.name] === true}
                  onCheckedChange={(checked) =>
                    onChange(field.name, checked === true)
                  }
                />
                {(() => {
                  const notice = getInternetAccessNotice(
                    field.name,
                    formData[field.name],
                    serviceId,
                  );
                  return notice ? (
                    <span
                      className={
                        notice.tone === "warning"
                          ? "text-sm text-amber-600"
                          : "text-sm text-muted-foreground"
                      }
                      data-testid="internet-access-notice"
                    >
                      {notice.text}
                    </span>
                  ) : null;
                })()}
              </div>
            ) : field.type === "oneof" ? (
              <Select
                value={
                  (formData[field.name] as string | undefined) ||
                  (field.default as string | undefined) ||
                  "__none__"
                }
                onValueChange={(value) =>
                  onChange(field.name, value === "__none__" ? "" : value)
                }
              >
                <SelectTrigger id={field.name} className="w-full">
                  <SelectValue placeholder="Select an option" />
                </SelectTrigger>
                <SelectContent>
                  {!field.values?.length && (
                    <SelectItem value="__none__">
                      <span className="text-muted-foreground">None</span>
                    </SelectItem>
                  )}
                  {field.values
                    ?.filter(
                      (val) =>
                        (typeof val === "string" ? val : val.value) !== "",
                    )
                    .map((val) => (
                      <SelectItem
                        key={typeof val === "string" ? val : val.value}
                        value={typeof val === "string" ? val : val.value}
                      >
                        {typeof val === "string" ? val : val.label}
                      </SelectItem>
                    ))}
                </SelectContent>
              </Select>
            ) : field.type === "list" ? (
              <ListInput
                value={(formData[field.name] as string[] | undefined) ?? []}
                onChange={(value) => onChange(field.name, value)}
                placeholder={field.placeholder}
              />
            ) : field.type === "map" ? (
              <MapInput
                value={
                  (formData[field.name] as
                    | Record<string, string>
                    | undefined) ?? {}
                }
                onChange={(value) => onChange(field.name, value)}
                placeholder={field.placeholder}
              />
            ) : field.type === "textarea" ? (
              <Textarea
                id={field.name}
                placeholder={field.placeholder || ""}
                required={field.required}
                value={(formData[field.name] as string | undefined) ?? ""}
                onChange={(e) => onChange(field.name, e.target.value)}
                aria-invalid={!!errors[field.name]}
              />
            ) : (
              <Input
                id={field.name}
                type={field.type}
                placeholder={field.placeholder || ""}
                required={field.required}
                disabled={isDisabled}
                value={
                  (formData[field.name] as string | number | undefined) ?? ""
                }
                onChange={(e) => {
                  const value =
                    field.type === "number"
                      ? e.target.valueAsNumber
                      : e.target.value;
                  onChange(field.name, value);
                }}
                aria-invalid={!!errors[field.name]}
              />
            )}
            {errors[field.name] && (
              <div className="text-sm text-destructive">
                {errors[field.name]}
              </div>
            )}
          </div>
        );
      })}
    </>
  );
}

export function initFormData(fields: SpecField[]): Record<string, unknown> {
  const initial: Record<string, unknown> = {};
  for (const field of fields) {
    if (field.type === "bool") {
      initial[field.name] = field.default === true || field.default === "true";
    } else if (field.type === "list") {
      if (typeof field.default === "string" && field.default.startsWith("[")) {
        try {
          initial[field.name] = JSON.parse(field.default) ?? [];
        } catch {
          initial[field.name] = [];
        }
      } else {
        initial[field.name] = Array.isArray(field.default) ? field.default : [];
      }
    } else if (field.type === "map") {
      if (typeof field.default === "string" && field.default.startsWith("{")) {
        try {
          initial[field.name] = JSON.parse(field.default) ?? {};
        } catch {
          initial[field.name] = {};
        }
      } else {
        initial[field.name] = field.default ?? {};
      }
    } else if (field.type === "oneof") {
      const firstVal = field.values?.[0];
      const firstValue = firstVal
        ? typeof firstVal === "string"
          ? firstVal
          : firstVal.value
        : undefined;
      initial[field.name] =
        field.default !== undefined && field.default !== null
          ? field.default
          : (firstValue ?? "");
    } else if (field.default !== undefined && field.default !== null) {
      initial[field.name] = field.default;
    }
  }
  return initial;
}

/**
 * A bool field saved through the API or CLI may hold a string ("true"/"false"); read it as the
 * boolean it means, so the form does not show it unchecked and then send `false` back.
 */
function normalizeBoolValue(field: SpecField, value: unknown): unknown {
  if (field.type !== "bool" || typeof value !== "string") return value;
  const text = value.trim().toLowerCase();
  if (["true", "1", "yes", "on"].includes(text)) return true;
  if (["false", "0", "no", "off"].includes(text)) return false;
  return value;
}

export function mergeInitialData(
  fields: SpecField[],
  initialData: Record<string, unknown> | undefined,
): Record<string, unknown> {
  const defaults = initFormData(fields);
  if (!initialData) return defaults;
  const merged = { ...defaults };
  for (const field of fields) {
    if (field.name in initialData) {
      merged[field.name] = normalizeBoolValue(field, initialData[field.name]);
    }
  }
  return merged;
}

/** Minimal reference to another existing model, used to flag id/prefix collisions client-side. */
export interface ExistingModelRef {
  id: string;
  // What the model is actually reachable on (live prefix when installed, else its declared
  // default) - not its declared `default_prefix`, which can diverge once installed.
  effective_prefix?: string | null;
}

/**
 * Narrow `existingModels` to the set a submission should actually be checked against: while
 * plain-editing (not duplicating), the model's own id must not flag itself as a collision with
 * itself; while duplicating, it must - a duplicate is a new, independent model that has to differ
 * from its own source too.
 */
export function filterExistingModelsForCollisionCheck(
  existingModels: ExistingModelRef[],
  originalId: unknown,
  duplicateMode: boolean,
): ExistingModelRef[] {
  return duplicateMode
    ? existingModels
    : existingModels.filter((m) => m.id !== originalId);
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) || Array.isArray(b)) {
    return (
      Array.isArray(a) &&
      Array.isArray(b) &&
      a.length === b.length &&
      a.every((v, i) => deepEqual(v, b[i]))
    );
  }
  if (a && b && typeof a === "object" && typeof b === "object") {
    const aRecord = a as Record<string, unknown>;
    const bRecord = b as Record<string, unknown>;
    const aKeys = Object.keys(aRecord);
    const bKeys = Object.keys(bRecord);
    return (
      aKeys.length === bKeys.length &&
      aKeys.every((k) => deepEqual(aRecord[k], bRecord[k]))
    );
  }
  return false;
}

/** Whether `formData` actually differs from `initialData` - used to skip a no-op edit submission
 * (and its otherwise-pointless uninstall/reinstall cycle) when nothing was actually changed. */
export function hasFormDataChanged(
  formData: Record<string, unknown>,
  initialData: Record<string, unknown>,
): boolean {
  return !deepEqual(formData, initialData);
}

/** "default_prefix" (the full add/duplicate model definition) and "prefix" (install-time options,
 * e.g. the Install dialog or a catalog model's Edit Settings) are two different field names for the
 * same underlying endpoint prefix - either can appear in a given field set, never both at once. */
export function getPrefixFieldName(
  fields: SpecField[],
): "default_prefix" | "prefix" | null {
  if (fields.some((f) => f.name === "default_prefix")) return "default_prefix";
  if (fields.some((f) => f.name === "prefix")) return "prefix";
  return null;
}

export function validateFields(
  fields: SpecField[],
  formData: Record<string, unknown>,
  existingModels: ExistingModelRef[] = [],
): Record<string, string> {
  const errors: Record<string, string> = {};
  for (const field of fields) {
    if (field.type === "map" && field.required_keys?.length) {
      const map =
        formData[field.name] && typeof formData[field.name] === "object"
          ? (formData[field.name] as Record<string, unknown>)
          : {};
      const missing = field.required_keys.filter((key) => {
        const v = map[key];
        return v === null || v === undefined || String(v).trim() === "";
      });
      if (missing.length > 0) {
        errors[field.name] = `Required: ${missing.join(", ")}`;
        continue;
      }
    }
    if (!field.required) continue;
    const value = formData[field.name];
    switch (field.type) {
      case "oneof":
        if (typeof value !== "string" || !value.trim())
          errors[field.name] = "This field is required.";
        break;
      case "list": {
        const list = Array.isArray(value) ? value : [];
        if (list.filter((v) => typeof v === "string" && v.trim()).length === 0)
          errors[field.name] = "Please add at least one item.";
        break;
      }
      case "map": {
        const map =
          value && typeof value === "object"
            ? (value as Record<string, unknown>)
            : {};
        if (Object.keys(map).filter((k) => k.trim()).length === 0)
          errors[field.name] = "Please add at least one pair.";
        break;
      }
      case "number":
        if (typeof value !== "number" || Number.isNaN(value))
          errors[field.name] = "This field is required.";
        break;
      case "bool":
        break;
      default:
        if (
          value === null ||
          value === undefined ||
          String(value).trim() === ""
        )
          errors[field.name] = "This field is required.";
    }
  }

  if (fields.some((f) => f.name === "id")) {
    const idValue = typeof formData.id === "string" ? formData.id.trim() : "";
    const collision = idValue
      ? existingModels.find((m) => m.id === idValue)
      : undefined;
    if (collision) errors.id = "This id is already in use.";
  }
  const prefixFieldName = getPrefixFieldName(fields);
  if (prefixFieldName) {
    const prefixValue =
      typeof formData[prefixFieldName] === "string"
        ? (formData[prefixFieldName] as string).trim()
        : "";
    const collision = prefixValue
      ? existingModels.find((m) => m.effective_prefix === prefixValue)
      : undefined;
    if (collision)
      errors[prefixFieldName] =
        `This prefix is already used by "${collision.id}".`;
  }

  return errors;
}
