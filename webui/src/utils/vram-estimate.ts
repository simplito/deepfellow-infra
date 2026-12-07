/*
DeepFellow Software Framework.
Copyright © 2026 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/

const ESTIMATE_DOCS_URL =
  "https://docs.deepfellow.ai/docs/latest/infra-panel#memory-estimate";

const GIB_NOTE = "Values are in GiB (binary gigabytes).";

interface FactBasedEstimate {
  /** The context the figure is for, as it reads after "at" on a GPU and on a CPU. */
  gpuContext: string;
  cpuContext: string;
  /** What happens when the model does not fit; omitted when the service has nothing to add (Ollama has no shorter context). */
  ifItDoesNotFit?: string;
}

/**
 * Services whose estimate comes from the model facts stored in the catalogue,
 * the one the docs describe. The figure of every other service is still the old
 * one and keeps the old tooltip: a service joins this table in the change that
 * moves its figure to the facts.
 */
const FACT_BASED_ESTIMATES: Record<string, FactBasedEstimate> = {
  llamacpp: {
    gpuContext: "its native context",
    cpuContext: "the model's native context",
    ifItDoesNotFit:
      "If it does not fit, Infra or the engine may install it with a shorter context.",
  },
  // Ollama starts a model at the context of the instance whatever the model offers, so it has no shorter one to fall back to.
  ollama: {
    gpuContext: "the context of the instance",
    cpuContext: "the context of the instance",
  },
};

/**
 * Text for the VRAM (est.) cell of a model row. An installed model without an
 * estimate shows a dash; a model that is not installed shows nothing then,
 * because the estimate comes from facts stored in the catalogue and a custom
 * model or an architecture that was not validated has none.
 */
export function formatVramEstimate(
  gb: number | null | undefined,
  installed: boolean,
): string | null {
  if (typeof gb !== "number") return installed ? "—" : null;
  if (gb > 0 && gb < 0.05) return "<0.1GB";
  return `${gb.toFixed(1)}GB`;
}

export interface VramEstimateTooltip {
  text: string;
  /** Page with the details; absent for a service whose estimate the docs do not describe. */
  docsUrl?: string;
}

/**
 * Tooltip of the VRAM (est.) / RAM (est.) column header. The figure means
 * something different per service, so the wording follows the service type.
 */
export function vramEstimateTooltip(
  serviceType: string | undefined,
  cpuOnly: boolean,
): VramEstimateTooltip {
  const estimate = FACT_BASED_ESTIMATES[serviceType ?? ""];
  if (!estimate) {
    const cudaNote = cpuOnly
      ? ""
      : " Does not account for the CUDA context overhead on the GPU.";
    return {
      text: `Estimate based on the model architecture. ${GIB_NOTE}${cudaNote}`,
    };
  }
  const subject = cpuOnly
    ? "Working memory of the process"
    : "Memory the model needs";
  const context = cpuOnly ? estimate.cpuContext : estimate.gpuContext;
  const ifItDoesNotFit = estimate.ifItDoesNotFit
    ? ` ${estimate.ifItDoesNotFit}`
    : "";
  return {
    text: `${subject} at ${context} right after it is loaded (weights, KV cache and engine buffers).${ifItDoesNotFit} ${GIB_NOTE}`,
    docsUrl: ESTIMATE_DOCS_URL,
  };
}
