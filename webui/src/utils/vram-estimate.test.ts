/*
DeepFellow Software Framework.
Copyright © 2026 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/
import { describe, expect, it } from "vitest";
import { formatVramEstimate, vramEstimateTooltip } from "./vram-estimate";

describe("formatVramEstimate", () => {
  it("shows the figure with one decimal for an installed model", () => {
    expect(formatVramEstimate(4.92, true)).toBe("4.9GB");
  });

  it("shows the figure for a model that is not installed", () => {
    expect(formatVramEstimate(1.6, false)).toBe("1.6GB");
  });

  it("shows a dash for an installed model without an estimate", () => {
    expect(formatVramEstimate(null, true)).toBe("—");
    expect(formatVramEstimate(undefined, true)).toBe("—");
  });

  it("shows nothing for a model that is not installed and has no estimate", () => {
    expect(formatVramEstimate(null, false)).toBeNull();
    expect(formatVramEstimate(undefined, false)).toBeNull();
  });

  it("does not round a tiny figure down to zero", () => {
    expect(formatVramEstimate(0.02, false)).toBe("<0.1GB");
    expect(formatVramEstimate(0.06, false)).toBe("0.1GB");
  });

  it("keeps a zero figure as it is", () => {
    expect(formatVramEstimate(0, true)).toBe("0.0GB");
  });
});

describe("vramEstimateTooltip", () => {
  it("says that llama.cpp needs its native context and may be installed with a shorter one", () => {
    const { text } = vramEstimateTooltip("llamacpp", false);
    expect(text).toContain("Memory the model needs at its native context");
    expect(text).toContain(
      "If it does not fit, Infra or the engine may install it with a shorter context.",
    );
    expect(text).toContain("GiB (binary gigabytes)");
  });

  it("does not mention SGLang in the text of llama.cpp", () => {
    expect(vramEstimateTooltip("llamacpp", false).text).not.toContain("SGLang");
  });

  it("calls the CPU figure the working memory of the process", () => {
    const { text } = vramEstimateTooltip("llamacpp", true);
    expect(text).toContain(
      "Working memory of the process at the model's native context",
    );
    expect(text).toContain("shorter context");
  });

  it("does not say that the CUDA context is left out", () => {
    expect(vramEstimateTooltip("llamacpp", false).text).not.toContain("CUDA");
  });

  it("points llama.cpp to the docs", () => {
    expect(vramEstimateTooltip("llamacpp", false).docsUrl).toBe(
      "https://docs.deepfellow.ai/docs/latest/infra-panel#memory-estimate",
    );
  });

  it("says that Ollama is at the context of the instance", () => {
    const { text } = vramEstimateTooltip("ollama", false);
    expect(text).toContain(
      "Memory the model needs at the context of the instance",
    );
    expect(text).toContain("GiB (binary gigabytes)");
    expect(text).not.toContain("shorter context");
    expect(text).not.toContain("CUDA");
  });

  it("calls the CPU figure of Ollama the working memory of the process", () => {
    expect(vramEstimateTooltip("ollama", true).text).toContain(
      "Working memory of the process at the context of the instance",
    );
  });

  it("points Ollama to the docs", () => {
    expect(vramEstimateTooltip("ollama", false).docsUrl).toBe(
      "https://docs.deepfellow.ai/docs/latest/infra-panel#memory-estimate",
    );
  });

  it.each(["vllm", "sglang", "ollama-external", "openai", undefined])(
    "keeps the old text and no link for %s, whose estimate is not from the catalogue facts",
    (serviceType) => {
      expect(vramEstimateTooltip(serviceType, false)).toEqual({
        text: "Estimate based on the model architecture. Values are in GiB (binary gigabytes). Does not account for the CUDA context overhead on the GPU.",
      });
      expect(vramEstimateTooltip(serviceType, true)).toEqual({
        text: "Estimate based on the model architecture. Values are in GiB (binary gigabytes).",
      });
    },
  );
});
