/*
DeepFellow Software Framework.
Copyright © 2025 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/
import { describe, expect, it } from "vitest";
import { formatStartup } from "./sse-stream";

describe("formatStartup", () => {
  it("shows the phase and minutes:seconds", () => {
    expect(
      formatStartup({ elapsedS: 185, phase: "capturing_cuda_graphs" }),
    ).toBe("capturing cuda graphs, 3:05");
  });

  it("shows only the time without a phase", () => {
    expect(formatStartup({ elapsedS: 9, phase: null })).toBe("0:09");
  });

  it("goes past an hour in minutes", () => {
    expect(formatStartup({ elapsedS: 3725, phase: null })).toBe("62:05");
  });
});
