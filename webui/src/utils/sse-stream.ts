/*
DeepFellow Software Framework.
Copyright © 2025 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/

export interface ProgressEvent {
  type: "progress" | "finish";
  stage?: "install" | "download";
  value?: number; // 0.0 to 1.0
  // Extra progress details, e.g. the startup info of a starting vLLM container (see `parseStartupInfo`).
  data?: Record<string, unknown>;
  status?: "ok" | "error";
  // On failure this is a plain error string. On success it's the backend's full
  // result object, dumped as-is (e.g. `{ status, details, requires_oauth }` for an install,
  // `{ added, total }` for a catalog refresh) - callers narrow it for the call that produced it.
  details?: string | Record<string, unknown>;
}

class SSEStream {
  private text = "";

  constructor(private onProgress: (data: ProgressEvent) => void) {}

  consume(chunk: string) {
    this.text += chunk;
    while (true) {
      const index = this.text.indexOf("\n\n");
      if (index === -1) {
        return;
      }

      const event = this.text.substring(0, index);
      this.text = this.text.substring(index + 2);

      if (event.startsWith("data: ")) {
        const data = event.substring(6);
        try {
          const progress: ProgressEvent = JSON.parse(data);
          try {
            this.onProgress(progress);
          } catch (e) {
            console.error("Error during onProgress callback", progress, e);
          }
        } catch (e) {
          console.error("JSON parse error during SSE stream", data, e);
        }
      } else {
        console.log("Unexpected chunk", event);
      }
    }
  }
}

export async function readSSEStream(
  response: Response,
  onProgress: (data: ProgressEvent) => void,
): Promise<void> {
  const reader = response.body?.getReader();
  if (!reader) {
    throw new Error("Response body is not readable");
  }

  const decoder = new TextDecoder();
  const stream = new SSEStream(onProgress);

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (value) {
        const chunk = decoder.decode(value, { stream: true });
        stream.consume(chunk);
      }
      if (done) break;
    }
  } finally {
    reader.releaseLock();
  }
}

export function getStageLabel(stage: string): string {
  switch (stage) {
    case "install":
      return "Installing";
    case "download":
      return "Downloading";
    case "rollback":
      return "Rolling back";
    default:
      return stage;
  }
}

// "compiling, 3:05" - a starting container's phase (if known) and how long it has been starting.
export function formatStartup(startup: {
  elapsedS: number;
  phase: string | null;
}): string {
  const total = Math.max(0, Math.floor(startup.elapsedS));
  const elapsed = `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  return startup.phase
    ? `${startup.phase.replaceAll("_", " ")}, ${elapsed}`
    : elapsed;
}
