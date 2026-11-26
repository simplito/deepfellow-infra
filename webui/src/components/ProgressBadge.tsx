/*
DeepFellow Software Framework.
Copyright © 2025 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/
import { Badge } from "@/components/ui/badge";
import type { InstallStage, StartupInfo } from "@/state/install-progress-store";
import { formatStartup, getStageLabel } from "@/utils/sse-stream";

interface ProgressBadgeProps {
  stage: InstallStage;
  value: number; // 0.0 to 1.0
  variant?: "default" | "secondary";
  simulated?: boolean;
  startup?: StartupInfo;
}

export function ProgressBadge({
  stage,
  value,
  variant = "default",
  startup,
}: ProgressBadgeProps) {
  const percentage = (value * 100).toFixed(1);
  const label = getStageLabel(stage);

  return (
    <Badge variant={variant} title={startup?.lastLog ?? undefined}>
      {label} {percentage}%{startup && ` · ${formatStartup(startup)}`}
    </Badge>
  );
}
