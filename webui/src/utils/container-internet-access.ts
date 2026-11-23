/*
DeepFellow Software Framework.
Copyright © 2026 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/

export const CONTAINER_INTERNET_ACCESS_FIELD = "container_internet_access";

const NEEDS_SUBNET =
  "Needs DF_DOCKER_SUBNET, otherwise the install is rejected.";

const ISOLATED_TEXT_BY_SERVICE: Record<string, string> = {
  custom: `The container is isolated from the internet. DeepFellow Infra downloads nothing for custom images, so an image that fetches data itself stops working. ${NEEDS_SUBNET}`,
  mcp: `The container is isolated from the internet. MCP servers that need it (e.g. web search) stop working. ${NEEDS_SUBNET}`,
  finetune:
    "Finetune downloads base models itself, so turning this off is rejected.",
};

const ISOLATED_TEXT_DEFAULT = `The container is isolated from the internet. DeepFellow Infra downloads its models where the service supports it. ${NEEDS_SUBNET}`;

/**
 * Explains what the container internet access switch does in its current position
 * (and for the given service type), or returns null for any other field.
 */
export function getInternetAccessNotice(
  fieldName: string,
  value: unknown,
  serviceId?: string,
): { tone: "info" | "warning"; text: string } | null {
  if (fieldName !== CONTAINER_INTERNET_ACCESS_FIELD) {
    return null;
  }
  const serviceType = (serviceId ?? "").split("|")[0];
  if (value === true) {
    if (serviceType === "finetune") {
      return {
        tone: "info",
        text: "The container can reach the internet. Finetune downloads base models itself, so it cannot be isolated.",
      };
    }
    return {
      tone: "info",
      text: `The container can reach the internet. Turn this off to isolate it. ${NEEDS_SUBNET}`,
    };
  }
  return {
    tone: "warning",
    text: ISOLATED_TEXT_BY_SERVICE[serviceType] ?? ISOLATED_TEXT_DEFAULT,
  };
}
