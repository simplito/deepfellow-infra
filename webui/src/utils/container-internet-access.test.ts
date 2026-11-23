import { initFormData, mergeInitialData } from "@/components/DynamicFormFields";
import type { SpecField } from "@/deepfellow/types";
/*
DeepFellow Software Framework.
Copyright © 2026 Simplito sp. z o.o.

This file is part of the DeepFellow Software Framework (https://deepfellow.ai).
This software is Licensed under the DeepFellow Free License.

See the License for the specific language governing permissions and
limitations under the License.
*/
import { describe, expect, it } from "vitest";
import {
  CONTAINER_INTERNET_ACCESS_FIELD,
  getInternetAccessNotice,
} from "./container-internet-access";

describe("getInternetAccessNotice", () => {
  it("ignores other fields", () => {
    expect(getInternetAccessNotice("hardware", false)).toBeNull();
  });

  it("describes internet access being on", () => {
    expect(
      getInternetAccessNotice(CONTAINER_INTERNET_ACCESS_FIELD, true)?.tone,
    ).toBe("info");
  });

  it("warns that an isolated container only talks to Infra", () => {
    const notice = getInternetAccessNotice(
      CONTAINER_INTERNET_ACCESS_FIELD,
      false,
    );
    expect(notice?.tone).toBe("warning");
    expect(notice?.text).toContain("DeepFellow Infra downloads");
  });

  it.each([
    ["custom", "fetches data itself"],
    ["mcp", "web search"],
    ["finetune", "rejected"],
  ])("explains what isolation means for %s", (service, text) => {
    expect(
      getInternetAccessNotice(CONTAINER_INTERNET_ACCESS_FIELD, false, service)
        ?.text,
    ).toContain(text);
  });
});

describe("container_internet_access form default", () => {
  const field = (def: string): SpecField => ({
    name: CONTAINER_INTERNET_ACCESS_FIELD,
    description: "Allow the container to reach the internet.",
    type: "bool",
    required: false,
    default: def,
  });

  it("starts off when the service defaults to off", () => {
    expect(
      initFormData([field("false")])[CONTAINER_INTERNET_ACCESS_FIELD],
    ).toBe(false);
  });

  it("starts on when the server presets it on", () => {
    expect(initFormData([field("true")])[CONTAINER_INTERNET_ACCESS_FIELD]).toBe(
      true,
    );
  });
});

describe("container_internet_access saved value", () => {
  const field: SpecField = {
    name: CONTAINER_INTERNET_ACCESS_FIELD,
    description: "Allow the container to reach the internet.",
    type: "bool",
    required: false,
    default: "false",
  };

  it.each([
    ["true", true],
    ["false", false],
    [true, true],
    [false, false],
  ])("reads the saved value %j as %j", (saved, expected) => {
    expect(
      mergeInitialData([field], { [CONTAINER_INTERNET_ACCESS_FIELD]: saved })[
        CONTAINER_INTERNET_ACCESS_FIELD
      ],
    ).toBe(expected);
  });
});

describe("getInternetAccessNotice for a non-default instance", () => {
  it("uses the service type's text when serviceId carries an instance suffix", () => {
    const notice = getInternetAccessNotice(
      CONTAINER_INTERNET_ACCESS_FIELD,
      false,
      "mcp|my-instance",
    );
    expect(notice?.text).toContain("MCP servers");
  });
});

describe("getInternetAccessNotice when the switch is on", () => {
  it("does not suggest turning it off for finetune", () => {
    const notice = getInternetAccessNotice(
      CONTAINER_INTERNET_ACCESS_FIELD,
      true,
      "finetune",
    );
    expect(notice?.text).not.toContain("Turn this off");
    expect(notice?.text).toContain("cannot be isolated");
  });

  it("suggests turning it off for other services", () => {
    const notice = getInternetAccessNotice(
      CONTAINER_INTERNET_ACCESS_FIELD,
      true,
      "ollama",
    );
    expect(notice?.text).toContain("Turn this off");
  });
});
