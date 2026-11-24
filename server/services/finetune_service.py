# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Finetune service.

Owns one `deepfellow-finetune` Docker container per instance (an LLM LoRA fine-tuning framework
with an OpenAI-compatible fine-tuning job queue and adapter registry). The container itself is
created directly by `_install_instance`.

The base models a fine-tuning job can start from are the service's installable models, and Infra
downloads them (like for vLLM or rerank) into a HuggingFace cache the container reads with
`HF_HUB_OFFLINE=1`, so jobs don't depend on the container's internet access (off by default, see the
`container_internet_access` install option). A job names its base model by its
HuggingFace id, so a model is installed under that id, and a job for a model that isn't installed
fails in the container instead of silently downloading it. There is no built-in catalog: base
models are added as custom models.

The HuggingFace base-model cache and the adapters directory are shared by all instances, so every
instance lists (and can delete) adapters trained by any other one, and a base model downloaded for
one instance is reused by the others. Uploaded training files, configs and the job database are
per instance.
"""

import asyncio
import functools
import json
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import aiohttp
from fastapi import Depends, HTTPException, Request
from fastapi import Path as ApiPath
from pydantic import BaseModel, Field

from server.applicationcontext import get_base_url
from server.core.dependencies import get_services_manager
from server.docker import DockerOptions
from server.endpointregistry import ProxyOptions, RegistrationId, RegistrationOptions, read_body_with_limit
from server.models.api import ModelProps
from server.models.models import (
    CustomModelField,
    CustomModelId,
    CustomModelSpecification,
    InstallModelIn,
    InstallModelOut,
    ListModelsFilters,
    ListModelsOut,
    ModelInfo,
    RetrieveModelOut,
    UninstallModelIn,
)
from server.models.services import (
    InstallServiceIn,
    InstallServiceOut,
    InstallServiceProgress,
    ServiceField,
    ServiceOptions,
    ServiceSize,
    ServiceSpecification,
    UninstallServiceIn,
)
from server.serviceprovider import ServiceRawConfig
from server.services.base2_service import (
    Base2Service,
    ContainerInternetAccess,
    CustomModel,
    Instance,
    InstanceConfig,
    ModelConfig,
    ServiceConfig,
    container_internet_access_field,
)
from server.services_manager import ServicesManager
from server.utils.core import (
    PromiseWithProgress,
    Stream,
    StreamChunk,
    StreamChunkProgress,
    Utils,
    convert_size_to_bytes,
    try_parse_pydantic,
)
from server.utils.exceptions import LOADING_RETRY_AFTER_SECONDS, OpenAIHTTPException, still_loading_error
from server.utils.loading import Progress
from server.utils.logger import logger
from server.utils.model_downloader import track_download_progress
from server.utils.size_fetcher import fetch_huggingface_model_size

_FINETUNE_MODEL_ID = "deepfellow-finetune"
_JOBS_PATH = "v1/fine_tuning/jobs"
# Jobs in any other status (queued, running, validating files, paused, ...) may still read their base model from the cache
_FINISHED_JOB_STATUSES = ("succeeded", "failed", "cancelled")
_JOBS_PAGE_SIZE = 100  # the most the container returns per page
_JOBS_CHECK_TIMEOUT_SECONDS = 20
_HUB_MODEL_DIR_PREFIX = "models--"
_WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# The single-file weights transformers loads; other `.bin`/`.safetensors` files (`training_args.bin`,
# `adapter_model.safetensors`, `optimizer.bin`) aren't the model's weights
_SINGLE_FILE_WEIGHTS = ("model.safetensors", "pytorch_model.bin")
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
# A job is a small JSON document; the cap only bounds what the proxy buffers to look into one
_JOB_MAX_BODY_BYTES = 1024 * 1024
_FINETUNE_IMAGE = f"hub.simplito.com/deepfellow/{_FINETUNE_MODEL_ID}:0.0.20"


class FinetuneOptions(BaseModel):
    hardware: str | bool | None = None
    container_internet_access: ContainerInternetAccess = True
    prefix: Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")] = _FINETUNE_MODEL_ID
    proxy_timeout_seconds: Annotated[int, Field(gt=0)] | None = None


class FinetuneModel(BaseModel):
    """A base model a fine-tuning job can start from, named by its HuggingFace id."""

    size: str
    custom: CustomModelId | None = None


# Each segment starts with an alphanumeric, so neither `.` nor `..` nor `-x` passes; ASCII only, as the Hub's ids are
_HF_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)?")


def _check_hf_model_id(model_id: str) -> None:
    if not _HF_MODEL_ID.fullmatch(model_id) or "--" in model_id or ".." in model_id:
        raise HTTPException(400, "Model id must be a Hugging Face id like `owner/name`.")


class FinetuneCustomModel(BaseModel):
    id: str
    size: str | None = None


@dataclass
class ModelInstalledInfo:
    id: str
    options: InstallModelIn

    def get_info(self) -> ModelInfo:
        """Get info. A base model isn't served by an endpoint, so it has no registration."""
        return ModelInfo(spec=self.options.spec, registration_id="")


@dataclass
class InstalledInfo:
    docker: DockerOptions
    models: dict[str, ModelInstalledInfo]
    options: InstallServiceIn
    parsed_options: FinetuneOptions
    container_host: str
    container_port: int
    docker_exposed_port: int
    registration_id: RegistrationId
    base_url: str


@dataclass
class DownloadedInfo:
    model_path: str


class FinetuneAdapterOut(BaseModel):
    """A single fine-tuned LoRA adapter, as reported by df-finetune's OpenAI-compatible model listing."""

    id: str
    object: str = "model"
    created: int
    owned_by: str = "deepfellow"
    base_model: str
    formats: list[str]
    lora: dict[str, Any] | None = None
    gguf: dict[str, Any] | None = None


class FinetuneAdapterListOut(BaseModel):
    object: str = "list"
    data: list[FinetuneAdapterOut]


class _Job(BaseModel):
    """The part of a df-finetune job (`GET /v1/fine_tuning/jobs`) the purge of a base model looks at."""

    id: str
    model: str
    # None if the container doesn't report it: such a job counts as active, so the download it may need is kept
    status: str | None = None

    @property
    def is_active(self) -> bool:
        return self.status is None or self.status not in _FINISHED_JOB_STATUSES


class _JobListPage(BaseModel):
    data: list[_Job]
    has_more: bool = False


def _describe_request_error(exc: BaseException) -> str:
    """Describe a failed request to a container for a log line.

    Never `repr(exc)`: an aiohttp response error's repr includes the request headers, which carry the
    adapter-registry secret.
    """
    if isinstance(exc, aiohttp.ClientResponseError):
        return f"HTTP {exc.status}: {exc.message}"
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


class FinetuneServiceConfig(ServiceConfig):
    # Instances that still have to adopt the base models their container downloaded itself, before Infra did. None in a
    # config written before that, in which every instance has to.
    base_models_to_adopt: list[str] | None = None


class FinetuneService(Base2Service[InstalledInfo, DownloadedInfo]):
    _installing: set[tuple[str, str]]
    # Base models whose download a purge is deleting, so an install meanwhile can't mark them installed with no files
    _purging: set[str]
    _base_models_to_adopt: set[str]
    # Infra downloads the base models and the container runs with HF_HUB_OFFLINE=1, so it needs no internet access
    _container_internet_access_default = False
    # Registration id the next `_install_instance` re-registers the instance under. Set from the persisted
    # config on load, and by `_uninstall_instance` so update and its rollback (which bypass `install_instance`)
    # keep the id. A user install on a free instance drops it, so a fresh install gets a new id; one on a busy instance leaves it.
    _pinned_registration_ids: dict[str, RegistrationId]
    _pins_registration_ids = True

    def _after_init(self) -> None:
        self._installing = set()
        self._purging = set()
        self._base_models_to_adopt = set()
        self._pinned_registration_ids = {}
        self.load_default_models("default")

    async def install_instance(
        self,
        instance: str,
        options: InstallServiceIn,
        instance_config: InstanceConfig | None = None,
        save: bool = True,
        run_after_install: bool = True,
    ) -> PromiseWithProgress[InstallServiceOut, StreamChunk]:
        """Install the instance, re-registering it under the registration id persisted in `instance_config`.

        Without one (a user install), drops any pin left by an earlier uninstall, so the instance gets a new id.
        A busy (installed or installing) instance is rejected by the base without touching the pin.
        """
        # Let the base reject a busy instance before touching the pin - an in-flight update relies on it
        info = self.instances_info.get(instance)
        if info and (info.installed or info.installing):
            return await super().install_instance(instance, options, instance_config, save=save, run_after_install=run_after_install)
        pinned = instance_config.registration_id if instance_config else None
        if pinned:
            self._pinned_registration_ids[instance] = pinned
        else:
            self._pinned_registration_ids.pop(instance, None)
        try:
            return await super().install_instance(instance, options, instance_config, save=save, run_after_install=run_after_install)
        except BaseException:
            self._pinned_registration_ids.pop(instance, None)
            raise

    def load_default_models(self, instance: str) -> None:
        """Start an instance with no models: base models are only ever added as custom models."""
        self.models[instance] = {}

    async def load_service(self, config: ServiceRawConfig) -> None:
        """Load service using the config, dropping the obsolete `deepfellow-finetune` model entry.

        The container is created directly by `_install_instance`. A `services.json` written before
        that (when installing still went through a separate per-model step) may still list the
        `deepfellow-finetune` model; without dropping it here, `load_model` would treat it as a real
        failure and raise a permanent "failed to load" warning on every future startup instead of
        just quietly being obsolete.
        """
        instances = config.get("instances")
        if isinstance(instances, dict):
            for instance in instances.values():
                if isinstance(instance, dict) and isinstance(instance.get("models"), list):
                    instance["models"] = [
                        m for m in instance["models"] if not (isinstance(m, dict) and m.get("model_id") == _FINETUNE_MODEL_ID)
                    ]
        to_adopt = config.get("base_models_to_adopt")
        if isinstance(to_adopt, list):
            self._base_models_to_adopt = {name for name in to_adopt if isinstance(name, str)}
        elif to_adopt is None and isinstance(instances, dict):
            # Written before Infra downloaded the base models: every installed instance adopts what its container downloaded,
            # once; one without options isn't loaded, so it would stay marked and adopt on a much later fresh install
            self._base_models_to_adopt = {
                name for name, data in instances.items() if isinstance(name, str) and isinstance(data, dict) and data.get("options")
            }
        before = set(self._base_models_to_adopt)
        await super().load_service(config)
        if self._base_models_to_adopt != before:
            await self._save_adopted_base_models(before - self._base_models_to_adopt)

    async def _save_adopted_base_models(self, instances: set[str]) -> None:
        """Persist the adopted models and that they were adopted, so a later start doesn't adopt again.

        The service did load fine, so a failed save must not surface as "Service failed to load": each instance gets a
        warning instead, as the adoption is only kept in memory until the next successful save.
        """
        try:
            await self._save()
        except Exception as exc:
            logger.exception(f"{self.get_type()} failed to save the adopted base models into persisted config")
            for instance in sorted(instances):
                try:
                    await self.service_provider.add_warning(
                        self.get_type(),
                        f"The base models adopted by instance '{instance}' could not be saved to services.json: {exc}. "
                        "Until the next successful save, a restart adopts them again.",
                        instance=instance,
                    )
                except Exception:
                    logger.exception(f"{self.get_id(instance)} failed to record the warning about the unsaved adopted base models")

    def service_config(self, instances_config: dict[str, InstanceConfig]) -> ServiceConfig:
        """Generate service config, with the instances that still have to adopt their cached base models."""
        return FinetuneServiceConfig(
            **dict(super().service_config(instances_config)), base_models_to_adopt=sorted(self._base_models_to_adopt)
        )

    def get_type(self) -> str:
        """Return the service id."""
        return "finetune"

    def get_description(self) -> str:
        """Return the service description."""
        return "LLM LoRA fine-tuning framework with an OpenAI-compatible fine-tuning job queue."

    def get_size(self) -> ServiceSize:
        """Return the service size."""
        return "8.56GB"

    def get_spec(self) -> ServiceSpecification:
        """Return the service specification."""
        fields = self.add_hardware_field_to_spec()
        fields.extend(
            [
                ServiceField(
                    type="text",
                    name="prefix",
                    description="Endpoint prefix",
                    required=True,
                    placeholder=_FINETUNE_MODEL_ID,
                    default=_FINETUNE_MODEL_ID,
                ),
                ServiceField(
                    type="number",
                    name="proxy_timeout_seconds",
                    description="Seconds the proxy waits for a response from this service before timing out. "
                    "Leave empty to use the global default.",
                    required=False,
                ),
            ]
        )
        fields = [*fields, container_internet_access_field(default=self._internet_access_field_default())]
        return ServiceSpecification(fields=fields)

    def get_custom_model_spec(self) -> CustomModelSpecification | None:
        """Return the specification of a custom base model."""
        return CustomModelSpecification(
            fields=[
                CustomModelField(type="text", name="id", description="Hugging Face model ID", placeholder="Qwen/Qwen2.5-7B"),
                CustomModelField(type="text", name="size", description="Model size", placeholder="15 GB", required=False),
            ]
        )

    async def _validate_custom_model(self, spec: dict[str, Any], instance: str = "", *, previous: dict[str, Any] | None = None) -> None:  # noqa: ARG002
        """Refuse a malformed id before it is put into a Hugging Face URL by the size lookup."""
        _check_hf_model_id(str(spec.get("id", "")))

    async def _update_custom_model(self, instance: str, model: CustomModel, new_data: dict[str, Any]) -> None:
        """Update a base model; a size-only edit changes the catalog entry in place, so it works while the model is installed."""
        if new_data.get("id") == model.data.get("id") and (entry := self.models.get(instance, {}).get(str(model.data["id"]))):
            entry.size = str(new_data.get("size") or "unknown")
            return
        await super()._update_custom_model(instance, model, new_data)

    async def _resolve_custom_model_size(self, spec: dict[str, Any], instance: str = "") -> str | None:  # noqa: ARG002
        try:
            return await fetch_huggingface_model_size(spec["id"], token=self.get_hugging_face_token())
        except Exception:
            return None

    def _add_custom_model(self, instance: str, model: CustomModel) -> None:
        parsed = try_parse_pydantic(FinetuneCustomModel, model.data)
        _check_hf_model_id(parsed.id)
        if instance not in self.models:
            self.models[instance] = {}
        if parsed.id in self.models[instance]:
            raise HTTPException(400, "Model with given id already exists.")
        self.models[instance][parsed.id] = FinetuneModel(size=parsed.size or "unknown", custom=model.id)

    def _remove_custom_model(self, instance: str, model: CustomModel) -> None:
        installed = self.get_instance_info(instance).installed
        parsed = try_parse_pydantic(FinetuneCustomModel, model.data)
        if installed and parsed.id in installed.models:
            raise HTTPException(400, "Cannot remove custom model, it is in use, uninstall it first.")
        if (instance, parsed.id) in self._installing:
            raise HTTPException(400, "Cannot remove custom model while it is being installed.")
        # Absent when the model failed to register on load
        self.models.get(instance, {}).pop(parsed.id, None)

    def get_installed_info(self, instance: str) -> bool | InstallServiceProgress | ServiceOptions:
        """Get service installed info."""
        installed = self.get_instance_info(instance).installed
        return self._get_service_installed_info(instance) if installed is None else installed.options.spec

    def get_installed_base_url(self, instance: str | None = None) -> str | None:
        """Live base URL of a running deepfellow-finetune container, or None if not installed.

        Without `instance`, returns the default instance's URL, falling back to any other installed
        instance - the adapters directory is shared, so every instance's registry serves every adapter.
        """
        if instance is not None:
            installed = self.get_instance_info(instance).installed
            return installed.base_url if installed else None
        candidates = sorted(self.instances_info.items(), key=lambda item: item[0] != "default")
        return next((info.installed.base_url for _, info in candidates if info.installed), None)

    async def list_adapters(self, instance: str = "default") -> FinetuneAdapterListOut:
        """List fine-tuned LoRA adapters from the running container's own `/v1/adapters`.

        Raises 409 when the service isn't installed (a state the caller must fix), 502 when the
        container answers with an error status, and 503 when it can't be reached or times out - so a
        client can tell a configuration problem from a container outage, and retry only the latter.
        """
        base_url = self.get_installed_base_url(instance)
        if not base_url:
            raise HTTPException(409, "deepfellow-finetune is not installed.")
        headers = Utils.create_bearer_header(self.config.adapter_registry_secret.get_secret_value())
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20), headers=headers) as session:
            try:
                async with session.get(f"{base_url.rstrip('/')}/v1/adapters") as resp:
                    resp.raise_for_status()
                    data = await resp.json()
            except aiohttp.ClientResponseError as exc:
                raise HTTPException(502, f"deepfellow-finetune at {base_url} returned HTTP {exc.status}: {exc.message}") from exc
            except (aiohttp.ClientError, TimeoutError) as exc:
                raise HTTPException(503, f"Could not reach deepfellow-finetune at {base_url}: {exc!r}") from exc
        return FinetuneAdapterListOut.model_validate(data)

    def get_docker_options(self, instance: str, model_id: str | None) -> DockerOptions:
        """Return the resolved DockerOptions for this instance."""
        if model_id:
            raise HTTPException(400, "Docker is not bound with this object")
        return self.get_instance_installed_info(instance).docker

    def service_has_docker(self) -> bool:
        """Return true when docker is started when service is installed."""
        return True

    async def stop_instance(self, instance: str) -> None:
        """Stop the deepfellow-finetune Docker container."""
        installed = self.get_instance_info(instance).installed
        if not installed:
            return
        await self._stop_docker(installed.docker)

    def _generate_instance_config(self, instance: str, info: InstalledInfo | None, custom: list[CustomModel] | None) -> InstanceConfig:
        return InstanceConfig(
            options=info.options if info else None,
            models=[
                ModelConfig(
                    model_id=x.id,
                    options=x.options,
                    definition=self.models[instance][x.id].model_dump(mode="json")
                    if x.id in self.models[instance]
                    else self._get_persisted_model_definition(instance, x.id),
                )
                for x in info.models.values()
            ]
            if info
            else [],
            custom=custom,
            container_name=info.docker.container_name if info else None,
            registration_id=info.registration_id if info else None,
        )

    def _restore_model_definition(self, instance: str, model_id: str, definition: dict[str, Any]) -> None:
        self.models.setdefault(instance, {})[model_id] = FinetuneModel.model_validate(definition)

    def _load_download_info(self, data: dict[str, Any]) -> DownloadedInfo:
        return DownloadedInfo(**data)

    async def _reject_job_for_missing_base_model(self, instance: str, request: Request, sub_path: str) -> bytes | None:
        """Refuse a job whose base model isn't installed, instead of letting the offline container fail on it.

        A model that is still being installed or loaded gets a retryable 503, any other one a 400. Only job creation
        is looked into (and buffered); everything else, and a body that isn't a job we can read, goes through for
        the container to judge.
        """
        if request.method != "POST" or sub_path.strip("/") != _JOBS_PATH:
            return None
        body = await read_body_with_limit(request, _JOB_MAX_BODY_BYTES)
        try:
            model = json.loads(body).get("model")
        except (ValueError, AttributeError, RecursionError):
            return body
        if not isinstance(model, str):
            return body
        info = self.get_instance_info(instance)
        installed = info.installed
        if installed and model in installed.models:
            return body
        if not installed:
            # Endpoint registered, but the container's install isn't recorded yet (or it is being restored)
            if info.installing or instance in self._restoring:
                raise still_loading_error("Model", model)
            return body
        if info.installing or self._is_base_model_loading(instance, model):
            raise still_loading_error("Model", model)
        raise OpenAIHTTPException(
            400,
            f"Base model {model!r} is not installed in Finetune instance {instance!r}. "
            "The container runs offline, so Infra has to download the model first: add it as a Finetune model and install it.",
            "invalid_request_error",
            "model_not_found",
            param="model",
        )

    def _is_base_model_loading(self, instance: str, model_id: str) -> bool:
        """Whether the model is being installed, or is a persisted one the instance hasn't finished loading after a start."""
        if (instance, model_id) in self._installing:
            return True
        restoring = self._restoring.get(instance)
        return restoring is not None and any(m.model_id == model_id for m in restoring.models or [])

    def _import_cached_base_models(self, instance: str, installed_models: dict[str, ModelInstalledInfo]) -> None:
        """Adopt the complete base models already in the shared HuggingFace cache as installed custom models.

        Done once per instance that existed before Infra downloaded the base models (see `base_models_to_adopt`), as
        what its container downloaded itself; later, the cache also holds what other instances installed, and what
        was uninstalled without purging. Models the catalog already knows are left alone: installing them checks
        and completes their files.
        """
        config = self.get_instance_info(instance).config
        known = self.models.setdefault(instance, {})
        for model_id, model_dir, size in self._find_cached_base_models():
            if model_id in known:
                continue
            custom = CustomModel(id=str(uuid.uuid4()), data={"id": model_id, "size": size})
            try:
                self._add_custom_model(instance, custom)
            except HTTPException as e:
                # The container and endpoint are registered by now, so one oddly named directory must not fail the install
                logger.warning(f"Skipping {model_id} in the HuggingFace cache: {e.detail}")
                continue
            config.custom = [*(config.custom or []), custom]
            installed_models[model_id] = ModelInstalledInfo(id=model_id, options=InstallModelIn())
            self.models_downloaded[model_id] = DownloadedInfo(model_path=str(model_dir))
            logger.info(f"{self.get_id(instance)} adopted base model {model_id} found in the HuggingFace cache")

    def _find_cached_base_models(self) -> list[tuple[str, Path, str]]:
        """Return `(hugging face id, cache dir, size)` of every complete model in the cache, skipping the rest with a log."""
        found: list[tuple[str, Path, str]] = []
        for model_dir in sorted(self._get_hub_dir().glob(f"{_HUB_MODEL_DIR_PREFIX}*")):
            owner_and_name = model_dir.name.removeprefix(_HUB_MODEL_DIR_PREFIX).split("--")
            # `--` stands for `/`, so a name that has one of its own can't be told from the owner's end; an id
            # without an owner (`gpt2`, cached as `models--gpt2`) is a legacy one, still valid
            if len(owner_and_name) > 2 or not all(owner_and_name):
                logger.warning(f"Skipping {model_dir.name} in the HuggingFace cache: can't tell its model id from the directory name")
                continue
            if not self._is_cached_model_complete(model_dir):
                logger.warning(f"Skipping {model_dir.name} in the HuggingFace cache: its files look incomplete")
                continue
            blobs_size = sum(blob.stat().st_size for blob in (model_dir / "blobs").glob("*"))
            found.append(("/".join(owner_and_name), model_dir, f"{blobs_size / 1_000_000_000:.1f} GB"))
        return found

    @staticmethod
    def _is_cached_model_complete(model_dir: Path) -> bool:
        """Check the snapshot `refs/main` points at has a config, a tokenizer and its weights - every shard, when they are sharded.

        This catches an interrupted download, not a file that is present but wrong. A download is interrupted
        anywhere: `refs/main` is written before the files, which may come in any order, so a sharded checkpoint
        counts only with every shard its index lists, and otherwise only standard single-file weights do.
        """
        try:
            # huggingface_hub downloads a file into `blobs/<oid>.incomplete` first
            if any((model_dir / "blobs").glob("*.incomplete")):
                return False
            snapshot = model_dir / "snapshots" / (model_dir / "refs" / "main").read_text().strip()
            if not (snapshot / "config.json").is_file() or not any((snapshot / name).is_file() for name in _TOKENIZER_FILES):
                return False
            indexes = [snapshot / name for name in _WEIGHT_INDEXES if (snapshot / name).is_file()]
            indexed_shards = [shards for index in indexes if (shards := FinetuneService._read_indexed_shards(index))]
            if any(all((snapshot / shard).is_file() for shard in shards) for shards in indexed_shards):
                return True
            # An index whose shards aren't all there may belong to a format next to single-file weights
            # (`pytorch_model.bin.index.json` beside `model.safetensors`), which transformers loads instead
            return any((snapshot / name).is_file() for name in _SINGLE_FILE_WEIGHTS)
        except OSError:
            return False

    @staticmethod
    def _read_indexed_shards(index: Path) -> set[str] | None:
        """Return the shards a sharded checkpoint's index lists, or None when it can't be read."""
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
        return shards if shards and all(isinstance(shard, str) for shard in shards) else None

    def _get_hub_dir(self) -> Path:
        """Get the HuggingFace hub cache (`HF_HOME/hub` in the container) holding the base models."""
        path = self._get_shared_dir("models") / "hub"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _get_shared_dir(self, name: str) -> Path:
        """Get a working subdirectory mounted by every instance's container."""
        path = self._get_working_dir() / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def _install_instance(
        self, instance: str, options: InstallServiceIn, container_name_override: str | None = None
    ) -> PromiseWithProgress[InstalledInfo, StreamChunk]:
        if instance not in self.models:
            self.load_default_models(instance)
        parsed_options = try_parse_pydantic(FinetuneOptions, options.spec)
        # Each instance keeps its own job database, so a shared prefix would route a job's
        # requests to whichever instance registered last
        for other, info in self.instances_info.items():
            if other != instance and info.installed and info.installed.parsed_options.prefix == parsed_options.prefix:
                raise HTTPException(400, f"Prefix {parsed_options.prefix!r} is already used by Finetune instance {other!r}.")
        hardware_parts = self.get_specified_hardware_parts(parsed_options.hardware)
        # Not popped: a rollback after a failed update calls _install_instance() again (bypassing install_instance(),
        # so nothing re-pins) and must re-register under the same id
        pinned_registration_id = self._pinned_registration_ids.get(instance) or str(uuid.uuid4())
        image = _FINETUNE_IMAGE
        await self._verify_docker_image(image, options.ignore_warnings)
        await self._verify_container_isolation(parsed_options.container_internet_access, options.ignore_warnings)

        async def func(stream: Stream[StreamChunk]) -> InstalledInfo:
            self.service_downloaded = True
            stream.emit(StreamChunkProgress(type="progress", stage="install", value=0, data={}))
            subnet = self.docker_service.get_docker_subnet()
            name = self.get_service_id(instance)
            instance_dir = self.get_working_dir() / name
            # Created here rather than by the docker daemon on bind-mount, so they're owned by the same
            # uid the container runs as (see `user` below) and the worker can write to them
            for subdir in ("configs", "data", "db"):
                (instance_dir / subdir).mkdir(parents=True, exist_ok=True)
            # Created here too, so the infra-side base model download never races the container for it
            self._get_hub_dir()
            # df-finetune (>= 0.0.19) requires a bearer token on every endpoint except /health. Infra
            # authenticates to it with the adapter registry secret: directly (`list_adapters`, the vLLM
            # adapter download) and via the proxy below. Without a secret, run it unauthenticated as before
            # (it's only reachable on the docker subnet and through infra's authenticated proxy).
            worker_token = self.config.adapter_registry_secret.get_secret_value()
            auth_env = {"DFFT_TOKEN": worker_token} if worker_token else {"DFFT_ALLOW_NOAUTH": "1"}
            docker_options = DockerOptions(
                image_port=8333,
                name=name,
                container_name=container_name_override or self.docker_service.get_docker_container_name(name),
                image=image,
                restart="unless-stopped",
                volumes=[
                    f"{self._get_shared_dir('models')}:/workspace/models",
                    f"{self._get_shared_dir('adapters')}:/workspace/adapters",
                    f"{instance_dir}/configs:/workspace/configs",
                    f"{instance_dir}/data:/workspace/data",
                    f"{instance_dir}/db:/data",
                ],
                hardware=hardware_parts,
                subnet=subnet,
                internet_access=parsed_options.container_internet_access,
                # The image runs as uid 1000 by default; run as infra's own user instead so the container
                # can write the bind-mounted dirs infra creates (and infra can delete what it writes)
                user=await self.docker_service.get_user_for_docker(),
                # Base models are downloaded by infra into the shared cache (`HF_HOME=/workspace/models`),
                # so the container neither needs the HuggingFace token nor reaches out to the Hub
                env_vars={
                    "HF_HUB_OFFLINE": "1",
                    "DFFT_DB_PATH": "/data/worker.db",
                    **auth_env,
                },
                healthcheck={
                    "test": "wget -q --spider http://localhost:8333/health",
                    "interval": "30s",
                    "timeout": "10s",
                    "retries": "3",
                    "start_period": "30s",
                },
            )
            docker_exposed_port, _, _ = await self.docker_service.install_and_run_docker(docker_options)
            container_host = self.docker_service.get_container_host(subnet, docker_options)
            container_port = self.docker_service.get_container_port(subnet, docker_exposed_port, docker_options.image_port)
            base_url = get_base_url(container_host, container_port)
            proxy_timeout_seconds = (
                parsed_options.proxy_timeout_seconds
                if parsed_options.proxy_timeout_seconds is not None
                else self.config.standard_proxy_timeout_seconds
            )
            registration_id = self.endpoint_registry.register_custom_endpoint_as_proxy(
                url=parsed_options.prefix,
                props=ModelProps(private=True, type="custom", endpoints=[f"/custom/{parsed_options.prefix}"]),
                # The proxy drops the client's Authorization (infra's own API key); authenticate to the worker instead
                options=ProxyOptions(
                    url=base_url,
                    headers=Utils.create_bearer_header(worker_token),
                    read_timeout_seconds=proxy_timeout_seconds,
                    inspect_request=functools.partial(self._reject_job_for_missing_base_model, instance),
                ),
                registration_options=RegistrationOptions(origin="local", id=pinned_registration_id, owned_by=self.get_type()),
            )
            stream.emit(StreamChunkProgress(type="progress", stage="install", value=1, data={}))
            # Before this service downloaded base models for the container, the container downloaded them into
            # the same cache; adopt what is complete there, once, so those instances don't have to download it again
            installed_models: dict[str, ModelInstalledInfo] = {}
            if instance in self._base_models_to_adopt:
                self._import_cached_base_models(instance, installed_models)
                self._base_models_to_adopt.discard(instance)
            return InstalledInfo(
                docker=docker_options,
                models=installed_models,
                options=options,
                parsed_options=parsed_options,
                container_host=container_host,
                container_port=container_port,
                docker_exposed_port=docker_exposed_port,
                registration_id=registration_id,
                base_url=base_url,
            )

        return PromiseWithProgress(func=func)

    async def _uninstall_instance(self, instance: str, options: UninstallServiceIn) -> None:
        installed = self.get_instance_info(instance).installed
        if installed:
            # Intentional: update_instance() calls _uninstall_instance()/_install_instance() directly, bypassing install_instance(),
            # so this pin is what keeps the registration id across an update; install_instance() re-sets it, so it never goes stale
            self._pinned_registration_ids[instance] = installed.registration_id
            self.endpoint_registry.unregister_custom_endpoint(installed.parsed_options.prefix, installed.registration_id)
            await self.docker_service.uninstall_docker(installed.docker)
            for model in list(installed.models.values()):
                await self._uninstall_model(instance, model.id, UninstallModelIn(purge=options.purge), check_own_jobs=False)

        self.instances_info[instance].installed = None

        if options.purge:
            self._base_models_to_adopt.discard(instance)
            # An instance still installing or restoring after a start, or a model install in progress, needs the shared
            # working dir too
            others = [(name, info) for name, info in self.instances_info.items() if name != instance]
            if (
                not any(i.installed for i in self.instances_info.values())
                and not any(info.installing or name in self._restoring for name, info in others)
                and not self._installing
                and not self.models_download_progress
            ):
                # Cleared before the first await: an install starting while the image is removed would otherwise
                # lose the models it put in the working dir
                self.service_downloaded = False
                await self._clear_working_dir()
                self.models_downloaded = {}
                await self.docker_service.remove_image(_FINETUNE_IMAGE)

            if instance == "default":
                self.instances_info["default"] = Instance(None, None, {}, InstanceConfig())
            else:
                del self.instances_info[instance]

    def get_working_dir(self) -> Path:
        """Get working dir."""
        return self._get_working_dir()

    def _to_model_out(self, instance: str, model_id: str, model: FinetuneModel) -> RetrieveModelOut:
        installed = self.get_instance_info(instance).installed
        installed_model = installed.models.get(model_id) if installed else None
        return RetrieveModelOut(
            id=model_id,
            service=self.get_id(instance),
            type="finetune",
            installed=installed_model.get_info() if installed_model else self._get_model_installed_info(instance, model_id),
            downloaded=model_id in self.models_downloaded,
            custom=model.custom,
            size=model.size,
            spec=self.get_model_spec(),
            has_docker=False,
        )

    async def list_models(self, input_instance: str | list[str] | None, filters: ListModelsFilters) -> ListModelsOut:
        """List the base models of the chosen instances."""
        instances = [input_instance] if isinstance(input_instance, str) else input_instance if input_instance else self.instances_info

        for instance in instances:
            if instance not in self.instances_info:
                raise HTTPException(404, f"Instance {instance} doesn't exist.")

        out_list: list[RetrieveModelOut] = []
        for instance_name, instance_models in self.models.items():
            if instance_name not in instances:
                continue
            for model_id, model in instance_models.items():
                out = self._to_model_out(instance_name, model_id, model)
                if filters.installed is None or filters.installed == bool(out.installed):
                    out_list.append(out)
        return ListModelsOut(list=out_list)

    async def get_model(self, instance: str, model_id: str) -> RetrieveModelOut:
        """Get a base model."""
        self.get_instance_installed_info(instance)
        model = self.models.get(instance, {}).get(model_id)
        if model is None:
            raise HTTPException(status_code=400, detail="Model not found")
        return self._to_model_out(instance, model_id, model)

    async def _download_model(self, stream: Stream[StreamChunk], model: FinetuneModel, model_id: str, model_dir: Path) -> None:
        progress = Progress(convert_size_to_bytes(model.size) or 0)
        packets = self.model_downloader.hugging_face_repo_with_blobs_downloader.download(model_id, model_dir, safetensors_only=True)
        async for _ in track_download_progress(stream, packets, progress):
            pass
        # Leftovers of an interrupted download by the container (which is offline now, so nothing still writes
        # them) would make `_is_cached_model_complete` reject the model on every load
        for leftover in (model_dir / "blobs").glob("*.incomplete"):
            leftover.unlink(missing_ok=True)
        stream.emit(StreamChunkProgress(type="progress", stage="download", value=1, data={}))

    async def _download_model_or_set_progress(
        self, stream: Stream[StreamChunk], model: FinetuneModel, model_id: str, model_dir: Path
    ) -> None:
        if model_id not in self.models_download_progress:
            self.models_download_progress[model_id] = stream
            try:
                await self._download_model(stream, model, model_id, model_dir)
            finally:
                del self.models_download_progress[model_id]
        else:
            chunk: StreamChunk
            async for chunk in self.models_download_progress[model_id].as_generator():
                if chunk.get("type") == "progress" and chunk.get("stage") == "download":
                    stream.emit(chunk)
                else:
                    break
            # The stream ends the same way whether that download succeeded or failed; a model now in place needs no
            # Hub request (which an outage could fail), otherwise download it ourselves: files already in place are
            # skipped, and a failed download is retried or raises its own error
            if model_id in self.models_downloaded and self._is_cached_model_complete(model_dir):
                return
            await self._download_model_or_set_progress(stream, model, model_id, model_dir)

    async def _discard_failed_download(self, key: tuple[str, str], model_id: str, model_dir: Path, *, fresh: bool) -> None:
        """Remove the files of a fresh install that failed, unless another instance is installing the same model."""
        if fresh and not any(k != key and k[1] == model_id for k in self._installing):
            await asyncio.to_thread(shutil.rmtree, model_dir, ignore_errors=True)

    async def _install_model(
        self,
        instance: str,
        model_id: str,
        options: InstallModelIn,
        container_name_override: str | None = None,  # noqa: ARG002
    ) -> PromiseWithProgress[InstallModelOut, StreamChunk]:
        info = self.get_instance_installed_info(instance)
        key = (instance, model_id)
        if model_id in info.models or key in self._installing:
            return PromiseWithProgress(value=InstallModelOut(status="OK", details="Already installed"))

        model = self.models.get(instance, {}).get(model_id)
        if model is None:
            raise HTTPException(400, "Model not found")
        if model_id in self._purging:
            raise HTTPException(
                503,
                f"Model {model_id} is being removed, try again shortly",
                headers={"Retry-After": str(LOADING_RETRY_AFTER_SECONDS)},
            )
        self._installing.add(key)

        async def func(stream: Stream[StreamChunk]) -> InstallModelOut:
            try:
                model_dir = self._get_hub_dir() / ("models--" + model_id.replace("/", "--"))
                model_dir.mkdir(parents=True, exist_ok=True)
                # A model already downloaded (for another instance, or before a restart) needn't be checked against the
                # Hub, so loading it works while the Hub is unreachable
                if model_id not in self.models_downloaded or not self._is_cached_model_complete(model_dir):
                    fresh = model_id not in self.models_downloaded and not any(model_dir.iterdir())
                    try:
                        await self._download_model_or_set_progress(stream, model, model_id, model_dir)
                    except BaseException:
                        await self._discard_failed_download(key, model_id, model_dir, fresh=fresh)
                        raise
                    # Every start checks this again; a model failing it would be downloaded again on each one, so
                    # it fails here instead, where the offline container couldn't load it anyway
                    if not self._is_cached_model_complete(model_dir):
                        await self._discard_failed_download(key, model_id, model_dir, fresh=fresh)
                        raise HTTPException(
                            400,
                            f"Model {model_id} is not a transformers checkpoint the fine-tuning container can load: it needs "
                            f"config.json, one of {', '.join(_TOKENIZER_FILES)} and the weights "
                            f"({' or '.join(_SINGLE_FILE_WEIGHTS)}, or a sharded checkpoint with its index).",
                        )
                # The running container reads the same cache, so there is nothing to restart or register
                stream.emit(StreamChunkProgress(type="progress", stage="install", value=1, data={}))
                info.models[model_id] = ModelInstalledInfo(id=model_id, options=options)
                self.models_downloaded[model_id] = DownloadedInfo(model_path=str(model_dir))
                return InstallModelOut(status="OK", details="Installed")
            finally:
                self._installing.discard(key)

        return PromiseWithProgress(func=func)

    async def _uninstall_model(self, instance: str, model_id: str, options: UninstallModelIn, *, check_own_jobs: bool = True) -> None:
        """Uninstall the base model; `purge` also deletes its download unless something still needs it.

        `check_own_jobs` is off when the instance itself is being uninstalled: its container is already gone.
        """
        info = self.get_instance_installed_info(instance)
        info.models.pop(model_id, None)

        # The downloaded cache is shared by all instances, so it stays while another one still uses it, is
        # installing it, or is loading it after a start: deleting it mid-download would leave that install
        # marked done with its files gone, and the offline container can't download it again
        # Another purge of it, already in flight, deletes the files
        if not options.purge or model_id not in self.models_downloaded or model_id in self._purging:
            return
        if kept_because := self._purge_blocker(instance, model_id):
            await self._warn_download_kept(model_id, kept_because)
            return
        # Reserved before the jobs check awaits: an install meanwhile would find the download complete, skip it and
        # mark the model installed just before its files are deleted
        self._purging.add(model_id)
        used_by_jobs = False
        try:
            # A queued or running job reads the model from the cache when it starts or resumes
            used_by_jobs = await self._is_base_model_used_by_jobs(model_id, skip_instance=None if check_own_jobs else instance)
            if not used_by_jobs and (downloaded := self.models_downloaded.pop(model_id, None)):
                # Off the event loop: a model's files can take a while to delete on slow storage
                await asyncio.to_thread(shutil.rmtree, Path(downloaded.model_path), ignore_errors=True)
        finally:
            self._purging.discard(model_id)
        if used_by_jobs:
            await self._warn_download_kept(model_id, "a queued or running fine-tuning job may still use it (see the server log)")

    def _purge_blocker(self, instance: str, model_id: str) -> str | None:
        """Why the shared download of the model can't be deleted now, or None if nothing else needs it."""
        if self.is_model_installed_in_other_instance(instance, model_id):
            return "another instance has it installed"
        if model_id in self.models_download_progress or any(installing_model_id == model_id for _, installing_model_id in self._installing):
            return "it is being installed"
        if any(self._is_base_model_awaited(other, model_id) for other in self.instances_info if other != instance):
            return "another instance is still loading it after a start"
        # An instance being updated has dropped its models until its container is back, so none of the checks above see
        # them; it may reload this one, or have a queued job on it
        if any(info.installing for other, info in self.instances_info.items() if other != instance):
            return "another instance is being installed or updated"
        return None

    async def _warn_download_kept(self, model_id: str, reason: str) -> None:
        """Tell the user a purge left the model's files on disk, so a 200 doesn't read as freed space.

        Not tied to an instance: the download is shared, and an instance's warnings go when it is uninstalled.
        """
        message = f"The download of base model {model_id} was kept, not purged: {reason}. Purge it again once it is no longer used."
        logger.warning(message)
        try:
            await self.service_provider.add_warning(self.get_type(), message, model_id=model_id)
        except Exception:
            logger.exception(f"Failed to record the warning about the kept download of {model_id}")

    def _is_base_model_awaited(self, instance: str, model_id: str) -> bool:
        """Whether the instance is still loading the model after a start, or keeps it as one that failed to load."""
        return self._is_base_model_loading(instance, model_id) or model_id in self._failed_models.get(instance, set())

    async def _is_base_model_used_by_jobs(self, model_id: str, skip_instance: str | None) -> bool:
        """Whether an unfinished job of an installed instance uses the model.

        A container that can't be asked counts as using it, so its download is kept and the reason logged.
        """
        headers = Utils.create_bearer_header(self.config.adapter_registry_secret.get_secret_value())
        timeout = aiohttp.ClientTimeout(total=_JOBS_CHECK_TIMEOUT_SECONDS)
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
            # Snapshot: instances can be installed while a request is awaited.
            for instance, instance_info in list(self.instances_info.items()):
                if instance == skip_instance or not instance_info.installed:
                    continue
                jobs_url = f"{instance_info.installed.base_url.rstrip('/')}/{_JOBS_PATH}"
                try:
                    job_ids = await self._find_active_job_ids(session, jobs_url, model_id)
                except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError) as exc:
                    error = _describe_request_error(exc)
                    logger.warning(
                        f"Keeping the download of {model_id}: can't tell whether {self.get_id(instance)} has jobs on it ({error})"
                    )
                    return True
                if job_ids:
                    logger.warning(f"Keeping the download of {model_id}: {self.get_id(instance)} has jobs on it ({', '.join(job_ids)})")
                    return True
        return False

    @staticmethod
    async def _find_active_job_ids(session: aiohttp.ClientSession, jobs_url: str, model_id: str) -> list[str]:
        """Return the ids of the container's unfinished jobs on the model, following the list's pages."""
        job_ids: list[str] = []
        # No status filter: the set of unfinished statuses is open-ended, so finished jobs are dropped here instead
        after: str | None = None
        while True:
            params = {"limit": str(_JOBS_PAGE_SIZE), **({"after": after} if after else {})}
            async with session.get(jobs_url, params=params) as resp:
                resp.raise_for_status()
                page = _JobListPage.model_validate(await resp.json())
            job_ids += [job.id for job in page.data if job.model == model_id and job.is_active and job.id not in job_ids]
            if not page.has_more or not page.data:
                break
            # A container that ignores `after` would return the same page forever
            if page.data[-1].id == after:
                msg = f"the job list repeats its page after {after}"
                raise ValueError(msg)
            after = page.data[-1].id
        return job_ids


def get_finetune_service_instance(
    service_id: Annotated[str, ApiPath(description="The ID of the Finetune service instance to use.")],
    services_manager: Annotated[ServicesManager, Depends(get_services_manager)],
) -> tuple["FinetuneService", str]:
    """Resolve `service_id` to the Finetune service and its instance name."""
    service_type, instance = services_manager.split_service_type_and_instance(service_id)
    service = services_manager.services.get(service_type)
    if not isinstance(service, FinetuneService):
        raise HTTPException(404, f"Service {service_id} is not a Finetune service")
    return service, instance
