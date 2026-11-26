# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Simplito sp. z o.o.

"""Model downloaders."""

import json
import os
import re
from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any, Never, NotRequired, TypedDict
from urllib.parse import quote, urlparse, urlunparse
from uuid import uuid4

from aiohttp import ClientSession
from fastapi import HTTPException

from scripts.get_huggingface_models import HfRepoAccessError
from scripts.utils.hf_common import HfErrorKind
from server.config import AppSettings
from server.utils.core import (
    DownloadedPacket,
    DownloadPacket,
    HttpClientError,
    PreDownloadPacket,
    Stream,
    StreamChunk,
    StreamChunkProgress,
    SuccessDownloadPacket,
    Utils,
    download_error_to_http,
    download_file,
)
from server.utils.loading import Progress
from server.utils.logger import logger

_PROGRESS_LOG_STEP = 0.1  # log every ~10% of progress so the console isn't flooded with updates
# One file of a repository: https://huggingface.co/<owner>/<repo>/resolve/<revision>/<path>
_HUB_NEXT_LINK = re.compile(r'<([^>]+)>\s*;\s*rel="next"')
_HUB_URL_PREFIX = "https://huggingface.co/"
_HF_FILE_URL = re.compile(r"^https://huggingface\.co/[^/]+/[^/]+/resolve/")
# Weight formats a repo with safetensors weights duplicates them in (PyTorch, original checkpoints, Flax, TF, GGUF, ONNX)
_NON_SAFETENSORS_WEIGHT_SUFFIXES = (
    ".bin",
    ".pt",
    ".pth",
    ".msgpack",
    ".h5",
    ".gguf",
    ".onnx",
    ".onnx_data",
    ".ot",
    ".tflite",
    ".ckpt",
    ".npz",
)
# Weight formats the PyTorch-only Finetune container never loads (TF, Flax, ONNX, GGUF, TFLite, Rust), skipped next to
# `pytorch_model*.bin` weights; other `.bin`/`.pt` files may be the model's own (or its tokenizer's) data, so they stay
_NON_PYTORCH_WEIGHT_SUFFIXES = (".h5", ".msgpack", ".onnx", ".onnx_data", ".gguf", ".tflite", ".ot")
# The checkpoints transformers loads; next to them, Mistral repos ship a copy in their own format (`consolidated.safetensors`)
_TRANSFORMERS_SAFETENSORS_WEIGHTS = ("model.safetensors", "model.safetensors.index.json")


class BDownloader:
    error_msg_modifiers: list[tuple[str, str]]

    @abstractmethod
    def check_url(self, url: str) -> bool:
        """Check is url handled by this downloader."""

    def create_error_msg(self, msg: str, model_page_url: str | None = None) -> str | dict[str, Any]:
        """Create new string with error msg modifiers."""
        try:
            data = json.loads(msg)
            if isinstance(data, dict) and "message" in data and isinstance(data["message"], str):
                data["message"] = self._replace_str(data["message"], model_page_url)
                return data  # pyright: ignore[reportUnknownVariableType]
        except Exception:
            pass
        return self._replace_str(msg, model_page_url)

    def _raise_http_error(self, e: HttpClientError, model_page_url: str | None = None) -> Never:
        raise HTTPException(404 if e.status_code == 404 else 500, self.create_error_msg(e.body, model_page_url)) from e

    def _replace_str(self, msg: str, model_page_url: str | None = None) -> str:
        new_msg = msg
        for msg_to_replace, replacement in self.error_msg_modifiers:
            new_msg = new_msg.replace(msg_to_replace, replacement)
        if model_page_url:
            new_msg = new_msg.replace("{MODEL_URL}", f" Visit [the model page]({model_page_url}) to review and accept the model license.")
        else:
            new_msg = new_msg.replace("{MODEL_URL}", "")

        return new_msg


class BaseDownloader(BDownloader):
    @abstractmethod
    def check_url(self, url: str) -> bool:
        """Check is url handled by this downloader."""

    @abstractmethod
    def download(
        self, url: str, model_dir: Path, temp_dir: Path, filename: str | None = None, revision: str | None = None
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model."""


class StandardModelDownloader(BaseDownloader):
    def check_url(self, url: str) -> bool:  # noqa: ARG002
        """Check is url handled by this downloader."""
        return True

    async def download(
        self,
        url: str,
        model_dir: Path,
        temp_dir: Path,
        filename: str | None = None,
        revision: str | None = None,  # noqa: ARG002
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model."""
        async for packet in Utils.ensure_model_downloaded(url, model_dir, temp_dir, filename):
            yield packet


class HGRepoInfo(TypedDict):
    sha: str


class HGLFSFileInfo(TypedDict):
    oid: str
    size: int
    pointerSize: int


class HGFileInfo(TypedDict):
    type: str
    oid: str
    size: int
    path: str
    lfs: NotRequired[HGLFSFileInfo]
    xetHash: NotRequired[str]


class MyFileInfo(TypedDict):
    oid: str
    size: int
    path: str


_SHARDED_SAFETENSORS = re.compile(r"^model-\d+-of-\d+\.safetensors$")
_TRANSFORMERS_BIN_WEIGHTS = re.compile(r"^pytorch_model(-\d+-of-\d+)?\.bin(\.index\.json)?$")


def _has_transformers_safetensors_weights(files: list[MyFileInfo]) -> bool:
    """Whether the repo's top level has the safetensors weights transformers loads (not just any, e.g. an adapter's)."""
    return any(x["path"] in _TRANSFORMERS_SAFETENSORS_WEIGHTS or _SHARDED_SAFETENSORS.match(x["path"]) for x in files)


def _has_transformers_bin_weights(files: list[MyFileInfo]) -> bool:
    """Whether the repo's top level has the PyTorch `.bin` weights transformers loads, single-file or sharded."""
    return any(_TRANSFORMERS_BIN_WEIGHTS.match(x["path"]) for x in files)


def _skip_non_pytorch_weights(files: list[MyFileInfo]) -> list[MyFileInfo]:
    """Drop the top-level weights (and their shard indexes) a repo with `.bin` weights duplicates them in for other frameworks.

    Subdirectories are left alone: without safetensors weights nothing tells their files apart from the model's own.
    """

    def keep(path: str) -> bool:
        if "/" in path:
            return True
        return not path.removesuffix(".index.json").endswith(_NON_PYTORCH_WEIGHT_SUFFIXES)

    return [x for x in files if keep(x["path"])]


def _keep_safetensors_weights(files: list[MyFileInfo]) -> list[MyFileInfo]:
    """Drop the weights (and their shard indexes) a repo with safetensors weights duplicates them in.

    Sharded repos ship every format sharded too (`pytorch_model-00001-of-00002.bin`, ...), so the weights are told
    apart by extension, not by name; transformers loads the safetensors ones. Safetensors in a subdirectory
    (`checkpoint-*/`, `mlx/`, `gptq/`, ...) are other copies of the model, so they are skipped too.
    """
    paths = {x["path"] for x in files}
    skip_consolidated = any(name in paths for name in _TRANSFORMERS_SAFETENSORS_WEIGHTS)

    def keep(path: str) -> bool:
        name = path.rsplit("/", 1)[-1]
        if path.endswith(_NON_SAFETENSORS_WEIGHT_SUFFIXES):
            return False
        if "/" in path and name.endswith(".safetensors"):
            return False
        if name.endswith(".index.json") and not name.endswith(".safetensors.index.json"):
            return False
        return not (skip_consolidated and name.startswith("consolidated") and name.endswith(".safetensors"))

    return [x for x in files if keep(x["path"])]


class HuggingFaceRepoWithBlobsDownloader(BDownloader):
    header: dict[str, str]

    def __init__(self, key: str, temp_dir: Path):
        self.headers = Utils.create_bearer_header(key)
        self.temp_dir = temp_dir
        self.error_msg_modifiers = [
            (
                "Invalid credentials in Authorization header",
                "This model need HuggingFace Token to download. "
                "Setup DF_HUGGING_FACE_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            ),
            (
                "is restricted. You must have access to it and be authenticated to access it. Please log in.",
                "is restricted. "
                "This model need HuggingFace Token to download. "
                "Account also need access to this project. Check project site for rules approve.{MODEL_URL} "
                "After that setup DF_HUGGING_FACE_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            ),
            (
                "is restricted and you are not in the authorized list.",
                "is restricted and you are not in the authorized list. "
                "Account with your DF_HUGGING_FACE_TOKEN env doesn't have access to this model.{MODEL_URL}",
            ),
        ]

    def check_url(self, url: str) -> bool:  # noqa: ARG002
        """Check is url handled by this downloader."""
        return False

    def _raise_repo_listing_error(self, e: HttpClientError, model_id: str) -> Never:
        """Raise a client error naming the repo for a model id the Hub doesn't show (mistyped, private or gated), 502 otherwise."""
        error = self.create_error_msg(e.body, f"https://huggingface.co/{model_id}")
        # The Hub's error may be a JSON object; only its message reads well inside the sentence
        message = error.get("message", e.body) if isinstance(error, dict) else error
        if e.status_code in (401, 403, 404):
            hint = "Check the model id; a private or gated model also needs a HuggingFace token with access to it."
            raise HTTPException(
                404 if e.status_code == 404 else 400, f"Can't access {model_id} on HuggingFace (HTTP {e.status_code}): {message} {hint}"
            ) from e
        raise HTTPException(502, f"Can't list {model_id} on HuggingFace (HTTP {e.status_code}): {message}") from e

    @staticmethod
    async def _get_hub_api(url: str, headers: dict[str, str] | None) -> Any:  # noqa: ANN401
        """GET a HuggingFace Hub API `url`, raising `HttpClientError` (with the Hub's own error message as body) on an error status."""
        data, _ = await HuggingFaceRepoWithBlobsDownloader._get_hub_page(url, headers)
        return data

    @staticmethod
    async def _get_hub_page(url: str, headers: dict[str, str] | None) -> tuple[Any, str | None]:
        """Like `_get_hub_api`, also returning the URL of the next page the Hub's `Link` header points at, if any."""
        async with ClientSession() as session, session.get(url, headers=headers) as response:
            if not response.ok:
                body = await response.text()
                try:
                    error = json.loads(body).get("error")
                except (ValueError, AttributeError):
                    error = None
                msg = f"HuggingFace API answered {response.status}"
                raise HttpClientError(msg, response.status, response.headers, error or body)
            link = response.headers.get("Link")
            match = _HUB_NEXT_LINK.search(link) if link else None
            next_url = match.group(1) if match else None
            # The token rides along on the next page's request, so it must stay on the Hub; stopping there instead
            # would silently leave the model without the files of the remaining pages
            if next_url and not next_url.startswith(_HUB_URL_PREFIX):
                msg = f"HuggingFace pointed the next page of {url} outside the Hub"
                raise ValueError(msg)
            return await response.json(), next_url

    @staticmethod
    async def _get_commit_id(model_id: str, headers: dict[str, str] | None = None) -> str:
        """Get current commit id. `headers` carries the HuggingFace token, which a private repo needs to be visible at all."""
        data: HGRepoInfo = await HuggingFaceRepoWithBlobsDownloader._get_hub_api(f"https://huggingface.co/api/models/{model_id}", headers)
        return data["sha"]

    @staticmethod
    async def _get_files(model_id: str, headers: dict[str, str] | None = None, *, recursive: bool = False) -> list[MyFileInfo]:
        """Get filenames for repository. `headers` carries the HuggingFace token, as for `_get_commit_id`.

        Without `recursive` the Hub lists only the repo's top level, so files in subdirectories are left out.
        """
        files: list[MyFileInfo] = []
        url = f"https://huggingface.co/api/models/{model_id}/tree/main{'?recursive=true' if recursive else ''}"
        next_url: str | None = url
        # The Hub lists a big repo page by page, and a missing page would leave the model without some of its files
        while next_url:
            data: list[HGFileInfo]
            data, next_url = await HuggingFaceRepoWithBlobsDownloader._get_hub_page(next_url, headers)
            for item in data:
                if item["type"] == "file":
                    files.append(
                        {
                            "oid": item["lfs"]["oid"] if "lfs" in item else item["oid"],
                            "size": item["lfs"]["size"] if "lfs" in item else item["size"],
                            "path": item["path"],
                        }
                    )
        return files

    async def download(
        self, url: str, model_dir: Path, filter_out_other_modelfiles: bool = False, *, safetensors_only: bool = False
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model.

        `safetensors_only` skips every other weight format (`.bin`, `.pth`, `.gguf`, ...), its shard indexes and
        Mistral's `consolidated*.safetensors` copy when the repo has safetensors weights, sharded or not, and only
        the top-level TF/Flax/ONNX/GGUF copies when it has `pytorch_model*.bin` weights instead;
        `filter_out_other_modelfiles` only skips `pytorch_model.bin` and `flax_model.msgpack` next to a single `model.safetensors`.
        """
        url_parsed = urlparse(url)
        model_id = urlunparse(url_parsed._replace(query=""))
        try:
            commit_id = await self._get_commit_id(model_id, self.headers)
            # Finetune's offline container can't fetch a file later, so it gets the subdirectories too (e.g.
            # `additional_chat_templates/`); the other services keep the top level, skipping e.g. `onnx/` variants
            files = await self._get_files(model_id, self.headers, recursive=safetensors_only)
        except HttpClientError as e:
            self._raise_repo_listing_error(e, model_id)
        blobs_dir = model_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        refs_dir = model_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        snapshot_dir = model_dir / "snapshots" / commit_id
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        # Only the top-level weights decide: a `.safetensors` in a subdirectory (an adapter, a `2_Dense/` layer) next to
        # `.bin`-only main weights would otherwise drop the only weights the model has
        if safetensors_only and _has_transformers_safetensors_weights(files):
            files = _keep_safetensors_weights(files)
        elif safetensors_only and _has_transformers_bin_weights(files):
            files = _skip_non_pytorch_weights(files)
        elif filter_out_other_modelfiles and any(x for x in files if x["path"] == "model.safetensors"):
            files = [x for x in files if (x["path"] != "pytorch_model.bin") and (x["path"] != "flax_model.msgpack")]

        for file in files:
            whole_url = f"https://huggingface.co/{model_id}/resolve/main/{file['path']}"
            try:
                async for packet in Utils.ensure_model_downloaded(
                    whole_url, blobs_dir, self.temp_dir, file["oid"], self.headers, expected_size=file["size"]
                ):
                    yield packet
                symlink_path = snapshot_dir / file["path"]
                if not Path(os.path.normpath(symlink_path)).is_relative_to(snapshot_dir):
                    msg = f"HuggingFace listed a file outside the model directory: {file['path']}"
                    raise ValueError(msg)
                if symlink_path.exists():
                    continue
                # A file in a subdirectory (e.g. `original/params.json`) needs its directory and one more `..`
                symlink_path.parent.mkdir(parents=True, exist_ok=True)
                symlink_path.symlink_to(os.path.relpath(blobs_dir / file["oid"], symlink_path.parent), target_is_directory=False)
            except HttpClientError as e:
                self._raise_http_error(e, f"https://huggingface.co/{model_id}")

        # Only once every file is in place, and always: a stale ref (an older, partially downloaded commit) would
        # make offline readers resolve the model to that incomplete snapshot
        (refs_dir / "main").write_text(commit_id)
        yield SuccessDownloadPacket(model_dir)


class HuggingFaceRepoDownloader(BaseDownloader):
    header: dict[str, str]
    huggingface_url_pattern = r"https://huggingface\.co/(.*?)(?:/tree/main)?$"

    def __init__(self, key: str):
        self.headers = Utils.create_bearer_header(key)
        self.error_msg_modifiers = [
            (
                "Invalid credentials in Authorization header",
                "This model need HuggingFace Token to download. "
                "Setup DF_HUGGING_FACE_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            ),
            (
                "is restricted. You must have access to it and be authenticated to access it. Please log in.",
                "is restricted. "
                "This model need HuggingFace Token to download. "
                "Account also need access to this project. Check project site for rules approve.{MODEL_URL} "
                "After that setup DF_HUGGING_FACE_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            ),
            (
                "is restricted and you are not in the authorized list.",
                "is restricted and you are not in the authorized list. "
                "Account with your DF_HUGGING_FACE_TOKEN env doesn't have access to this model.{MODEL_URL}",
            ),
        ]

    def check_url(self, url: str) -> bool:
        """Check is url handled by this downloader.

        It should work with:

        username/repo-name
        https://huggingface.co/username/repo-name
        https://huggingface.co/username/repo-name/tree/main
        https://huggingface.co/api/models/username/repo-name/tree/main

        A single file (`.../resolve/<revision>/<path>`) is not a repository: HuggingFaceModelDownloader handles it.
        """
        if _HF_FILE_URL.match(url):
            return False
        return not url.startswith("http") or (bool(re.search(self.huggingface_url_pattern, url)))

    @staticmethod
    async def get_files(model_id: str, revision: str | None = None, headers: dict[str, str] | None = None) -> list[MyFileInfo]:
        """Get files with their sizes from repository.

        `headers` carries the HuggingFace token: HF answers an anonymous request for a private repo with 401.
        """
        url = f"https://huggingface.co/api/models/{model_id}/tree/{quote(revision, safe='') if revision else 'main'}"
        if headers is None:
            headers = {}

        data: list[dict[str, Any]] = []
        async with ClientSession() as session, session.get(url, headers=headers) as response:
            if response.status != 200:
                body = await response.text()
                msg = f"Cannot download file from {url}, get status code {response.status}, {body}"
                raise HttpClientError(message=msg, status_code=response.status, headers=response.headers, body=body)
            data = await response.json()
        # If we find repo with folder we should add support for it.
        return [
            {"oid": item["oid"], "size": int(item["size"]), "path": item["path"]}
            for item in data
            if item.get("type") == "file" and item.get("path")
        ]

    async def download(
        self,
        url: str,
        model_dir: Path,
        temp_dir: Path,
        filename: str | None = None,  # noqa: ARG002
        revision: str | None = None,
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model."""
        url_parsed = urlparse(url)
        model_id = urlunparse(url_parsed._replace(query=""))
        if model_id.startswith("http"):
            match = re.search(self.huggingface_url_pattern, url)
            if match:
                model_id = match.group(1)

        try:
            files = await self.get_files(model_id, revision, headers=self.headers)
        except HttpClientError as e:
            if e.status_code == 401 or (e.status_code == 404 and e.headers.get("X-Error-Code") == "RepoNotFound"):
                # HF hides whether a repo exists from a caller without access: 401 (no or invalid token) and
                # 404 RepoNotFound (valid token without access, or no such repo) can't be told apart.
                error = HfRepoAccessError(model_id, revision, HfErrorKind.NO_ACCESS, authenticated=bool(self.headers))
                raise HTTPException(404, str(error)) from e
            self._raise_http_error(e, f"https://huggingface.co/{model_id}")
        yield PreDownloadPacket(sum(file["size"] for file in files))
        for file in files:
            whole_url = f"https://huggingface.co/{model_id}/resolve/{quote(revision, safe='') if revision else 'main'}/{file['path']}"
            try:
                async for packet in Utils.ensure_model_downloaded(
                    whole_url, model_dir, temp_dir, file["path"], self.headers, expected_size=file["size"]
                ):
                    if not isinstance(packet, PreDownloadPacket):
                        yield packet
            except HttpClientError as e:
                self._raise_http_error(e, f"https://huggingface.co/{model_id}")

        yield SuccessDownloadPacket(model_dir)


class HuggingFaceModelDownloader(BaseDownloader):
    header: dict[str, str]

    def __init__(self, key: str):
        self.headers = Utils.create_bearer_header(key)
        self.error_msg_modifiers = [
            (
                "Invalid credentials in Authorization header",
                "This model need HuggingFace Token to download. "
                "Setup DF_HUGGING_FACE_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            ),
            (
                "is restricted. You must have access to it and be authenticated to access it. Please log in.",
                "is restricted. "
                "This model need HuggingFace Token to download. "
                "Account also need access to this project. Check project site for rules approve.{MODEL_URL} "
                "After that setup DF_HUGGING_FACE_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            ),
            (
                "is restricted and you are not in the authorized list.",
                "is restricted and you are not in the authorized list. "
                "Account with your DF_HUGGING_FACE_TOKEN env doesn't have access to this model.{MODEL_URL}",
            ),
        ]

    def check_url(self, url: str) -> bool:
        """Check is url handled by this downloader: a single Hugging Face file (`.../resolve/...`) or a `.gguf` URL."""
        return bool(_HF_FILE_URL.match(url) or (url.startswith("https://huggingface.co/") and ".gguf" in url))

    async def download(
        self,
        url: str,
        model_dir: Path,
        temp_dir: Path,
        filename: str | None = None,
        revision: str | None = None,  # noqa: ARG002
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model."""
        url_parsed = urlparse(url)
        url_without_query = urlunparse(url_parsed._replace(query=""))
        try:
            async for packet in Utils.ensure_model_downloaded(url_without_query, model_dir, temp_dir, filename, self.headers):
                yield packet
        except HttpClientError as e:
            match = re.match(r"(https://huggingface\.co/[^/]+/[^/]+)", url_without_query)
            self._raise_http_error(e, match.group(1) if match else None)


class CivitaiModelDownloader(BaseDownloader):
    token: str

    def __init__(self, token: str):
        self.token = token
        self.error_msg_modifiers = [
            (
                "The creator of this asset requires you to be logged in to download it",
                "Setup DF_CIVITAI_TOKEN env in enviromental variables to download this model. "
                "if token is set up probably is wrong or expired.",
            )
        ]

    def check_url(self, url: str) -> bool:
        """Check is url handled by this downloader."""
        return url.startswith("https://civitai.com/")

    def add_token_to_url(self, url: str) -> str:
        """Add token to url."""
        return Utils.add_url_parameter_if_missing(url, "token", self.token)

    async def download(
        self,
        url: str,
        model_dir: Path,
        temp_dir: Path,
        filename: str | None = None,
        revision: str | None = None,  # noqa: ARG002
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model."""
        try:
            async for packet in Utils.ensure_model_downloaded(self.add_token_to_url(url), model_dir, temp_dir, filename):
                yield packet
        except HttpClientError as e:
            self._raise_http_error(e)


class AdapterRegistryDownloader(BaseDownloader):
    """Downloader for adapter registry with Bearer token authentication.

    Not registered in `ModelDownloader.custom_downloaders` - built ad hoc and `.download()` called directly.
    """

    def __init__(self, secret: str):
        self.headers = Utils.create_bearer_header(secret)
        self.error_msg_modifiers = [
            (
                "401",
                "Adapter registry authentication failed. Check the adapter_registry_secret setting "
                "(Settings page or PUT /admin/config). If set, it may be wrong.",
            ),
        ]

    def check_url(self, url: str) -> bool:  # noqa: ARG002
        """Check is url handled by this downloader."""
        return False

    async def download(
        self,
        url: str,
        model_dir: Path,
        temp_dir: Path,
        filename: str | None = None,
        revision: str | None = None,  # noqa: ARG002
    ) -> AsyncGenerator[DownloadPacket]:
        """Download adapter directly from the given URL using Bearer token authentication."""
        filename_out = filename if filename is not None else url.split("/")[-1].split("?")[0]
        local_path = model_dir / filename_out

        if local_path.exists():
            yield SuccessDownloadPacket(local_path, filename_out)
            return

        temp_path = temp_dir / str(uuid4())
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            async for packet in download_file(url, temp_path, self.headers):
                yield packet
        except HttpClientError as e:
            if temp_path.exists():
                temp_path.unlink()
            self._raise_http_error(e)
        except Exception as e:
            if temp_path.exists():
                temp_path.unlink()
            if (http_error := download_error_to_http(e)) is not None:
                logger.exception(f"Exception while downloading {url}")
                raise http_error from e
            raise

        if not temp_path.exists() or temp_path.stat().st_size == 0:
            if temp_path.exists():
                temp_path.unlink()
            msg = f"Downloaded adapter file is missing or empty: {url}"
            raise RuntimeError(msg)

        local_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.rename(local_path)
        yield SuccessDownloadPacket(local_path, filename_out)


class ModelDownloader:
    temp_dir: Path
    standard_downloader: StandardModelDownloader
    custom_downloaders: list[BaseDownloader]

    def __init__(self, config: AppSettings):
        self.create_downloaders(config)

    def create_downloaders(self, config: AppSettings) -> None:
        """Create downloaders."""
        self.temp_dir: Path = config.get_storage_dir() / "temp"
        self.standard_downloader = StandardModelDownloader()
        self.custom_downloaders: list[BaseDownloader] = [
            HuggingFaceRepoDownloader(self.get_hugging_face_token(config)),
            HuggingFaceModelDownloader(self.get_hugging_face_token(config)),
            CivitaiModelDownloader(self.get_civitai_token(config)),
        ]
        self.hugging_face_repo_with_blobs_downloader = HuggingFaceRepoWithBlobsDownloader(
            self.get_hugging_face_token(config),
            self.temp_dir,
        )

    async def download(
        self, url: str, model_dir: Path, filename: str | None = None, revision: str | None = None
    ) -> AsyncGenerator[DownloadPacket]:
        """Download model."""
        specified_downloader = self.standard_downloader
        for downloader in self.custom_downloaders:
            if downloader.check_url(url):
                specified_downloader = downloader

        logger.debug("ModelDownloader.download: url=%s, selected=%s", url, type(specified_downloader).__name__)
        progress = Progress(0)
        last_logged_percentage = 0.0
        async for packet in specified_downloader.download(url, model_dir, self.temp_dir, filename, revision):
            if isinstance(packet, PreDownloadPacket) and packet.file_bytes_size:
                progress.set_max_value(packet.file_bytes_size)
            elif isinstance(packet, DownloadedPacket) and progress.max:
                progress.add_to_actual_value(packet.downloaded_bytes_size)
                percentage = progress.get_percentage()
                if percentage - last_logged_percentage >= _PROGRESS_LOG_STEP:
                    logger.info("Downloading %s: %.0f%%", url, percentage * 100)
                    last_logged_percentage = percentage
            elif isinstance(packet, SuccessDownloadPacket):
                logger.info("Downloaded %s", url)
            yield packet

    def get_hugging_face_token(self, config: AppSettings) -> str:
        """Return Hugging Face Key."""
        return config.hugging_face_token.get_secret_value()

    def get_civitai_token(self, config: AppSettings) -> str:
        """Return Civitai Face Key."""
        return config.civitai_token.get_secret_value()


async def track_download_progress(
    stream: Stream[StreamChunk],
    packets: AsyncIterator[DownloadPacket],
    progress: Progress,
    *,
    emit_on_every_packet: bool = False,
    require_known_size: bool = False,
) -> AsyncGenerator[DownloadPacket]:
    """Emit `download` progress events for a downloader's packets and yield every packet unchanged.

    The starting event is sent before the first packet. The final event, and `SuccessDownloadPacket` handling, are left to the caller.
    `emit_on_every_packet` sends an event after each packet, not only after downloaded bytes.
    `require_known_size` counts bytes only while `progress` has a total, so an unknown size never shows as 100%.
    """
    stream.emit(StreamChunkProgress(type="progress", stage="download", value=0, data={}))
    async for packet in packets:
        counted = False
        if isinstance(packet, PreDownloadPacket):
            if packet.file_bytes_size:
                progress.set_max_value(packet.file_bytes_size)
        elif isinstance(packet, DownloadedPacket) and packet.downloaded_bytes_size != 0 and (progress.max or not require_known_size):
            progress.add_to_actual_value(packet.downloaded_bytes_size)
            counted = True
        if counted or emit_on_every_packet:
            stream.emit(StreamChunkProgress(type="progress", stage="download", value=progress.get_percentage(), data=progress.to_data()))
        yield packet
