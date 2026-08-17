from __future__ import annotations

import json
import mimetypes
import re
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .errors import SubtitleStudioError
from .log import get_logger

logger = get_logger("subtitle_studio.api")


class ApiError(SubtitleStudioError):
    pass

def api_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    endpoint = endpoint.lstrip("/")
    if re.search(r"/v\d+(?:\.\d+)?$", base, flags=re.IGNORECASE):
        return f"{base}/{endpoint}"
    return f"{base}/v1/{endpoint}"


def _response_error(error: HTTPError) -> str:
    try:
        payload = json.loads(error.read().decode("utf-8", errors="replace"))
        detail = payload.get("error", {}).get("message")
        if detail:
            return str(detail)
    except (ValueError, AttributeError):
        pass
    return f"HTTP {error.code}: {error.reason}"


def post_json(
    url: str,
    payload: dict,
    api_key: str,
    timeout: int = 180,
) -> dict:
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "SubtitleStudio/0.1",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        logger.error("API 请求失败（HTTP %s）", error.code, exc_info=True)
        raise ApiError(_response_error(error)) from error
    except (URLError, TimeoutError) as error:
        logger.error("网络请求失败", exc_info=True)
        raise ApiError(f"网络请求失败：{error}") from error
    except (ValueError, KeyError) as error:
        logger.error("服务返回了无法解析的数据", exc_info=True)
        raise ApiError("服务返回了无法解析的数据。") from error


def post_multipart(
    url: str,
    fields: dict[str, str],
    file_field: str,
    file_path: str | Path,
    api_key: str,
    timeout: int = 600,
) -> dict:
    boundary = f"SubtitleStudio{uuid.uuid4().hex}"
    body = bytearray()

    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(str(value).encode("utf-8"))
        body.extend(b"\r\n")

    path = Path(file_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{path.name}"\r\n'
        ).encode()
    )
    body.extend(f"Content-Type: {mime_type}\r\n\r\n".encode())
    body.extend(path.read_bytes())
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())

    request = Request(
        url,
        data=bytes(body),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "SubtitleStudio/0.1",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        logger.error("转写 API 请求失败（HTTP %s）", error.code, exc_info=True)
        raise ApiError(_response_error(error)) from error
    except (URLError, TimeoutError) as error:
        logger.error("网络请求失败", exc_info=True)
        raise ApiError(f"网络请求失败：{error}") from error
    except ValueError as error:
        logger.error("转写服务返回了无法解析的数据", exc_info=True)
        raise ApiError("转写服务返回了无法解析的数据。") from error


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    temperature: float = 0,
) -> str:
    payload = post_json(
        api_url(base_url, "chat/completions"),
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        },
        api_key,
    )
    try:
        return str(payload["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as error:
        logger.error("接口响应中没有有效结果", exc_info=True)
        raise ApiError("接口响应中没有有效结果。") from error
