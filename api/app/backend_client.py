"""调度端 -> NumPy 后端的 HTTP 客户端。"""
from __future__ import annotations

from typing import Any

import httpx


class BackendClient:
    def __init__(self, base_url: str, timeout: float) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )
        self.base_url = base_url

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def submit_group(
        self,
        group_id: str,
        batch_id: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        resp = await self._client.post(
            "/groups",
            json={"group_id": group_id, "batch_id": batch_id, "items": items},
        )
        resp.raise_for_status()
        return resp.json()

    async def get_group(self, group_id: str) -> dict[str, Any]:
        resp = await self._client.get(f"/groups/{group_id}")
        resp.raise_for_status()
        return resp.json()

    async def list_groups(
        self,
        batch_id: str | None = None,
        status: str | None = None,
        include_vectors: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"include_vectors": str(include_vectors).lower()}
        if batch_id is not None:
            params["batch_id"] = batch_id
        if status is not None:
            params["status"] = status
        resp = await self._client.get("/groups", params=params)
        resp.raise_for_status()
        return resp.json()
