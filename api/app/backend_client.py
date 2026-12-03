"""调度端 -> NumPy 后端的 HTTP 客户端。"""
from __future__ import annotations

from typing import Any

import httpx


class GroupNotFound(Exception):
    """后端返回 404：该分组既不在台账中，也未被台账淘汰策略保留。

    与传输层错误区分开：调度端遇到它说明结果已经不可取回，必须终止
    等待并给出明确结论，而不是无限重试。
    """

    def __init__(self, group_id: str) -> None:
        self.group_id = group_id
        super().__init__(f"backend group {group_id} not found")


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
        if resp.status_code == 404:
            raise GroupNotFound(group_id)
        resp.raise_for_status()
        return resp.json()

    async def get_groups_meta(self, group_ids: list[str]) -> dict[str, dict[str, Any]]:
        """查询一批分组的状态（不取向量），用于把批号状态与后端同步。"""
        results: dict[str, dict[str, Any]] = {}
        for group_id in group_ids:
            try:
                record = await self.get_group(group_id)
            except GroupNotFound:
                results[group_id] = {"group_id": group_id, "status": "lost"}
                continue
            results[group_id] = {
                "group_id": group_id,
                "status": record.get("status"),
                "padded_total_frames": record.get("padded_total_frames"),
                "limit": record.get("limit"),
                "acked": record.get("acked", False),
            }
        return results

    async def ack_group(self, group_id: str) -> dict[str, Any]:
        """确认收妥分组结果；收妥后后端才可能把该记录作为历史淘汰。"""
        resp = await self._client.post(f"/groups/{group_id}/ack")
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
