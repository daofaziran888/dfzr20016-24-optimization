"""人工复核领域服务：低置信度预测转人工判定，修正结果回流到分类反馈训练。

复核记录携带咨询关联凭据与受理身份：
- 提交复核时核对关联凭据仍指向同一笔受理，防止把已接的人工办理挂到另一轮预测；
- 复核只绑定创建它的那一轮预测（关联预测编号），后返回的重估不转移本复核；
- 修正回流仅在身份核验通过后执行。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class HumanReviewService(BaseModuleService):
    MODULE = "human_review"
    ENTITY = "复核记录"
    OPERATION_TERM = "提交复核"
    ACTION_HOLD = None
    LIST_FIELDS = [
        "原预测分类", "人工判定", "修正原因", "复核人", "登记编号",
        "关联凭据", "咨询编号", "受理身份", "关联预测编号", "处理轮次",
        "负责人", "生效版本", "备注说明",
    ]
    REQUIRED_FIELDS = ["原预测分类", "人工判定", "修正原因"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"提交复核": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]
    # 关联字段精确匹配，复核凭据定位不做模糊包含。
    EXACT_FILTER_FIELDS = {"关联凭据", "咨询编号", "受理身份", "关联预测编号", "处理轮次"}

    def list_entries(
        self,
        *,
        filters: dict[str, str] | None = None,
        keyword: str | None = None,
        status: str | None = None,
        page: int = 1,
        size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        rows = list(store.rows(self.MODULE))
        for field, expected in (filters or {}).items():
            if field in self.LIST_FIELDS:
                if field in self.EXACT_FILTER_FIELDS:
                    rows = [row for row in rows if str(row.get(field, "")) == expected]
                else:
                    rows = [
                        row for row in rows
                        if expected.casefold() in str(row.get(field, "")).casefold()
                    ]
        if keyword and self.LIST_FIELDS:
            field = self.LIST_FIELDS[0]
            rows = [row for row in rows if keyword.casefold() in str(row.get(field, "")).casefold()]
        if status:
            rows = [row for row in rows if row.get("status") == status]
        total = len(rows)
        start = (page - 1) * size
        return rows[start:start + size], total

    def find_by_credential(self, credential: str) -> list[dict[str, Any]]:
        """按咨询关联凭据取回该受理的全部复核，重估完成与否都能打开原复核。"""
        return [
            row for row in store.rows(self.MODULE)
            if row.get("关联凭据") == credential
        ]

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """重写 run_action，将本模块修改与跨模块反馈分开。"""
        with store.edit(self.MODULE):
            entry, msg = self._run_action_core(entry_id, action)
        if entry and action == "提交复核" and entry.get("人工判定") != entry.get("原预测分类"):
            self._feedback_to_label_training(entry)
        return entry, msg

    def _run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        return self._run_action_core(entry_id, action)

    def _run_action_core(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        entry = store.find(self.MODULE, entry_id)
        if entry is None:
            return None, f"{self.ENTITY} {entry_id} 不存在"
        target = self.ACTION_RULES.get(action)
        if target is None:
            return None, f"动作「{action}」不在可执行范围内"

        if action == "提交复核":
            identity_msg = self._verify_identity(entry)
            if identity_msg:
                return None, identity_msg
            if entry.get("人工判定") != entry.get("原预测分类"):
                entry["abnormal"] = True
            else:
                entry["abnormal"] = False
            entry["复核人"] = entry.get("复核人") or entry.get("负责人", "系统")
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}已{action}"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _verify_identity(self, review: dict[str, Any]) -> str:
        """核对咨询关联凭据对应的受理身份；不一致时拒绝把办理转挂到别的受理/轮次。

        新流程（咨询登记自动转复核）必带关联凭据并强制核验；
        历史/反馈来源的旧数据没有凭据时走兼容路径，不再放宽带凭据记录的核验。
        """
        credential = review.get("关联凭据", "")
        if not credential:
            linked_no = review.get("关联预测编号", "")
            if linked_no and not any(
                row.get("登记编号") == linked_no for row in store.rows("intent_predict")
            ):
                return f"关联预测 {linked_no} 不存在，请重新核对"
            return ""
        inquiry = next(
            (row for row in store.rows("inquiry") if row.get("关联凭据") == credential),
            None,
        )
        if inquiry is None:
            return f"关联凭据 {credential} 找不到对应受理，不能提交复核"
        if review.get("受理身份") and review.get("受理身份") != inquiry.get("受理编号"):
            return (
                f"受理身份不一致：复核指向 {review.get('受理身份')}，"
                f"凭据对应 {inquiry.get('受理编号')}，请重新核对"
            )
        linked_no = review.get("关联预测编号", "")
        if linked_no:
            linked = next(
                (row for row in store.rows("intent_predict")
                 if row.get("登记编号") == linked_no),
                None,
            )
            if linked is None:
                return f"关联预测 {linked_no} 不存在，请重新核对"
            if linked.get("关联凭据") != credential:
                return (
                    f"关联预测 {linked_no} 不属于凭据 {credential} 的受理，"
                    "不能把已接办理转成另一轮预测"
                )
        return ""

    def _feedback_to_label_training(self, review: dict[str, Any]) -> None:
        """复核修正结果回流到标注工具（在 edit 上下文外）。"""
        with store.edit("label_tool"):
            label_rows = store.rows("label_tool")
            label_id = max((int(row.get("id", 0)) for row in label_rows), default=0) + 1
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            label_rows.append({
                "id": label_id,
                "原始文本": review.get("修正原因", ""),
                "标注类别": review.get("人工判定", ""),
                "标注人员": review.get("复核人", "系统反馈"),
                "标注日期": now,
                "登记编号": f"LABE-{label_id:04d}",
                "负责人": review.get("负责人", ""),
                "生效版本": review.get("生效版本", "v1.0"),
                "备注说明": f"来源：复核修正 HUMA-{review['id']:04d}",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })
