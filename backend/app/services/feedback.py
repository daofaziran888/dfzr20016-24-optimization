"""用户反馈领域服务：受理用户对分类结果的反馈，反馈数据用于优化意图预测模型。"""
from __future__ import annotations

from datetime import date
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class FeedbackService(BaseModuleService):
    MODULE = "feedback"
    ENTITY = "反馈记录"
    OPERATION_TERM = "受理反馈"
    ACTION_HOLD = None
    LIST_FIELDS = ["关联咨询", "反馈类型", "反馈日期", "处理状态", "登记编号", "负责人", "生效版本", "备注说明"]
    REQUIRED_FIELDS = ["关联咨询", "反馈类型", "反馈日期"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"受理反馈": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]
    VALID_FEEDBACK_TYPES = ["分类错误", "满意度差", "响应慢", "其他"]

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing
        feedback_type = str(values.get("反馈类型", ""))
        if feedback_type not in self.VALID_FEEDBACK_TYPES:
            return None, [f"反馈类型需为: {', '.join(self.VALID_FEEDBACK_TYPES)}"]
        rows = store.rows(self.MODULE)
        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["反馈日期"] = entry.get("反馈日期") or date.today().strftime("%Y-%m-%d")
        entry["处理状态"] = entry.get("处理状态", "待处理")
        entry["登记编号"] = entry.get("登记编号") or f"FEED-{entry['id']:04d}"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = feedback_type == "分类错误"
        rows.append(entry)
        return entry, []

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        """重写以分离本模块修改和跨模块写。"""
        with store.edit(self.MODULE):
            entry, msg = self._run_action_core(entry_id, action)
        if entry and action == "受理反馈" and entry.get("反馈类型") == "分类错误":
            self._create_review_for_feedback(entry)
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

        if action == "受理反馈":
            entry["处理状态"] = "已处理"
            entry["status"] = "已确认"
            entry["pending"] = False
            return entry, f"{self.ENTITY}已受理"

        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return entry, f"{self.ENTITY}已{action}"

    def _create_review_for_feedback(self, feedback: dict[str, Any]) -> None:
        """分类错误反馈自动创建人工复核任务；能定位咨询时一并落档关联凭据与受理身份。"""
        inquiry_no = feedback.get("关联咨询", "")
        inquiry = next(
            (row for row in store.rows("inquiry")
             if row.get("受理编号") == inquiry_no or row.get("登记编号") == inquiry_no),
            None,
        )
        with store.edit("human_review"):
            review_rows = store.rows("human_review")
            rev_id = max((int(row.get("id", 0)) for row in review_rows), default=0) + 1
            review_rows.append({
                "id": rev_id,
                "原预测分类": "待确认",
                "人工判定": "",
                "修正原因": f"用户反馈分类错误: {inquiry_no}",
                "复核人": "",
                "登记编号": f"HUMA-{rev_id:04d}",
                "关联凭据": inquiry.get("关联凭据", "") if inquiry else "",
                "咨询编号": inquiry_no,
                "受理身份": inquiry.get("受理编号", "") if inquiry else "",
                "关联预测编号": "",
                "处理轮次": inquiry.get("处理轮次", 1) if inquiry else 1,
                "负责人": feedback.get("负责人", ""),
                "生效版本": "v1.0",
                "备注说明": f"来源: 用户反馈 FEED-{feedback['id']:04d}",
                "status": "草稿",
                "pending": True,
                "abnormal": True,
            })

    def get_feedback_stats(self) -> dict[str, int]:
        stats: dict[str, int] = {t: 0 for t in self.VALID_FEEDBACK_TYPES}
        for row in store.rows(self.MODULE):
            ft = row.get("反馈类型", "")
            if ft in stats:
                stats[ft] += 1
        return stats