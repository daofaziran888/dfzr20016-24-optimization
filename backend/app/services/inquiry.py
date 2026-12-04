"""咨询登记领域服务：受理客服咨询，自动触发意图预测，启动全链路处理。

关联稳定性约定：
- 每条咨询受理时生成唯一「关联凭据」（REF），受理编号沿用登记编号（INQU）。
- 预测、复核均通过关联凭据/咨询编号/处理轮次关联，不再依赖咨询文本。
- 同一关联凭据补发登记请求时幂等返回原受理，不新增同文咨询、预测与复核。
- 重估作为新一轮预测独立落行，绝不覆盖初始预测及其人工复核。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


class InquiryService(BaseModuleService):
    MODULE = "inquiry"
    ENTITY = "咨询记录"
    OPERATION_TERM = "登记咨询"
    ACTION_HOLD = None
    LIST_FIELDS = [
        "用户编号", "咨询内容", "咨询渠道", "登记时间", "登记编号", "受理编号",
        "关联凭据", "处理轮次", "关联状态", "负责人", "生效版本", "备注说明",
    ]
    REQUIRED_FIELDS = ["用户编号", "咨询内容", "咨询渠道"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"登记咨询": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]

    def create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        """重写 create_entry：登记与幂等判断在同一 edit 上下文内，跨模块预测在上下文外。"""
        with store.edit(self.MODULE):
            entry, missing, fresh = self._create_entry_core(values)
        if entry and not missing and fresh:
            self._auto_predict(entry)
        return entry, missing

    def _create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        entry, missing, _ = self._create_entry_core(values)
        return entry, missing

    def _create_entry_core(
        self, values: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, list[str], bool]:
        missing = [f for f in self.REQUIRED_FIELDS if not str(values.get(f) or "").strip()]
        if missing:
            return None, missing, False
        rows = store.rows(self.MODULE)

        # 幂等：同一关联凭据补发登记请求，只取回原办理，不新增同文咨询与复核。
        credential = str(values.get("关联凭据") or "").strip()
        if credential:
            existing = next((row for row in rows if row.get("关联凭据") == credential), None)
            if existing is not None:
                return existing, [], False

        entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
        entry.update({field: values.get(field) for field in self.LIST_FIELDS})
        entry["登记时间"] = entry.get("登记时间") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        entry["登记编号"] = entry.get("登记编号") or f"INQU-{entry['id']:04d}"
        # 受理编号即本笔受理的身份句柄，与登记编号一致并随关联凭据贯穿预测与复核。
        entry["受理编号"] = entry.get("受理编号") or entry["登记编号"]
        entry["关联凭据"] = credential or f"REF-{entry['id']:06d}"
        entry["处理轮次"] = 1
        entry["关联状态"] = "待预测"
        entry["status"] = self.STATUS_ORDER[0]
        entry["pending"] = True
        entry["abnormal"] = False
        rows.append(entry)
        return entry, [], True

    def _auto_predict(self, inquiry: dict[str, Any]) -> None:
        """登记咨询后自动进行第 1 轮意图预测。在 edit 上下文外调用，可安全修改其他模块。"""
        from app.services.intent_predict import IntentPredictService
        text = inquiry.get("咨询内容", "")
        if not text:
            return
        predictor = IntentPredictService()
        pred_row = predictor.start_round(inquiry, round_no=1, round_type="初始预测")
        result = predictor.predict_intent(text)
        predictor.complete_round(pred_row["id"], result)
        pred_row = store.find("intent_predict", pred_row["id"])
        needs_review = bool(result.get("需人工复核"))

        if needs_review:
            self._create_review(inquiry, pred_row, result)

        with store.edit(self.MODULE):
            current = store.find(self.MODULE, inquiry["id"])
            current["关联状态"] = "待人工复核" if needs_review else "预测完成"

    def _create_review(
        self, inquiry: dict[str, Any], pred_row: dict[str, Any], result: dict[str, Any]
    ) -> None:
        """为初始预测创建人工复核，凭据与受理身份随复核一并落档。"""
        with store.edit("human_review"):
            review_rows = store.rows("human_review")
            rev_id = max((int(row.get("id", 0)) for row in review_rows), default=0) + 1
            review_rows.append({
                "id": rev_id,
                "原预测分类": str(pred_row.get("预测分类") or "未分类"),
                "人工判定": "",
                "修正原因": "低置信度自动转复核",
                "复核人": "",
                "登记编号": f"HUMA-{rev_id:04d}",
                "关联凭据": inquiry.get("关联凭据", ""),
                "咨询编号": inquiry.get("受理编号", ""),
                "受理身份": inquiry.get("受理编号", ""),
                "关联预测编号": pred_row.get("登记编号", ""),
                "处理轮次": 1,
                "负责人": inquiry.get("负责人", ""),
                "生效版本": "v1.0",
                "备注说明": f"咨询{inquiry.get('受理编号', '')}预测置信度不足，需人工复核",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            })
            review_code = f"HUMA-{rev_id:04d}"

        # 回填预测行的复核关联，仍只改第 1 轮自己的记录。
        with store.edit("intent_predict"):
            target = store.find("intent_predict", pred_row["id"])
            if target is not None:
                target["关联复核编号"] = review_code

    def reestimate(self, inquiry_id: int) -> dict[str, Any]:
        """对已受理咨询发起重估：新增一轮独立预测，不覆盖原预测、不触动原人工复核。"""
        inquiry = store.find(self.MODULE, inquiry_id)
        if inquiry is None:
            raise ValueError(f"咨询记录 {inquiry_id} 不存在")
        if inquiry.get("status") == "已撤回":
            raise ValueError("咨询已撤回，不能重新核算")

        from app.services.intent_predict import IntentPredictService
        predictor = IntentPredictService()
        # 轮次号在写事务内按同凭据轮次原子递增，并发重估不会撞号或覆盖。
        pred_row = predictor.start_round(inquiry, round_type="重估")
        result = predictor.predict_intent(inquiry.get("咨询内容", ""))
        predictor.complete_round(pred_row["id"], result)
        pred_row = store.find("intent_predict", pred_row["id"])

        with store.edit(self.MODULE):
            current = store.find(self.MODULE, inquiry_id)
            next_round = pred_row.get("处理轮次")
            current["处理轮次"] = next_round
            current["关联状态"] = f"已完成第{next_round}轮重估，原受理与原复核保持不变"

        return {
            "inquiry": store.find(self.MODULE, inquiry_id),
            "prediction": pred_row,
        }

    def trace(self, credential: str) -> dict[str, Any]:
        """按关联凭据返回受理身份、各轮预测（含原始分数与候选快照）与人工复核。"""
        from app.services.intent_predict import IntentPredictService
        from app.services.human_review import HumanReviewService
        inquiries = [
            row for row in store.rows(self.MODULE)
            if row.get("关联凭据") == credential
        ]
        if not inquiries:
            return {}
        inquiry = inquiries[0]
        predictions = IntentPredictService().find_by_credential(credential)
        reviews = HumanReviewService().find_by_credential(credential)
        return {
            "inquiry": inquiry,
            "identity": {
                "关联凭据": inquiry.get("关联凭据", ""),
                "受理编号": inquiry.get("受理编号", ""),
                "负责人": inquiry.get("负责人", ""),
            },
            "predictions": predictions,
            "reviews": reviews,
        }
