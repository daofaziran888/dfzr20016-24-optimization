"""意图预测领域服务：TF-IDF 文本分类 + 置信度阈值 + 低置信度转人工复核。

每一轮预测独立成行并通过「关联凭据 + 咨询编号 + 处理轮次」锚定咨询受理：
- start_round 先落一条「运算中」记录，初始预测未返回时前端也能定位到该轮；
- complete_round 仅回填本轮自己的记录，任何后返回的轮次都不覆盖其他轮次；
- 置信度分数与候选快照在行内冻结，后续重估不改变历史轮次。
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from json import dumps
from math import log, sqrt
import re
from typing import Any

from app.services.base import BaseModuleService
from app.store import store


def _tokenize(text: str) -> Counter:
    """中文按 bigram 切词，英文按单词切词。"""
    chunks = re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text.lower())
    tokens: Counter = Counter()
    for chunk in chunks:
        if chunk.isascii() or len(chunk) == 1:
            tokens[chunk] += 1
        else:
            for i in range(len(chunk) - 1):
                tokens[chunk[i : i + 2]] += 1
    return tokens


def _tfidf_vector(counts: Counter, doc_count: int, freq: Counter) -> dict[str, float]:
    return {
        t: (1 + log(n)) * (1 + log((1 + doc_count) / (1 + freq[t])))
        for t, n in counts.items()
    }


def _cosine_sim(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(v * b.get(t, 0) for t, v in a.items())
    na = sqrt(sum(v * v for v in a.values()))
    nb = sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _get_threshold(param_name: str, default: float) -> float:
    """从阈值配置模块读取配置值，未配置时使用默认值。"""
    for row in store.rows("threshold"):
        if row.get("参数名称") == param_name and row.get("status") == "已确认":
            try:
                return float(row.get("当前阈值", default))
            except (ValueError, TypeError):
                return default
    return default


class IntentPredictService(BaseModuleService):
    MODULE = "intent_predict"
    ENTITY = "预测结果"
    OPERATION_TERM = "确认预测"
    ACTION_HOLD = None
    LIST_FIELDS = [
        "原始咨询", "预测分类", "置信度分数", "预测时间", "登记编号",
        "关联凭据", "咨询编号", "处理轮次", "轮次类型", "预测状态",
        "候选快照", "关联复核编号", "负责人", "生效版本", "备注说明",
    ]
    # 关联字段用于精确检索，不参与人工录入必填校验。
    REQUIRED_FIELDS = ["原始咨询", "预测分类", "置信度分数"]
    STATUS_ORDER = ["草稿", "待确认", "已确认", "已撤回"]
    ACTION_RULES = {"确认预测": "已确认", "提交确认": "待确认", "撤回记录": "已撤回"}
    NEGATIVE_ACTIONS = ["撤回记录"]
    # 按关联字段检索时要求精确匹配，避免同文咨询串数据。
    EXACT_FILTER_FIELDS = {"关联凭据", "咨询编号", "关联复核编号", "轮次类型", "预测状态"}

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
        # 同一咨询的轮次按轮次序排列，历史轮次不被后来者顶掉。
        rows.sort(key=lambda row: (str(row.get("关联凭据", "")), int(row.get("处理轮次", 0))))
        total = len(rows)
        start = (page - 1) * size
        return rows[start:start + size], total

    def find_by_credential(self, credential: str) -> list[dict[str, Any]]:
        return sorted(
            (
                row for row in store.rows(self.MODULE)
                if row.get("关联凭据") == credential
            ),
            key=lambda row: int(row.get("处理轮次", 0)),
        )

    def find_by_inquiry_no(self, inquiry_no: str) -> list[dict[str, Any]]:
        """按咨询编号查询该受理的原始预测与后来重估，不用同文文本反查。"""
        return sorted(
            (
                row for row in store.rows(self.MODULE)
                if row.get("咨询编号") == inquiry_no
            ),
            key=lambda row: int(row.get("处理轮次", 0)),
        )

    def start_round(
        self, inquiry: dict[str, Any], round_type: str, round_no: int | None = None
    ) -> dict[str, Any]:
        """先落一条「运算中」的轮次记录，使结论未返回时也能凭凭据定位本轮。

        round_no 缺省时在写事务内按同凭据已有轮次原子递增，
        避免并发重估分配出相同轮次号。
        """
        with store.edit(self.MODULE):
            rows = store.rows(self.MODULE)
            credential = inquiry.get("关联凭据", "")
            if round_no is None:
                round_no = max(
                    (int(row.get("处理轮次", 0)) for row in rows
                     if row.get("关联凭据") == credential),
                    default=0,
                ) + 1
            pred_id = max((int(row.get("id", 0)) for row in rows), default=0) + 1
            row = {
                "id": pred_id,
                "原始咨询": inquiry.get("咨询内容", ""),
                "预测分类": "",
                "置信度分数": "",
                "预测时间": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "登记编号": f"INTE-{pred_id:04d}",
                "关联凭据": credential,
                "咨询编号": inquiry.get("受理编号", ""),
                "处理轮次": round_no,
                "轮次类型": round_type,
                "预测状态": "运算中",
                "候选快照": "[]",
                "关联复核编号": "",
                "负责人": inquiry.get("负责人", ""),
                "生效版本": "v1.0",
                "备注说明": f"{round_type} 咨询{inquiry.get('受理编号', '')} 第{round_no}轮",
                "status": "草稿",
                "pending": True,
                "abnormal": False,
            }
            rows.append(row)
            return dict(row)

    def complete_round(self, pred_id: int, result: dict[str, Any]) -> dict[str, Any]:
        """结论返回后只回填本轮记录；若轮次已结束则拒绝再次写入，防止乱序覆盖。"""
        with store.edit(self.MODULE):
            row = store.find(self.MODULE, pred_id)
            if row is None:
                raise ValueError(f"预测结果 {pred_id} 不存在")
            if row.get("预测状态") != "运算中":
                raise ValueError(
                    f"第{row.get('处理轮次')}轮已有结论，不能被另一轮结果覆盖"
                )
            row["预测分类"] = str(result.get("预测分类") or "未分类")
            row["置信度分数"] = str(result.get("置信度分数", 0))
            row["候选快照"] = dumps(self._snapshot_candidates(result), ensure_ascii=False)
            row["预测状态"] = "待复核" if result.get("需人工复核") else "已完成"
            row["abnormal"] = bool(result.get("需人工复核"))
            row["备注说明"] = (
                f"{row.get('轮次类型', '预测')} 咨询{row.get('咨询编号', '')} "
                f"第{row.get('处理轮次')}轮"
                + (" | 需人工复核" if result.get("需人工复核") else "")
            )
            return dict(row)

    @staticmethod
    def _snapshot_candidates(result: dict[str, Any]) -> list[dict[str, Any]]:
        """冻结当时的候选：首选分类、分数、备选分类与参考样本，供历史判断原样回放。"""
        candidates = [{
            "预测分类": str(result.get("预测分类") or "未分类"),
            "置信度分数": result.get("置信度分数", 0),
            "参考样本": result.get("参考样本"),
        }]
        runner_up = result.get("备选分类")
        if runner_up:
            candidates.append({
                "预测分类": str(runner_up),
                "置信度分数": result.get("备选分数", 0),
                "参考样本": None,
            })
        return candidates

    def predict_intent(self, text: str) -> dict[str, Any]:
        """对咨询文本执行 TF-IDF 意图分类，返回预测分类、置信度分数、参考样本。"""
        text = text.strip()
        if len(text) < 2:
            return {
                "预测分类": None, "置信度分数": 0.0, "参考样本": None,
                "需人工复核": True, "备选分类": None, "备选分数": 0.0,
            }

        # 收集所有已确认的意图类别及其关键词
        categories = [
            row for row in store.rows("category")
            if row.get("status") == "已确认" and row.get("启用状态") == "已启用"
        ]
        if not categories:
            return {
                "预测分类": None, "置信度分数": 0.0, "参考样本": None,
                "需人工复核": True, "备选分类": None, "备选分数": 0.0,
            }

        # 收集已确认关键词库
        keywords = [
            row for row in store.rows("keyword_lib")
            if row.get("status") == "已确认"
        ]

        # 构建类别→关键词映射
        cat_keywords: dict[str, list[str]] = {}
        for cat in categories:
            cat_name = cat.get("类别名称", "")
            if cat_name not in cat_keywords:
                cat_keywords[cat_name] = []
            kw_set_raw = cat.get("关键词集", "")
            if kw_set_raw:
                cat_keywords[cat_name].extend(
                    [kw.strip() for kw in kw_set_raw.split(",") if kw.strip()]
                )
        for kw in keywords:
            cat_name = kw.get("所属类别", "")
            if cat_name in cat_keywords:
                cat_keywords[cat_name].append(kw.get("关键词", ""))

        # 构建训练样本：每个类别的关键词作为文档
        examples: list[tuple[str, str]] = []
        for cat_name, kw_list in cat_keywords.items():
            for kw_text in kw_list:
                if kw_text:
                    examples.append((cat_name, kw_text))

        # 添加已确认的标注数据作为训练样本
        for row in store.rows("label_tool"):
            if row.get("status") == "已确认":
                label = row.get("标注类别")
                raw_text = row.get("原始文本")
                if label and raw_text:
                    examples.append((label, raw_text))

        # 添加 human_review 已确认的修正记录（反馈回流）
        for row in store.rows("human_review"):
            if row.get("status") == "已确认":
                corrected = row.get("人工判定")
                original_pred = row.get("原预测分类")
                reason = row.get("修正原因", "")
                if corrected and original_pred != corrected:
                    examples.append((corrected, reason))

        if not examples:
            return {
                "预测分类": None, "置信度分数": 0.0, "参考样本": None,
                "需人工复核": True, "备选分类": None, "备选分数": 0.0,
            }

        # TF-IDF 计算
        documents = [_tokenize(sample) for _, sample in examples]
        freq = Counter()
        for doc in documents:
            freq.update(doc)
        doc_count = len(documents)

        query_vec = _tfidf_vector(_tokenize(text), doc_count, freq)
        doc_vecs = [_tfidf_vector(doc, doc_count, freq) for doc in documents]

        scores: dict[str, tuple[float, str]] = {}
        for (label, sample), vec in zip(examples, doc_vecs):
            sim = _cosine_sim(query_vec, vec)
            if label not in scores or sim > scores[label][0]:
                scores[label] = (sim, sample)

        ranked = sorted(scores, key=lambda lbl: scores[lbl][0], reverse=True)
        if not ranked:
            return {
                "预测分类": None, "置信度分数": 0.0, "参考样本": None,
                "需人工复核": True, "备选分类": None, "备选分数": 0.0,
            }

        best_label = ranked[0]
        best_score, best_sample = scores[best_label]
        runner_up_score = scores[ranked[1]][0] if len(ranked) > 1 else 0.0

        # 从阈值配置读取判断标准
        min_conf = _get_threshold("min_confidence", 0.15)
        margin = _get_threshold("confidence_margin", 0.05)
        certain = best_score >= min_conf and best_score - runner_up_score >= margin

        return {
            "预测分类": best_label if certain else f"{best_label}(低置信度)",
            "置信度分数": round(best_score, 4),
            "参考样本": best_sample,
            "需人工复核": not certain,
            "备选分类": ranked[1] if len(ranked) > 1 else None,
            "备选分数": round(runner_up_score, 4) if len(ranked) > 1 else 0.0,
        }

    def compute_model_stats(self) -> dict[str, Any]:
        """基于已确认的预测结果和人工复核计算模型统计数据。"""
        predictions = [
            row for row in store.rows("intent_predict")
            if row.get("status") == "已确认"
        ]
        reviews = [
            row for row in store.rows("human_review")
            if row.get("status") == "已确认"
        ]

        total = len(predictions)
        reviewed = len(reviews)
        correct = sum(
            1 for pred in predictions
            if any(
                rev.get("关联预测编号") == pred.get("登记编号") and
                rev.get("原预测分类") == rev.get("人工判定")
                for rev in reviews
            )
        )

        return {
            "total_predictions": total,
            "reviewed_count": reviewed,
            "correct_count": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
            "review_ratio": round(reviewed / total, 4) if total else 0.0,
        }
