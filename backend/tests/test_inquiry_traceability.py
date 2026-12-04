"""关联稳定性测试：凭据幂等、并发同文隔离、轮次快照、复核身份核验。"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def isolated_store():
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as tf:
        db_path = tf.name
    os.environ["WORKBENCH_DB"] = db_path
    for mod in [k for k in list(sys.modules) if k.startswith("app")]:
        del sys.modules[mod]
    yield
    try:
        os.unlink(db_path)
    except OSError:
        pass
    triage = os.path.join(os.path.dirname(db_path), "triage.sqlite3")
    try:
        os.unlink(triage)
    except OSError:
        pass


def _seed_row(module: str, **fields):
    from app.store import store
    with store.edit(module):
        rows = store.rows(module)
        nid = max((int(r.get("id", 0)) for r in rows), default=0) + 1
        entry = {"id": nid, "pending": False, "abnormal": False}
        entry.update(fields)
        rows.append(entry)
    return nid


def _prepare_classifier(min_conf: str = "0.05", margin: str = "0.01"):
    _seed_row("category", 类别名称="播放体验", 关键词集="播放,视频,卡顿", 启用状态="已启用",
              status="已确认", 优先级="1", 登记编号="C1", 负责人="t",
              生效版本="v1", 备注说明="")
    _seed_row("keyword_lib", 关键词="视频播放", 所属类别="播放体验", status="已确认",
              匹配权重="2.0", 登记编号="K1", 添加日期="2026-11-29",
              负责人="t", 生效版本="v1", 备注说明="")
    _seed_row("threshold", 参数名称="min_confidence", 当前阈值=min_conf, status="已确认",
              生效时间="2026-11-29", 调整原因="test", 登记编号="T1",
              负责人="t", 生效版本="v1", 备注说明="")
    _seed_row("threshold", 参数名称="confidence_margin", 当前阈值=margin, status="已确认",
              生效时间="2026-11-29", 调整原因="test", 登记编号="T2",
              负责人="t", 生效版本="v1", 备注说明="")


def _register(text: str, channel: str, credential: str | None = None, owner: str = "客服A"):
    from app.services.inquiry import InquiryService
    values = {
        "用户编号": "USR-1", "咨询内容": text, "咨询渠道": channel,
        "负责人": owner, "关联凭据": credential or "",
    }
    entry, missing = InquiryService().create_entry(values)
    assert not missing
    return entry


class TestCredentialLinking:

    def test_concurrent_same_text_gets_independent_credentials(self, isolated_store):
        """Q41 在线客服与 Q42 电话客服并发登记同文，两笔受理与各自预测互不串数据。"""
        from app.store import store
        _prepare_classifier()
        text = "视频播放一直卡顿怎么办"

        q41 = _register(text, "在线客服", credential="REF-Q41", owner="客服Q41")
        q42 = _register(text, "电话客服", credential="REF-Q42", owner="客服Q42")

        assert q41["id"] != q42["id"]
        assert q41["关联凭据"] == "REF-Q41"
        assert q42["关联凭据"] == "REF-Q42"
        assert q41["受理编号"] != q42["受理编号"]

        preds_41 = [r for r in store.rows("intent_predict") if r.get("关联凭据") == "REF-Q41"]
        preds_42 = [r for r in store.rows("intent_predict") if r.get("关联凭据") == "REF-Q42"]
        assert len(preds_41) == 1 and len(preds_42) == 1
        assert preds_41[0]["咨询编号"] == q41["受理编号"]
        assert preds_42[0]["咨询编号"] == q42["受理编号"]
        # 同文不再成为关联依据：按文本反查会同时命中两条，按凭据各自唯一。
        text_hits = [r for r in store.rows("intent_predict") if r["原始咨询"] == text]
        assert len(text_hits) == 2

    def test_replayed_request_returns_original_handling_only(self, isolated_store):
        """页面补发同一登记请求（同凭据），只取原办理，不新增同文咨询、预测与复核。"""
        from app.services.inquiry import InquiryService
        from app.store import store
        _prepare_classifier(min_conf="0.99", margin="0.90")  # 强制低置信度转复核

        first = _register("视频播放一直卡顿怎么办", "在线客服", credential="REF-DUP")
        before_inq = len(store.rows("inquiry"))
        before_pred = len(store.rows("intent_predict"))
        before_rev = len(store.rows("human_review"))

        again, missing = InquiryService().create_entry({
            "用户编号": "USR-1", "咨询内容": "视频播放一直卡顿怎么办",
            "咨询渠道": "在线客服", "负责人": "客服Q41", "关联凭据": "REF-DUP",
        })
        assert not missing
        assert again["id"] == first["id"]
        assert len(store.rows("inquiry")) == before_inq
        assert len(store.rows("intent_predict")) == before_pred
        assert len(store.rows("human_review")) == before_rev

    def test_credential_auto_generated_when_absent(self, isolated_store):
        _prepare_classifier()
        entry = _register("视频播放一直卡顿怎么办", "在线客服", credential=None)
        assert entry["关联凭据"].startswith("REF-")
        assert entry["受理编号"] == entry["登记编号"]


class TestPredictionRounds:

    def test_reestimate_creates_independent_round_without_overwrite(self, isolated_store):
        """重估新增一轮预测，原分数与候选快照保留，原关联不被覆盖。"""
        from app.services.inquiry import InquiryService
        from app.services.intent_predict import IntentPredictService
        from app.store import store
        _prepare_classifier()

        inquiry = _register("视频播放一直卡顿怎么办", "在线客服", credential="REF-ROUND")
        first_round = IntentPredictService().find_by_credential("REF-ROUND")
        assert len(first_round) == 1
        original_score = first_round[0]["置信度分数"]
        original_snapshot = first_round[0]["候选快照"]
        assert first_round[0]["处理轮次"] == 1
        assert first_round[0]["轮次类型"] == "初始预测"
        assert first_round[0]["预测状态"] == "已完成"

        # 回流一条新标注后重估，模拟模型变化产生新结论。
        _seed_row("label_tool", 原始文本="视频播放卡顿花屏", 标注类别="播放体验",
                  标注人员="t", 标注日期="2026-11-29", status="已确认",
                  登记编号="L1", 负责人="t", 生效版本="v1", 备注说明="")
        out = InquiryService().reestimate(inquiry["id"])

        rounds = IntentPredictService().find_by_credential("REF-ROUND")
        assert [r["处理轮次"] for r in rounds] == [1, 2]
        assert rounds[1]["轮次类型"] == "重估"
        # 第 1 轮分数与候选原样冻结。
        assert rounds[0]["置信度分数"] == original_score
        assert rounds[0]["候选快照"] == original_snapshot
        assert rounds[0]["id"] == first_round[0]["id"]
        assert out["prediction"]["id"] == rounds[1]["id"]
        # 咨询受理身份不变，仅处理轮次推进。
        assert store.find("inquiry", inquiry["id"])["受理编号"] == inquiry["受理编号"]
        assert store.find("inquiry", inquiry["id"])["处理轮次"] == 2

    def test_complete_round_refuses_cross_round_overwrite(self, isolated_store):
        """乱序返回时，已落结论的轮次拒绝被另一轮结果覆盖。"""
        from app.services.intent_predict import IntentPredictService
        _prepare_classifier()
        inquiry = _register("视频播放一直卡顿怎么办", "在线客服", credential="REF-RACE")
        svc = IntentPredictService()
        first = svc.find_by_credential("REF-RACE")[0]
        with pytest.raises(ValueError):
            svc.complete_round(first["id"], {"预测分类": "别的分类", "置信度分数": 0.9,
                                             "需人工复核": False})

    def test_in_flight_round_is_visible_before_conclusion(self, isolated_store):
        """初始预测尚未出结果时，运算中的轮次已能凭凭据定位，客服可继续原受理等待结论。"""
        from app.services.intent_predict import IntentPredictService
        from app.services.inquiry import InquiryService
        from app.store import store
        _prepare_classifier()
        inquiry = store.rows("inquiry")  # ensure store imported
        svc = InquiryService()
        entry, missing = svc.create_entry({
            "用户编号": "USR-9", "咨询内容": "视频播放一直卡顿怎么办",
            "咨询渠道": "在线客服", "负责人": "客服Q41", "关联凭据": "REF-WAIT",
        })
        # 直接模拟 start_round 后、complete_round 前的运算中状态。
        pending = IntentPredictService().start_round(
            store.find("inquiry", entry["id"]), round_no=99, round_type="重估")
        assert pending["预测状态"] == "运算中"
        located = [
            r for r in IntentPredictService().find_by_credential("REF-WAIT")
            if r["id"] == pending["id"]
        ]
        assert located and located[0]["预测状态"] == "运算中"

    def test_search_by_inquiry_no_returns_all_rounds(self, isolated_store):
        """搜索支持按咨询编号取原始预测与后来重估，不被同文咨询污染。"""
        from app.services.inquiry import InquiryService
        from app.services.intent_predict import IntentPredictService
        _prepare_classifier()
        text = "视频播放一直卡顿怎么办"
        a = _register(text, "在线客服", credential="REF-A")
        b = _register(text, "电话客服", credential="REF-B")
        InquiryService().reestimate(a["id"])

        rounds_a = IntentPredictService().find_by_inquiry_no(a["受理编号"])
        rounds_b = IntentPredictService().find_by_inquiry_no(b["受理编号"])
        assert [r["处理轮次"] for r in rounds_a] == [1, 2]
        assert [r["处理轮次"] for r in rounds_b] == [1]
        assert all(r["咨询编号"] == a["受理编号"] for r in rounds_a)

    def test_exact_filter_keeps_same_text_credentials_apart(self, isolated_store):
        """列表接口对关联凭据做精确匹配，模糊包含不会串到同文的另一笔受理。"""
        from app.services.intent_predict import IntentPredictService
        _prepare_classifier()
        _register("视频播放一直卡顿怎么办", "在线客服", credential="REF-AAA")
        _register("视频播放一直卡顿怎么办", "电话客服", credential="REF-AAB")
        items, total = IntentPredictService().list_entries(filters={"关联凭据": "REF-AAA"})
        assert total == 1
        assert items[0]["关联凭据"] == "REF-AAA"


class TestHumanReviewIdentity:

    def _low_confidence_inquiry(self, credential: str = "REF-REV"):
        _prepare_classifier(min_conf="0.99", margin="0.90")
        return _register("视频播放一直卡顿怎么办", "在线客服", credential=credential)

    def test_review_carries_credential_and_opens_while_reestimate_pending(self, isolated_store):
        """无论新重估是否完成，凭凭据都能打开原复核，且原复核仍绑定第 1 轮预测。"""
        from app.services.inquiry import InquiryService
        from app.services.human_review import HumanReviewService
        from app.services.intent_predict import IntentPredictService
        inquiry = self._low_confidence_inquiry()
        review = HumanReviewService().find_by_credential("REF-REV")[0]
        assert review["受理身份"] == inquiry["受理编号"]
        assert review["处理轮次"] == 1
        linked_pred = next(
            r for r in IntentPredictService().find_by_credential("REF-REV")
            if r["登记编号"] == review["关联预测编号"]
        )
        assert linked_pred["处理轮次"] == 1

        InquiryService().reestimate(inquiry["id"])
        # 重估之后原复核仍在、仍指向原轮次。
        reviews = HumanReviewService().find_by_credential("REF-REV")
        assert len(reviews) == 1
        assert reviews[0]["id"] == review["id"]
        assert reviews[0]["关联预测编号"] == linked_pred["登记编号"]

    def test_submit_review_verifies_acceptance_identity(self, isolated_store):
        from app.services.human_review import HumanReviewService
        from app.store import store
        self._low_confidence_inquiry()
        review = HumanReviewService().find_by_credential("REF-REV")[0]
        # 篡改受理身份为另一笔受理，提交必须被拒绝。
        with store.edit("human_review"):
            store.find("human_review", review["id"])["受理身份"] = "INQU-9999"
        entry, msg = HumanReviewService().run_action(review["id"], "提交复核")
        assert entry is None
        assert "受理身份不一致" in msg

    def test_submit_review_rejects_relinking_to_another_round(self, isolated_store):
        """已接的人工办理不能被转成另一轮预测：关联预测编号被改到别的凭据即拒绝。"""
        from app.services.human_review import HumanReviewService
        from app.services.intent_predict import IntentPredictService
        from app.store import store
        self._low_confidence_inquiry("REF-REV1")
        other = _register("视频播放一直卡顿怎么办", "电话客服", credential="REF-REV2")
        other_pred = IntentPredictService().find_by_credential("REF-REV2")[0]

        review = HumanReviewService().find_by_credential("REF-REV1")[0]
        with store.edit("human_review"):
            target = store.find("human_review", review["id"])
            target["人工判定"] = "播放体验"
            target["关联预测编号"] = other_pred["登记编号"]  # 试图挂到另一受理的轮次
        entry, msg = HumanReviewService().run_action(review["id"], "提交复核")
        assert entry is None
        assert "不属于凭据" in msg

    def test_submit_review_succeeds_with_matching_identity(self, isolated_store):
        from app.services.human_review import HumanReviewService
        from app.store import store
        self._low_confidence_inquiry()
        review = HumanReviewService().find_by_credential("REF-REV")[0]
        with store.edit("human_review"):
            store.find("human_review", review["id"])["人工判定"] = "播放体验"
        entry, msg = HumanReviewService().run_action(review["id"], "提交复核")
        assert entry is not None and entry["status"] == "已确认"
        assert store.find("human_review", review["id"])["pending"] is False

    def test_trace_endpoint_shape(self, isolated_store):
        from app.services.inquiry import InquiryService
        inquiry = self._low_confidence_inquiry("REF-TRACE")
        trace = InquiryService().trace("REF-TRACE")
        assert trace["identity"]["受理编号"] == inquiry["受理编号"]
        assert len(trace["predictions"]) == 1
        assert len(trace["reviews"]) == 1
        assert trace["reviews"][0]["关联凭据"] == "REF-TRACE"
        assert InquiryService().trace("REF-NOPE") == {}
