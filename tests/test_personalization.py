# -*- coding: utf-8 -*-
"""个性化画像回归：BKT 掌握度、AC 正向更新、自适应推荐（临时 SQLite）。"""
from __future__ import annotations

import pytest

from acm_coach.services.mastery import P_INIT, mastery_level, update_mastery
from acm_coach.services.recommend_service import target_difficulty


@pytest.fixture()
def temp_db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/personal.db")
    from acm_coach.config import get_settings
    from acm_coach.db import session as sess

    get_settings.cache_clear()
    sess.reset_engine()
    sess.init_db(seed_admin=False)
    yield sess
    sess.reset_engine()
    get_settings.cache_clear()


class TestBKT:
    def test_one_correct_raises_one_wrong_lowers(self):
        after_right = update_mastery(P_INIT, True)
        after_wrong = update_mastery(P_INIT, False)
        assert after_right > P_INIT > after_wrong
        assert 0.0 <= after_wrong < 1.0

    def test_repeated_correct_increases_and_stays_bounded(self):
        p = P_INIT
        values = []
        for _ in range(6):
            p = update_mastery(p, True)
            values.append(p)
        assert values == sorted(values)
        assert 0.0 <= values[-1] <= 1.0

    def test_levels_match_frontend_thresholds(self):
        assert mastery_level(0.2) == "薄弱"
        assert mastery_level(0.5) == "巩固中"
        assert mastery_level(0.85) == "已掌握"
        assert target_difficulty(0.2) == "简单"
        assert target_difficulty(0.5) == "中等"
        assert target_difficulty(0.9) == "困难"


def _seed_user(sess):
    from acm_coach.core.security import hash_password
    from acm_coach.db.models import User

    with sess.session_scope() as db:
        u = User(username="learner", password_hash=hash_password("Passw0rd!x"), role="student")
        db.add(u)
        db.flush()
        return u.id


def _seed_knowledge(db):
    from acm_coach.db.models import KnowledgeItem

    rows = [
        KnowledgeItem(id="guide-bag", title="01背包", tags="动态规划,背包", domain="动态规划",
                      source="curated", difficulty="中等", content="精讲内容", content_hash="h1"),
        KnowledgeItem(id="cf-bag-easy", title="Bag Easy", tags="背包", domain="动态规划",
                      source="cf", difficulty="简单", content="简单练习",
                      url="https://codeforces.com/problemset/problem/1/A", content_hash="h2"),
        KnowledgeItem(id="cf-bag-medium", title="Bag Medium", tags="背包", domain="动态规划",
                      source="cf", difficulty="中等", content="中等练习",
                      url="https://codeforces.com/problemset/problem/1/B", content_hash="h3"),
        KnowledgeItem(id="guide-dsu", title="并查集", tags="并查集", domain="图论",
                      source="curated", difficulty="中等", content="精讲内容", content_hash="h4"),
    ]
    db.add_all(rows)
    db.flush()


class TestRepositoryPersonalization:
    def test_ac_updates_mastery_and_non_ac_lowers_it(self, temp_db):
        from acm_coach.db.repositories import DiagnosisRepository

        uid = _seed_user(temp_db)
        with temp_db.session_scope() as db:
            repo = DiagnosisRepository(db)
            repo.update_skills(uid, ["KP24"], accepted=True)
            first = repo.skills(uid)[0]
            assert first["attempts"] == 1
            assert first["mastery"] == pytest.approx(update_mastery(P_INIT, True))
            repo.update_skills(uid, ["KP24"], accepted=True)
            second = repo.skills(uid)[0]
            assert second["mastery"] > first["mastery"]
            assert second["attempts"] == 2
            repo.update_skills(uid, ["KP24"], accepted=False)
            third = repo.skills(uid)[0]
            assert third["mastery"] < second["mastery"]
            assert third["attempts"] == 3

    def test_recommendation_is_weak_point_then_difficulty_adaptive(self, temp_db):
        from acm_coach.db.models import UserSkill
        from acm_coach.db.repositories import PracticeRepository
        from acm_coach.services.recommend_service import recommend_for_user

        uid = _seed_user(temp_db)
        with temp_db.session_scope() as db:
            db.add(UserSkill(user_id=uid, point_id="KP24", point_name="背包 DP", mastery=0.2, attempts=3))
            db.add(UserSkill(user_id=uid, point_id="KP19", point_name="并查集", mastery=0.5, attempts=1))
            _seed_knowledge(db)
        with temp_db.session_scope() as db:
            items = recommend_for_user(db, uid, top_n_points=1, per_point=2)
            assert [x["id"] for x in items] == ["guide-bag", "cf-bag-easy"]
            assert all(x["point_id"] == "KP24" and x["target_difficulty"] == "简单" for x in items)
            assert items[0]["kind"] == "guide" and items[1]["kind"] == "exercise"
            PracticeRepository(db).mark(uid, "cf-bag-easy")
        with temp_db.session_scope() as db:
            items = recommend_for_user(db, uid, top_n_points=1, per_point=2)
            # 已练过的简单题让位给未练过的中等题；精讲仍保留。
            assert "cf-bag-easy" not in [x["id"] for x in items]
            assert "guide-bag" in [x["id"] for x in items]
            assert any(x["id"] == "cf-bag-medium" for x in items)


def test_recommendations_endpoint(temp_db):
    from fastapi.testclient import TestClient

    from acm_coach.api.app import create_app
    from acm_coach.core.security import create_access_token
    from acm_coach.db.models import UserSkill

    uid = _seed_user(temp_db)
    with temp_db.session_scope() as db:
        db.add(UserSkill(user_id=uid, point_id="KP24", point_name="背包 DP", mastery=0.2, attempts=3))
        _seed_knowledge(db)
    client = TestClient(create_app())
    token, _ = create_access_token(uid, "learner", "student", version=0)
    resp = client.get("/api/v1/diagnosis/recommendations?top_n_points=1&per_point=2",
                      headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["algorithm"] == "bkt_rule_v1" and data["has_skills"] is True
    assert data["count"] == 2
    assert data["items"][0]["point_id"] == "KP24"
    assert data["items"][0]["reason"]


def test_feedback_message_must_belong_to_user(temp_db):
    from acm_coach.db.repositories import ChatRepository, UserRepository

    uid = _seed_user(temp_db)
    with temp_db.session_scope() as db:
        other = UserRepository(db).create("other", "not-a-real-hash", role="student")
        repo = ChatRepository(db)
        session = repo.create_session(other.id, "other")
        message = repo.add_message(session.id, "assistant", "别人的回答")
        assert repo.owns_message(message.id, uid) is False
        assert repo.owns_message(message.id, other.id) is True
