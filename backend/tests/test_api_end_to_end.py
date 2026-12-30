"""Comprehensive end-to-end tests for SMILE FastAPI + FHIR R4 backend."""

from __future__ import annotations

import os
import tempfile
import uuid
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Isolate DB strictly to a temporary SQLite file before importing app modules
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["SMILE_DATABASE_URL"] = f"sqlite:///{Path(_TMP_DIR.name) / 'test_smile.db'}"
os.environ["SMILE_ENV"] = "test"
os.environ["SMILE_SEED_DEMO"] = "true"
os.environ["SMILE_AI_MODE"] = "active"

from app.config import get_settings  # noqa: E402
get_settings.cache_clear()

from app.db.models import AuditEvent  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.main import create_app  # noqa: E402
from smile_core import get_instrument_items  # noqa: E402


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, username: str, password: str = "Smile2Demo!2026") -> dict[str, str]:
    resp = client.post("/api/v2/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_demo_login(client: TestClient):
    h = client.get("/health")
    assert h.status_code == 200
    data = h.json()
    assert data["status"] == "healthy"
    assert data["onnx_model_loaded"] is True
    assert data["model_version"] == "smile-global-ensemble-v2.0.0"
    assert set(data["ensemble_members"]) >= {"lightgbm_monotone", "catboost_monotone"}

    headers = _login(client, "chw_demo")
    me = client.get("/api/v2/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["role"] == "chw"


def test_rbac_blocks_chw_from_recording_clinician_outcome(client: TestClient):
    chw_h = _login(client, "chw_demo")
    refs = client.get("/api/v2/referrals", headers=chw_h).json()["items"]
    assert len(refs) >= 1
    ref_id = refs[0]["id"]
    bad = client.patch(
        f"/api/v2/referrals/{ref_id}/status",
        headers=chw_h,
        json={"status": "evaluated", "clinician_reference_outcome": "confirmed_delay"},
    )
    assert bad.status_code == 403


def test_consent_gate_video_keypoints_and_assessment_invariants(client: TestClient):
    chw_h = _login(client, "chw_demo")
    dob = (date.today() - timedelta(days=520)).isoformat()
    created = client.post(
        "/api/v2/children",
        headers=chw_h,
        json={
            "display_name": "Test Consent Child",
            "caregiver_name": "Test Guardian",
            "birth_date": dob,
            "sex": "female",
            "gestational_age_weeks": 34.0,
            "country_code": "IND",
            "consent_service": True,
            "consent_ai_triage": True,
            "consent_video_keypoints": False,
        },
    )
    assert created.status_code == 201, created.text
    child = created.json()
    child_id = child["id"]
    assert child["age"]["used_corrected_age"] is True

    # Build 20 steady upright pose frames
    frames = [
        {
            "t": i * 0.2,
            "keypoints": {
                "left_shoulder": [0.42, 0.30, 0.95],
                "right_shoulder": [0.58, 0.30, 0.95],
                "left_hip": [0.44, 0.58, 0.95],
                "right_hip": [0.56, 0.58, 0.95],
            },
        }
        for i in range(20)
    ]

    # Without video_keypoints consent -> MUST be 403
    denied = client.post(
        "/api/v2/assessments/video-keypoints/evaluate",
        headers=chw_h,
        json={"child_id": child_id, "task": "independent_sitting", "frames": frames},
    )
    assert denied.status_code == 403

    # Grant video_keypoints consent -> 200
    upd = client.put(
        f"/api/v2/children/{child_id}/consent",
        headers=chw_h,
        json={"scope_video_keypoints": True},
    )
    assert upd.status_code == 200
    allowed = client.post(
        "/api/v2/assessments/video-keypoints/evaluate",
        headers=chw_h,
        json={"child_id": child_id, "task": "independent_sitting", "frames": frames},
    )
    assert allowed.status_code == 200
    assert allowed.json()["experimental"] is True
    assert allowed.json()["status"] == "observed"

    # Non-overridable red flag (skill regression) MUST force final_triage == 'refer'
    items = get_instrument_items("gs1", key="gsed2510")
    high_pass = {it["item"]: 1 for it in items[:10]}
    assess = client.post(
        "/api/v2/assessments",
        headers=chw_h,
        json={
            "child_id": child_id,
            "weight_kg": 10.5,
            "length_height_cm": 80.0,
            "position": "L",
            "item_responses": high_pass,
            "lost_previously_acquired_skills": True,
            "parent_concern": "high",
        },
    )
    assert assess.status_code == 201, assess.text
    a_json = assess.json()
    assert a_json["assessment"]["rule_triage"] == "refer"
    assert a_json["assessment"]["final_triage"] == "refer"
    assert a_json["assessment"]["model_version"] == "smile-global-ensemble-v2.0.0"
    assert a_json["assessment"]["ml_probability"] is not None
    assert a_json["assessment"]["ml_severe_probability"] is not None
    assert a_json["assessment"]["predicted_next_daz"] is not None
    assert len(a_json["assessment"]["predicted_next_daz_ci90"]) == 2
    assert isinstance(a_json["assessment"]["conformal_set"], list)
    assert a_json["referral_created"] is not None


def test_cat_next_progression(client: TestClient):
    chw_h = _login(client, "chw_demo")
    resp = {}
    for _ in range(6):
        r = client.post(
            "/api/v2/assessments/cat/next",
            headers=chw_h,
            json={"age_months": 18.0, "responses_so_far": resp, "min_items": 5, "max_items": 10},
        )
        assert r.status_code == 200
        d = r.json()
        if d["done"]:
            break
        resp[d["next_item"]["item"]] = 1 if len(resp) % 2 == 0 else 0
    assert len(resp) >= 5


def test_offline_sync_idempotency(client: TestClient):
    chw_h = _login(client, "chw_demo")
    children = client.get("/api/v2/children", headers=chw_h).json()["items"]
    child_id = children[0]["id"]
    uid = f"offline-test-{uuid.uuid4().hex[:10]}"
    items = get_instrument_items("gs1", key="gsed2510")
    payload = {
        "assessments": [
            {
                "client_uuid": uid,
                "child_id": child_id,
                "weight_kg": 10.2,
                "length_height_cm": 79.0,
                "position": "L",
                "item_responses": {it["item"]: 1 for it in items[20:26]},
            }
        ]
    }
    first = client.post("/api/v2/sync/batch", headers=chw_h, json=payload).json()
    second = client.post("/api/v2/sync/batch", headers=chw_h, json=payload).json()
    assert first["assessments_created"] == 1
    assert first["assessments_deduplicated"] == 0
    assert second["assessments_created"] == 0
    assert second["assessments_deduplicated"] == 1


def test_referral_loop_closure_by_clinician(client: TestClient):
    chw_h = _login(client, "chw_demo")
    clin_h = _login(client, "clinician_demo")
    children = client.get("/api/v2/children", headers=chw_h).json()["items"]
    created = client.post(
        "/api/v2/referrals",
        headers=chw_h,
        json={"child_id": children[0]["id"], "urgency": "priority_30d", "reason": "E2E loop test"},
    )
    assert created.status_code == 201
    rid = created.json()["id"]

    closed = client.patch(
        f"/api/v2/referrals/{rid}/status",
        headers=clin_h,
        json={
            "status": "support_started",
            "clinician_reference_outcome": "mild_expressive_language_delay",
            "clinician_notes": "Enrolled in parent coaching.",
        },
    )
    assert closed.status_code == 200
    body = closed.json()
    assert body["evaluation_completed_at"] is not None
    assert body["support_started_at"] is not None
    assert body["sla_45d_evaluation"] == "met"
    assert body["sla_90d_support"] == "met"


def test_copilot_danger_sign_and_grounded_rag(client: TestClient):
    chw_h = _login(client, "chw_demo")
    danger = client.post(
        "/api/v2/copilot/ask",
        headers=chw_h,
        json={"question": "My baby had a seizure and is lethargic and cannot breastfeed"},
    )
    assert danger.status_code == 200
    assert danger.json()["danger_triggered"] is True
    assert len(danger.json()["danger_alerts"]) >= 1

    normal = client.post(
        "/api/v2/copilot/ask",
        headers=chw_h,
        json={"question": "How do I use play activities to support talking for an 18 month old?", "child_age_months": 18.0},
    )
    assert normal.status_code == 200
    assert normal.json()["danger_triggered"] is False
    assert len(normal.json()["citations"]) >= 1


def test_fhir_r4_dhis2_k_anonymity_and_benchmarks(client: TestClient):
    chw_h = _login(client, "chw_demo")
    meta = client.get("/fhir/R4/metadata")
    assert meta.status_code == 200
    assert meta.json()["resourceType"] == "CapabilityStatement"
    assert meta.json()["fhirVersion"] == "4.0.1"

    q = client.get("/fhir/R4/Questionnaire/gsed-sf")
    assert q.status_code == 200
    assert q.json()["resourceType"] == "Questionnaire"
    assert len(q.json()["item"]) == 136

    children = client.get("/api/v2/children", headers=chw_h).json()["items"]
    bundle = client.get(f"/fhir/R4/Patient/{children[0]['id']}/$everything", headers=chw_h)
    assert bundle.status_code == 200
    b_json = bundle.json()
    assert b_json["resourceType"] == "Bundle"
    types = {e["resource"]["resourceType"] for e in b_json["entry"]}
    assert {"Patient", "Consent", "Observation", "RiskAssessment", "Provenance"}.issubset(types)

    dhis = client.get("/api/v2/analytics/dhis2-export?k_min=5", headers=chw_h).json()
    # IND has >=5 children; BRA/COL/KEN have <5 -> MUST be suppressed
    assert "BRA" in dhis["suppressed_small_org_units"]
    assert "IND" not in dhis["suppressed_small_org_units"]

    bm = client.get("/api/v2/analytics/research-benchmarks", headers=chw_h).json()
    assert bm["study1_leakage_audit"]["deterministic_formula"]["category_exact_match_rate"] == 1.0
    assert bm["study2_global_model"]["onnx_verification"]["passed"] is True
    assert bm["study3_cat_simulation"]["n_item_bank"] == 136


def test_audit_chain_valid_and_detects_tampering(client: TestClient):
    chw_h = _login(client, "chw_demo")
    ok = client.get("/api/v2/audit/verify", headers=chw_h)
    assert ok.status_code == 200
    assert ok.json()["valid"] is True
    assert ok.json()["checked_events"] >= 5

    # Tamper directly with a DB audit row's payload_json and verify SHA-256 chain catches it!
    with SessionLocal() as db:
        ev = db.query(AuditEvent).order_by(AuditEvent.id.asc()).first()
        original = ev.payload_json
        ev.payload_json = '{"tampered":true}'
        db.commit()

        broken = client.get("/api/v2/audit/verify", headers=chw_h)
        assert broken.status_code == 200
        assert broken.json()["valid"] is False
        assert broken.json()["broken_at_id"] == ev.id

        # Restore cleanly
        ev.payload_json = original
        db.commit()

    restored = client.get("/api/v2/audit/verify", headers=chw_h)
    assert restored.json()["valid"] is True


def test_security_headers_and_demo_personas(client: TestClient):
    personas = client.get("/api/v2/auth/demo-personas")
    assert personas.status_code == 200
    assert personas.headers.get("X-Content-Type-Options") == "nosniff"
    assert personas.headers.get("X-Frame-Options") == "DENY"
    assert "no-store" in personas.headers.get("Cache-Control", "")
    body = personas.json()
    assert body["demo_enabled"] is True
    assert len(body["personas"]) == 4

    meta = client.get("/fhir/R4/metadata")
    assert meta.status_code == 200
    assert "no-store" in meta.headers.get("Cache-Control", "")
    assert meta.json()["software"]["name"] == "SMILE ECD Platform"


def test_password_policy_refresh_rotation_logout_and_lockout(client: TestClient):
    uname = f"sec_{uuid.uuid4().hex[:8]}"
    # Weak password must be rejected with 400
    weak = client.post(
        "/api/v2/auth/register",
        json={"username": uname, "full_name": "Security Test User", "password": "password123", "role": "chw"},
    )
    assert weak.status_code == 400

    strong_pw = "SmileSecure!987"
    reg = client.post(
        "/api/v2/auth/register",
        json={"username": uname, "full_name": "Security Test User", "password": strong_pw, "role": "chw"},
    )
    assert reg.status_code == 201, reg.text
    access_1 = reg.json()["access_token"]
    refresh_1 = reg.json()["refresh_token"]
    h1 = {"Authorization": f"Bearer {access_1}"}

    # Change password rejects weak password
    bad_cp = client.post(
        "/api/v2/auth/change-password",
        headers=h1,
        json={"current_password": strong_pw, "new_password": "short"},
    )
    assert bad_cp.status_code in (400, 422)

    # Refresh token rotates once; reuse of old refresh token MUST fail with 401
    rot = client.post("/api/v2/auth/refresh", json={"refresh_token": refresh_1})
    assert rot.status_code == 200, rot.text
    access_2 = rot.json()["access_token"]
    refresh_2 = rot.json()["refresh_token"]
    reuse = client.post("/api/v2/auth/refresh", json={"refresh_token": refresh_1})
    assert reuse.status_code == 401

    # Logout revokes both access and refresh tokens immediately
    out = client.post(
        "/api/v2/auth/logout",
        headers={"Authorization": f"Bearer {access_2}"},
        json={"refresh_token": refresh_2},
    )
    assert out.status_code == 200
    assert client.get("/api/v2/auth/me", headers={"Authorization": f"Bearer {access_2}"}).status_code == 401
    assert client.post("/api/v2/auth/refresh", json={"refresh_token": refresh_2}).status_code == 401

    # Brute-force lockout on fresh user after 5 failed attempts -> HTTP 429
    for _ in range(4):
        fail = client.post("/api/v2/auth/login", json={"username": uname, "password": "WrongPassword!1"})
        assert fail.status_code == 401
    fifth = client.post("/api/v2/auth/login", json={"username": uname, "password": "WrongPassword!1"})
    assert fifth.status_code == 429
    blocked = client.post("/api/v2/auth/login", json={"username": uname, "password": strong_pw})
    assert blocked.status_code == 429

    # Audit ledger remains valid and contains lockout event
    admin_h = _login(client, "supervisor_demo")
    assert client.get("/api/v2/audit/verify", headers=admin_h).json()["valid"] is True
    with SessionLocal() as db:
        lockout_ev = db.query(AuditEvent).filter(AuditEvent.action == "auth.login_lockout").first()
        assert lockout_ev is not None


def test_trajectory_and_fhir_include_multihead_predictions(client: TestClient):
    chw_h = _login(client, "chw_demo")
    children = client.get("/api/v2/children", headers=chw_h).json()["items"]
    cid = children[0]["id"]
    traj = client.get(f"/api/v2/children/{cid}/trajectory", headers=chw_h)
    assert traj.status_code == 200
    visits = traj.json()["visits"]
    assert len(visits) >= 1
    assert "ml_severe_probability" in visits[-1]
    assert "predicted_next_daz" in visits[-1]
    assert "predicted_next_daz_ci90" in visits[-1]

    bundle = client.get(f"/fhir/R4/Patient/{cid}/$everything", headers=chw_h).json()
    risks = [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "RiskAssessment"]
    assert len(risks) >= 1
    assert any("predicted_next_daz=" in n["text"] for r in risks for n in r.get("note", []))

