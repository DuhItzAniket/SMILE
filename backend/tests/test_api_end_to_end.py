"""Comprehensive end-to-end and blind-audit regression tests for SMILE FastAPI + FHIR R4 backend."""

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

from app.db.models import AuditEvent, Referral  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.main import create_app  # noqa: E402
from smile_core import compute_daz, evaluate_growth, get_instrument_items  # noqa: E402


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, username: str, password: str = "SmileDemo!2026") -> dict[str, str]:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_root_omit_version_and_demo_login(client: TestClient):
    root = client.get("/")
    assert root.status_code == 200
    assert "version" not in root.json()

    h = client.get("/health")
    assert h.status_code == 200
    data = h.json()
    assert data["status"] == "healthy"
    assert "version" not in data
    assert data["onnx_model_loaded"] is True
    assert data["model_version"] == "smile-global-ensemble"
    assert set(data["ensemble_members"]) >= {"lightgbm_monotone", "catboost_monotone"}

    headers = _login(client, "chw_demo")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["role"] == "chw"


def test_rbac_blocks_chw_from_recording_clinician_outcome(client: TestClient):
    chw_h = _login(client, "chw_demo")
    refs = client.get("/api/referrals", headers=chw_h).json()["items"]
    assert len(refs) >= 1
    ref_id = refs[0]["id"]
    bad = client.patch(
        f"/api/referrals/{ref_id}/status",
        headers=chw_h,
        json={"status": "evaluated", "clinician_reference_outcome": "confirmed_delay"},
    )
    assert bad.status_code == 403
    bad_empty = client.patch(
        f"/api/referrals/{ref_id}/status",
        headers=chw_h,
        json={"status": "evaluated", "clinician_reference_outcome": ""},
    )
    assert bad_empty.status_code == 403


def test_consent_gate_video_keypoints_qc_persistence_and_red_flags(client: TestClient):
    chw_h = _login(client, "chw_demo")
    dob = (date.today() - timedelta(days=520)).isoformat()
    created = client.post(
        "/api/children",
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
    assert child["external_code"].startswith("SMILE-")
    child_id = child["id"]
    assert child["age"]["used_corrected_age"] is True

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

    denied = client.post(
        "/api/assessments/video-keypoints/evaluate",
        headers=chw_h,
        json={"child_id": child_id, "task": "independent_sitting", "frames": frames},
    )
    assert denied.status_code == 403

    upd = client.put(
        f"/api/children/{child_id}/consent",
        headers=chw_h,
        json={"scope_video_keypoints": True},
    )
    assert upd.status_code == 200
    allowed = client.post(
        "/api/assessments/video-keypoints/evaluate",
        headers=chw_h,
        json={"child_id": child_id, "task": "independent_sitting", "frames": frames},
    )
    assert allowed.status_code == 200
    qc_summary = allowed.json()
    assert qc_summary["experimental"] is True
    assert qc_summary["status"] == "observed"

    # Malformed frames must not trigger HTTP 500
    bad_frames = client.post(
        "/api/assessments/video-keypoints/evaluate",
        headers=chw_h,
        json={
            "child_id": child_id,
            "task": "independent_sitting",
            "frames": [{"t": "oops", "keypoints": {"left_shoulder": ["bad", None, 0.9]}}],
        },
    )
    assert bad_frames.status_code in (200, 400, 422)

    items = get_instrument_items("gs1", key="gsed2510")
    high_pass = {it["item"]: 1 for it in items[:10]}
    assess = client.post(
        "/api/assessments",
        headers=chw_h,
        json={
            "child_id": child_id,
            "weight_kg": 10.5,
            "length_height_cm": 80.0,
            "position": "L",
            "item_responses": high_pass,
            "lost_previously_acquired_skills": True,
            "parent_concern": "high",
            "video_qc_summary": qc_summary,
        },
    )
    assert assess.status_code == 201, assess.text
    a_json = assess.json()
    assert a_json["assessment"]["rule_triage"] == "refer"
    assert a_json["assessment"]["final_triage"] == "refer"
    assert a_json["assessment"]["model_version"] == "smile-global-ensemble"
    assert a_json["assessment"]["ml_probability"] is not None
    assert a_json["assessment"]["ml_severe_probability"] is not None
    assert a_json["assessment"]["predicted_next_daz"] is not None
    assert len(a_json["assessment"]["predicted_next_daz_ci90"]) == 2
    assert isinstance(a_json["assessment"]["conformal_set"], list)
    assert a_json["referral_created"] is not None
    assert a_json["assessment"]["video_qc_summary"]["status"] == "observed"


def test_43_to_72m_daz_fallback_severe_delay_and_birth_date_bounds(client: TestClient):
    # Direct smile-core 43-72m fallback check
    assert compute_daz(62.0, age_years=4.5, key="gsed2406") is not None
    assert compute_daz(65.0, age_years=5.5, key="gsed2510") is not None

    chw_h = _login(client, "chw_demo")
    # Invalid future and >72m birth dates must return 400
    fut = client.post(
        "/api/children",
        headers=chw_h,
        json={
            "display_name": "Future Child",
            "caregiver_name": "Guardian",
            "birth_date": (date.today() + timedelta(days=5)).isoformat(),
            "sex": "male",
        },
    )
    assert fut.status_code == 400

    too_old = client.post(
        "/api/children",
        headers=chw_h,
        json={
            "display_name": "Too Old Child",
            "caregiver_name": "Guardian",
            "birth_date": (date.today() - timedelta(days=2400)).isoformat(),
            "sex": "male",
        },
    )
    assert too_old.status_code == 400

    # Valid 54-month child (~1640 days) with failing GSED items -> DAZ computed + SEVERE_DAZ_DELAY
    c54 = client.post(
        "/api/children",
        headers=chw_h,
        json={
            "display_name": "Fifty Four Month Child",
            "caregiver_name": "Guardian",
            "birth_date": (date.today() - timedelta(days=1640)).isoformat(),
            "sex": "female",
            "country_code": "KEN",
        },
    )
    assert c54.status_code == 201, c54.text
    cid = c54.json()["id"]
    items = get_instrument_items("gs1", key="gsed2510")
    fail_resp = {it["item"]: 0 for it in items[:8]}
    res = client.post(
        "/api/assessments",
        headers=chw_h,
        json={"child_id": cid, "item_responses": fail_resp},
    )
    assert res.status_code == 201, res.text
    a = res.json()["assessment"]
    assert a["daz_corrected"] is not None
    assert any(rf["code"] == "SEVERE_DAZ_DELAY" for rf in a["red_flags"])
    assert a["final_triage"] == "refer"
    assert a["ml_probability"] is not None


def test_growth_nan_inf_and_negative_age_guards():
    with pytest.raises(ValueError):
        evaluate_growth(sex="M", age_days=-5, weight_kg=10.0)
    with pytest.raises(ValueError):
        evaluate_growth(sex="M", age_days=float("nan"), weight_kg=10.0)

    g = evaluate_growth(
        sex="M",
        age_days=400,
        weight_kg=float("nan"),
        length_height_cm=float("inf"),
        head_circ_cm=float("-inf"),
        muac_cm=float("nan"),
        hemoglobin_g_dl=float("nan"),
    )
    assert g.haz is None
    assert g.waz is None
    assert g.whz is None
    assert g.hcz is None
    assert g.wasting == "unknown"


def test_cat_next_progression(client: TestClient):
    chw_h = _login(client, "chw_demo")
    resp = {}
    for _ in range(6):
        r = client.post(
            "/api/assessments/cat/next",
            headers=chw_h,
            json={"age_months": 18.0, "responses_so_far": resp, "min_items": 5, "max_items": 10},
        )
        assert r.status_code == 200
        d = r.json()
        if d["done"]:
            break
        resp[d["next_item"]["item"]] = 1 if len(resp) % 2 == 0 else 0
    assert len(resp) >= 5


def test_offline_sync_idempotency_poison_pill_isolation_and_referral_autocreation(client: TestClient):
    chw_h = _login(client, "chw_demo")
    children = client.get("/api/children", headers=chw_h).json()["items"]
    child_id = children[0]["id"]
    uid_ok = f"offline-ok-{uuid.uuid4().hex[:10]}"
    uid_rf = f"offline-rf-{uuid.uuid4().hex[:10]}"
    items = get_instrument_items("gs1", key="gsed2510")

    mixed_payload = {
        "assessments": [
            {"client_uuid": "bad-row-1", "child_id": child_id, "weight_kg": "not-a-number"},
            {
                "client_uuid": uid_ok,
                "child_id": child_id,
                "weight_kg": 10.2,
                "length_height_cm": 79.0,
                "position": "L",
                "item_responses": {it["item"]: 1 for it in items[20:26]},
            },
            {
                "client_uuid": uid_rf,
                "child_id": child_id,
                "lost_previously_acquired_skills": True,
                "item_responses": {it["item"]: 1 for it in items[20:26]},
            },
        ]
    }
    first = client.post("/api/sync/batch", headers=chw_h, json=mixed_payload)
    assert first.status_code == 200, first.text
    f_json = first.json()
    assert f_json["assessments_created"] == 2
    assert len(f_json.get("errors", [])) == 1

    # Verify the red-flag offline synced visit auto-created a closed-loop Referral!
    with SessionLocal() as db:
        rf_item = next(it for it in f_json["items"] if it["client_uuid"] == uid_rf)
        ref = db.query(Referral).filter(Referral.assessment_id == rf_item["assessment_id"]).first()
        assert ref is not None

    second = client.post(
        "/api/sync/batch",
        headers=chw_h,
        json={"assessments": [mixed_payload["assessments"][1]]},
    ).json()
    assert second["assessments_created"] == 0
    assert second["assessments_deduplicated"] == 1


def test_referral_loop_closure_by_clinician(client: TestClient):
    chw_h = _login(client, "chw_demo")
    clin_h = _login(client, "clinician_demo")
    children = client.get("/api/children", headers=chw_h).json()["items"]
    created = client.post(
        "/api/referrals",
        headers=chw_h,
        json={"child_id": children[0]["id"], "urgency": "priority_30d", "reason": "E2E loop test"},
    )
    assert created.status_code == 201
    rid = created.json()["id"]

    closed = client.patch(
        f"/api/referrals/{rid}/status",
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


def test_copilot_danger_signs_seven_languages_and_grounded_rag(client: TestClient):
    chw_h = _login(client, "chw_demo")
    multilingual_danger = [
        ("en", "My baby had a seizure and is lethargic and cannot breastfeed"),
        ("es", "mi bebé tuvo convulsiones"),
        ("hi", "मेरे बच्चे को दौरा पड़ा और सुस्त है"),
        ("ar", "طفلي لديه تشنجات وخمول"),
        ("te", "బిడ్డకు మూర్ఛ వచ్చింది"),
        ("fr", "mon bébé a des convulsions et est léthargique"),
        ("sw", "mtoto wangu ana degedege na hawezi kunyonya"),
    ]
    for lang_code, prompt in multilingual_danger:
        resp = client.post(
            "/api/copilot/ask",
            headers=chw_h,
            json={"question": prompt, "language": lang_code},
        )
        assert resp.status_code == 200
        assert resp.json()["danger_triggered"] is True, f"Missed danger sign for {lang_code}: {prompt}"

    normal = client.post(
        "/api/copilot/ask",
        headers=chw_h,
        json={"question": "How do I use play activities to support talking for an 18 month old?", "child_age_months": 18.0},
    )
    assert normal.status_code == 200
    assert normal.json()["danger_triggered"] is False
    assert len(normal.json()["citations"]) >= 1


def test_fhir_r4_consent_gate_dhis2_suppression_and_diagnostics_report(client: TestClient):
    chw_h = _login(client, "chw_demo")
    meta = client.get("/fhir/R4/metadata")
    assert meta.status_code == 200
    assert meta.json()["resourceType"] == "CapabilityStatement"
    assert meta.json()["fhirVersion"] == "4.0.1"
    assert "version" not in meta.json()["software"]

    q = client.get("/fhir/R4/Questionnaire/gsed-sf")
    assert q.status_code == 200
    assert q.json()["resourceType"] == "Questionnaire"
    assert len(q.json()["item"]) == 136

    # Invalid questionnaire key must return HTTP 400 (never 500); unknown resource returns 404
    bad_q = client.get("/fhir/R4/Questionnaire/gsed-sf?key=not-real")
    assert bad_q.status_code == 400
    assert client.get("/fhir/R4/Questionnaire/not-real").status_code == 404

    children = client.get("/api/children", headers=chw_h).json()["items"]
    cid = children[0]["id"]
    bundle = client.get(f"/fhir/R4/Patient/{cid}/$everything", headers=chw_h)
    assert bundle.status_code == 200
    b_json = bundle.json()
    assert b_json["resourceType"] == "Bundle"
    types = {e["resource"]["resourceType"] for e in b_json["entry"]}
    assert {"Patient", "Consent", "Observation", "RiskAssessment", "Provenance"}.issubset(types)
    assert all(not e.get("fullUrl", "").startswith("urn:uuid:") for e in b_json["entry"])
    consents = [e["resource"] for e in b_json["entry"] if e["resource"]["resourceType"] == "Consent"]
    assert all(c.get("category") for c in consents)
    risks = [e["resource"] for e in b_json["entry"] if e["resource"]["resourceType"] == "RiskAssessment"]
    for r in risks:
        for pred in r.get("prediction", []):
            if "probabilityDecimal" in pred:
                assert pred["probabilityDecimal"] is not None

    # Revoking scope_service blocks FHIR $everything and referral creation with 403
    c_tmp = client.post(
        "/api/children",
        headers=chw_h,
        json={
            "display_name": "Consent Revoked Child",
            "caregiver_name": "Guardian",
            "birth_date": (date.today() - timedelta(days=300)).isoformat(),
            "sex": "male",
            "consent_service": True,
        },
    ).json()
    client.put(f"/api/children/{c_tmp['id']}/consent", headers=chw_h, json={"scope_service": False})
    assert client.get(f"/fhir/R4/Patient/{c_tmp['id']}/$everything", headers=chw_h).status_code == 403
    assert client.post(
        "/api/referrals",
        headers=chw_h,
        json={"child_id": c_tmp["id"], "urgency": "priority_30d", "reason": "Blocked without consent"},
    ).status_code == 403

    # DHIS2 k_min < 5 must be rejected (422) and valid k_min=5 applies suppression
    assert client.get("/api/analytics/dhis2-export?k_min=2", headers=chw_h).status_code in (400, 422)
    dhis = client.get("/api/analytics/dhis2-export?k_min=5", headers=chw_h).json()
    assert "IND" not in dhis["suppressed_small_org_units"]
    assert len(dhis["suppressed_small_org_units"]) >= 1

    bm = client.get("/api/analytics/research-benchmarks", headers=chw_h).json()
    assert bm["study1_leakage_audit"]["deterministic_formula"]["category_exact_match_rate"] == 1.0
    assert bm["study2_global_model"]["onnx_verification"]["passed"] is True
    assert bm["study3_cat_simulation"]["n_item_bank"] == 136
    assert bm["model_diagnostics_report"]["edge_student_audit"]["train_minus_test_auroc_gap"] == 0.0055


def test_parent_rbac_scoping_and_audit_access(client: TestClient):
    parent_h = _login(client, "parent_demo")
    chw_h = _login(client, "chw_demo")
    p_children = client.get("/api/children", headers=parent_h).json()["items"]
    assert len(p_children) == 1
    assert p_children[0]["external_code"] == "SMILE-KEN-001"

    other_child = next(
        c for c in client.get("/api/children", headers=chw_h).json()["items"] if c["external_code"] != "SMILE-KEN-001"
    )
    assert client.get(f"/api/children/{other_child['id']}", headers=parent_h).status_code == 403
    assert client.get(f"/fhir/R4/Patient/{other_child['id']}/$everything", headers=parent_h).status_code == 403
    assert client.get("/api/analytics/dhis2-export?k_min=5", headers=parent_h).status_code == 403
    assert client.get("/api/audit/events", headers=parent_h).status_code == 403


def test_audit_chain_valid_and_detects_tampering(client: TestClient):
    chw_h = _login(client, "chw_demo")
    ok = client.get("/api/audit/verify", headers=chw_h)
    assert ok.status_code == 200
    assert ok.json()["valid"] is True
    assert ok.json()["checked_events"] >= 5

    with SessionLocal() as db:
        ev = db.query(AuditEvent).order_by(AuditEvent.id.asc()).first()
        original = ev.payload_json
        ev.payload_json = '{"tampered":true}'
        db.commit()

        broken = client.get("/api/audit/verify", headers=chw_h)
        assert broken.status_code == 200
        assert broken.json()["valid"] is False
        assert broken.json()["broken_at_id"] == ev.id

        ev.payload_json = original
        db.commit()

    restored = client.get("/api/audit/verify", headers=chw_h)
    assert restored.json()["valid"] is True


def test_security_headers_and_demo_personas(client: TestClient):
    personas = client.get("/api/auth/demo-personas")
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


def test_privileged_register_blocked_pwd_invalidation_refresh_logout_and_lockout(client: TestClient):
    # Unauthenticated registration attempting privileged role -> 403
    for priv in ("clinician", "supervisor", "admin"):
        blocked_reg = client.post(
            "/api/auth/register",
            json={
                "username": f"priv_{uuid.uuid4().hex[:6]}",
                "full_name": "Attempt",
                "password": "SmileSecure!987",
                "role": priv,
            },
        )
        assert blocked_reg.status_code == 403

    uname = f"sec_{uuid.uuid4().hex[:8]}"
    uemail = f"{uname}@example.org"
    weak = client.post(
        "/api/auth/register",
        json={"username": uname, "email": uemail, "full_name": "Security Test User", "password": "password123", "role": "chw"},
    )
    assert weak.status_code == 400

    strong_pw = "SmileSecure!987"
    reg = client.post(
        "/api/auth/register",
        json={"username": uname, "email": uemail, "full_name": "Security Test User", "password": strong_pw, "role": "chw"},
    )
    assert reg.status_code == 201, reg.text
    access_1 = reg.json()["access_token"]
    refresh_1 = reg.json()["refresh_token"]
    h1 = {"Authorization": f"Bearer {access_1}"}

    # Duplicate email -> 409
    dup_email = client.post(
        "/api/auth/register",
        json={"username": f"other_{uuid.uuid4().hex[:6]}", "email": uemail, "full_name": "Dup Email", "password": strong_pw, "role": "parent"},
    )
    assert dup_email.status_code == 409

    # Change password rejects weak password, then rotates & invalidates old tokens
    bad_cp = client.post(
        "/api/auth/change-password",
        headers=h1,
        json={"current_password": strong_pw, "new_password": "short"},
    )
    assert bad_cp.status_code in (400, 422)

    new_pw = "SmileRotated!2027"
    cp = client.post(
        "/api/auth/change-password",
        headers=h1,
        json={"current_password": strong_pw, "new_password": new_pw},
    )
    assert cp.status_code == 200, cp.text
    assert "tokens" in cp.json()
    fresh_access = cp.json()["tokens"]["access_token"]
    fresh_refresh = cp.json()["tokens"]["refresh_token"]

    # Old access and old refresh tokens must now fail with 401
    assert client.get("/api/auth/me", headers=h1).status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": refresh_1}).status_code == 401

    # Fresh refresh token rotates once; reuse of old fresh_refresh fails with 401
    rot = client.post("/api/auth/refresh", json={"refresh_token": fresh_refresh})
    assert rot.status_code == 200, rot.text
    refresh_rot = rot.json()["refresh_token"]
    assert client.post("/api/auth/refresh", json={"refresh_token": fresh_refresh}).status_code == 401

    # Logout works even without Authorization header and revokes refresh token
    out = client.post("/api/auth/logout", json={"refresh_token": refresh_rot})
    assert out.status_code == 200
    assert client.post("/api/auth/refresh", json={"refresh_token": refresh_rot}).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {fresh_access}"}).status_code in (200, 401)

    # Brute-force lockout after 5 failed attempts -> HTTP 429
    for _ in range(4):
        fail = client.post("/api/auth/login", json={"username": uname, "password": "WrongPassword!1"})
        assert fail.status_code == 401
    fifth = client.post("/api/auth/login", json={"username": uname, "password": "WrongPassword!1"})
    assert fifth.status_code == 429
    blocked = client.post("/api/auth/login", json={"username": uname, "password": new_pw})
    assert blocked.status_code == 429

    admin_h = _login(client, "supervisor_demo")
    assert client.post(
        "/api/auth/register",
        headers=admin_h,
        json={"username": f"esc_{uuid.uuid4().hex[:6]}", "full_name": "Escalate", "password": "SmileSecure!987", "role": "admin"},
    ).status_code == 403
    assert client.post(
        "/api/auth/register",
        headers=admin_h,
        json={"username": f"clin_{uuid.uuid4().hex[:6]}", "full_name": "Provisioned Clinician", "password": "SmileSecure!987", "role": "clinician"},
    ).status_code == 201

    assert client.get("/api/audit/verify", headers=admin_h).json()["valid"] is True
    with SessionLocal() as db:
        lockout_ev = db.query(AuditEvent).filter(AuditEvent.action == "auth.login_lockout").first()
        assert lockout_ev is not None


def test_trajectory_and_fhir_include_multihead_predictions(client: TestClient):
    chw_h = _login(client, "chw_demo")
    children = client.get("/api/children", headers=chw_h).json()["items"]
    cid = next(c for c in children if c.get("latest_triage") is not None)["id"]
    traj = client.get(f"/api/children/{cid}/trajectory", headers=chw_h)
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
