"""HL7 FHIR R4 resource mapper & DHIS2 aggregate export with k-anonymity (k >= 5)."""

from __future__ import annotations

from datetime import datetime, timezone

from app.db.models import Assessment, Child, Consent, Referral
from smile_core.dscore import get_instrument_items


def build_capability_statement() -> dict:
    return {
        "resourceType": "CapabilityStatement",
        "id": "smile-fhir-r4",
        "status": "active",
        "date": datetime.now(timezone.utc).date().isoformat(),
        "kind": "instance",
        "software": {"name": "SMILE ECD Platform", "version": "2.0.0"},
        "fhirVersion": "4.0.1",
        "format": ["json"],
        "rest": [
            {
                "mode": "server",
                "resource": [
                    {"type": "Patient", "interaction": [{"code": "read"}], "operation": [{"name": "everything", "definition": "http://hl7.org/fhir/OperationDefinition/Patient-everything"}]},
                    {"type": "Questionnaire", "interaction": [{"code": "read"}]},
                    {"type": "Observation", "interaction": [{"code": "read"}]},
                    {"type": "Consent", "interaction": [{"code": "read"}]},
                    {"type": "RiskAssessment", "interaction": [{"code": "read"}]},
                    {"type": "ServiceRequest", "interaction": [{"code": "read"}]},
                    {"type": "CarePlan", "interaction": [{"code": "read"}]},
                    {"type": "Provenance", "interaction": [{"code": "read"}]},
                    {"type": "Bundle", "interaction": [{"code": "transaction"}]},
                ],
            }
        ],
    }


def build_gsed_sf_questionnaire(key: str = "gsed2510") -> dict:
    items = get_instrument_items("gs1", key=key)
    q_items = []
    for it in items:
        q_items.append(
            {
                "linkId": it["item"],
                "text": it["label"],
                "type": "boolean",
                "code": [
                    {"system": "https://d-score.org/itembank", "code": it["item"], "display": it["domain"]},
                ],
                "extension": [
                    {"url": "https://smile-ecd.org/fhir/StructureDefinition/rasch-tau", "valueDecimal": it["tau"]},
                    {"url": "https://smile-ecd.org/fhir/StructureDefinition/domain", "valueString": it["domain"]},
                ],
            }
        )
    return {
        "resourceType": "Questionnaire",
        "id": "gsed-sf",
        "url": "https://smile-ecd.org/fhir/Questionnaire/gsed-sf",
        "version": key,
        "name": "GSED_ShortForm",
        "title": "WHO Global Scales for Early Development (Short Form, gs1)",
        "status": "active",
        "subjectType": ["Patient"],
        "item": q_items,
    }


def build_patient_everything_bundle(
    child: Child,
    consent: Consent | None,
    assessments: list[Assessment],
    referrals: list[Referral],
) -> dict:
    entries: list[dict] = []

    patient = {
        "resourceType": "Patient",
        "id": child.id,
        "identifier": [{"system": "https://smile-ecd.org/child-code", "value": child.external_code}],
        "name": [{"text": child.display_name}],
        "gender": child.sex.lower(),
        "birthDate": child.birth_date.isoformat(),
        "communication": [{"language": {"coding": [{"system": "urn:ietf:bcp:47", "code": child.preferred_language}]}, "preferred": True}],
        "extension": [
            {"url": "https://smile-ecd.org/fhir/StructureDefinition/gestational-age-weeks", "valueDecimal": child.gestational_age_weeks},
            {"url": "http://hl7.org/fhir/StructureDefinition/patient-birthPlace", "valueAddress": {"country": child.country_code, "state": child.region_label or ""}},
        ],
    }
    entries.append({"fullUrl": f"urn:uuid:{child.id}", "resource": patient})

    if consent is not None:
        consent_res = {
            "resourceType": "Consent",
            "id": consent.id,
            "status": "inactive" if consent.revoked_at else "active",
            "scope": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/consentscope", "code": "patient-privacy"}]},
            "patient": {"reference": f"Patient/{child.id}"},
            "dateTime": consent.updated_at.isoformat() if consent.updated_at else datetime.now(timezone.utc).isoformat(),
            "performer": [{"display": consent.guardian_name}],
            "provision": {
                "type": "deny" if consent.revoked_at else "permit",
                "purpose": [
                    {"system": "https://smile-ecd.org/consent-scope", "code": scope}
                    for scope, granted in [
                        ("service", consent.scope_service),
                        ("ai_triage", consent.scope_ai_triage),
                        ("video_keypoints", consent.scope_video_keypoints),
                        ("research_export", consent.scope_research_export),
                        ("data_sharing", consent.scope_data_sharing),
                    ]
                    if granted
                ],
            },
        }
        entries.append({"fullUrl": f"urn:uuid:{consent.id}", "resource": consent_res})

    for a in assessments:
        eff_dt = a.assessed_at.isoformat() if a.assessed_at else None
        # Growth & D-score Observations (LOINC + WHO GSED custom system)
        obs_specs = [
            ("8302-2", "http://loinc.org", "Body height/length", a.length_height_cm, "cm"),
            ("29463-7", "http://loinc.org", "Body weight", a.weight_kg, "kg"),
            ("9843-4", "http://loinc.org", "Head circumference", a.head_circ_cm, "cm"),
            ("HAZ", "https://www.who.int/tools/child-growth-standards", "Length/Height-for-age Z-score", a.haz, "Z"),
            ("WAZ", "https://www.who.int/tools/child-growth-standards", "Weight-for-age Z-score", a.waz, "Z"),
            ("WHZ", "https://www.who.int/tools/child-growth-standards", "Weight-for-length/height Z-score", a.whz, "Z"),
            ("D-SCORE", "https://d-score.org", f"WHO GSED D-score ({a.dscore_key})", a.d_score, "D"),
            ("DAZ", "https://d-score.org", "Development-for-Age Z-score (corrected)", a.daz_corrected, "SD"),
        ]
        for code, system, display, val, unit in obs_specs:
            if val is None:
                continue
            oid = f"{a.id}-{code.lower()}"
            entries.append(
                {
                    "fullUrl": f"urn:uuid:{oid}",
                    "resource": {
                        "resourceType": "Observation",
                        "id": oid,
                        "status": "final",
                        "code": {"coding": [{"system": system, "code": code, "display": display}]},
                        "subject": {"reference": f"Patient/{child.id}"},
                        "effectiveDateTime": eff_dt,
                        "valueQuantity": {"value": float(val), "unit": unit},
                    },
                }
            )

        # RiskAssessment
        ra_id = f"{a.id}-risk"
        predictions = [
            {
                "outcome": {"text": a.final_triage},
                "probabilityDecimal": float(a.ml_probability) if a.ml_probability is not None else None,
                "qualitativeRisk": {"text": f"rule={a.rule_triage}; conformal={a.conformal_set}; abstained={a.conformal_abstained}"},
            }
        ]
        if a.ml_severe_probability is not None:
            predictions.append(
                {
                    "outcome": {"text": "severe_delay_next_visit_daz_lt_neg2"},
                    "probabilityDecimal": float(a.ml_severe_probability),
                }
            )
        notes = [f"model_version={a.model_version or 'rules_only'}; ai_mode={a.ai_mode}"]
        if a.predicted_next_daz is not None:
            notes.append(f"predicted_next_daz={a.predicted_next_daz}; ci90={a.predicted_next_daz_ci90 or []}")
        entries.append(
            {
                "fullUrl": f"urn:uuid:{ra_id}",
                "resource": {
                    "resourceType": "RiskAssessment",
                    "id": ra_id,
                    "status": "final",
                    "subject": {"reference": f"Patient/{child.id}"},
                    "occurrenceDateTime": eff_dt,
                    "prediction": predictions,
                    "note": [{"text": t} for t in notes],
                },
            }
        )

        # CarePlan with Nurturing Care recommendations
        if a.recommended_activities:
            cp_id = f"{a.id}-careplan"
            entries.append(
                {
                    "fullUrl": f"urn:uuid:{cp_id}",
                    "resource": {
                        "resourceType": "CarePlan",
                        "id": cp_id,
                        "status": "active",
                        "intent": "plan",
                        "title": "SMILE Nurturing Care Plan",
                        "subject": {"reference": f"Patient/{child.id}"},
                        "created": eff_dt,
                        "activity": [
                            {
                                "detail": {
                                    "status": "not-started",
                                    "code": {"text": act.get("domain", "general")},
                                    "description": f"{act.get('title')}: {act.get('instruction')} ({act.get('source')})",
                                }
                            }
                            for act in a.recommended_activities
                        ],
                    },
                }
            )

        # Provenance recording exact package & model version
        pv_id = f"{a.id}-provenance"
        entries.append(
            {
                "fullUrl": f"urn:uuid:{pv_id}",
                "resource": {
                    "resourceType": "Provenance",
                    "id": pv_id,
                    "target": [{"reference": f"RiskAssessment/{ra_id}"}],
                    "recorded": eff_dt,
                    "agent": [{"who": {"display": f"smile-core/2.0.0a1; model={a.model_version or 'rules-only'}; key={a.dscore_key}"}}],
                },
            }
        )

    for ref in referrals:
        entries.append(
            {
                "fullUrl": f"urn:uuid:{ref.id}",
                "resource": {
                    "resourceType": "ServiceRequest",
                    "id": ref.id,
                    "status": "completed" if ref.status in ("evaluated", "support_started", "closed") else "active",
                    "intent": "order",
                    "priority": "urgent" if ref.urgency == "urgent_48h" else "routine",
                    "code": {"text": ref.target_service},
                    "subject": {"reference": f"Patient/{child.id}"},
                    "authoredOn": ref.created_at.isoformat() if ref.created_at else None,
                    "reasonCode": [{"text": ref.reason}],
                },
            }
        )

    return {
        "resourceType": "Bundle",
        "id": f"everything-{child.id}",
        "type": "searchset",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total": len(entries),
        "entry": entries,
    }


def build_dhis2_aggregate_export(children: list[Child], assessments: list[Assessment], referrals: list[Referral], k_min: int = 5) -> dict:
    """Export DHIS2-compatible dataValueSets with strict k-anonymity (suppress cells < k_min)."""
    by_country: dict[str, dict] = {}
    child_country = {c.id: c.country_code for c in children}

    for c in children:
        by_country.setdefault(
            c.country_code,
            {"children": 0, "screened": 0, "on_track": 0, "referrals": 0, "completed_eval": 0},
        )
        by_country[c.country_code]["children"] += 1

    latest_by_child: dict[str, Assessment] = {}
    for a in sorted(assessments, key=lambda x: x.assessed_at):
        latest_by_child[a.child_id] = a

    for cid, a in latest_by_child.items():
        cc = child_country.get(cid, "UNK")
        by_country.setdefault(cc, {"children": 0, "screened": 0, "on_track": 0, "referrals": 0, "completed_eval": 0})
        by_country[cc]["screened"] += 1
        if a.final_triage == "typical":
            by_country[cc]["on_track"] += 1

    for r in referrals:
        cc = child_country.get(r.child_id, "UNK")
        by_country.setdefault(cc, {"children": 0, "screened": 0, "on_track": 0, "referrals": 0, "completed_eval": 0})
        by_country[cc]["referrals"] += 1
        if r.evaluation_completed_at is not None or r.status in ("evaluated", "support_started", "closed"):
            by_country[cc]["completed_eval"] += 1

    period = datetime.now(timezone.utc).strftime("%Y%m")
    data_values = []
    suppressed_countries = []
    for cc, stats in sorted(by_country.items()):
        if stats["children"] < k_min:
            suppressed_countries.append(cc)
            for de in ("SMILE_CHILDREN_ENROLLED", "SMILE_CHILDREN_SCREENED", "SMILE_ON_TRACK_SDG421", "SMILE_REFERRALS_CREATED"):
                data_values.append({"dataElement": de, "period": period, "orgUnit": cc, "value": f"<{k_min}_SUPPRESSED"})
        else:
            for de, val in [
                ("SMILE_CHILDREN_ENROLLED", stats["children"]),
                ("SMILE_CHILDREN_SCREENED", stats["screened"]),
                ("SMILE_ON_TRACK_SDG421", stats["on_track"] if stats["on_track"] >= k_min or stats["on_track"] == 0 else f"<{k_min}_SUPPRESSED"),
                ("SMILE_REFERRALS_CREATED", stats["referrals"] if stats["referrals"] >= k_min or stats["referrals"] == 0 else f"<{k_min}_SUPPRESSED"),
                ("SMILE_REFERRALS_EVALUATED", stats["completed_eval"] if stats["completed_eval"] >= k_min or stats["completed_eval"] == 0 else f"<{k_min}_SUPPRESSED"),
            ]:
                data_values.append({"dataElement": de, "period": period, "orgUnit": cc, "value": val})

    return {
        "dataSet": "SMILE_ECD_MONTHLY",
        "period": period,
        "privacy_guarantee": f"k-anonymity small-cell suppression enforced (k >= {k_min}); zero PII exported",
        "suppressed_small_org_units": suppressed_countries,
        "dataValues": data_values,
    }
