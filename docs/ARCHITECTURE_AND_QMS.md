# Architecture, Privacy & Quality Management (IEC 62304 / ISO 14971-Lite)

## 1. System Architecture
- **Shared Clinical Core (`packages/smile-core`):** Pure Python deterministic implementations of preterm corrected age (AAP/WHO 24-month rule), WHO Child Growth Standards 2006 LMS z-scores (with ±0.7 cm conversion, adjusted tails, BIV flags), exact `D-score/dscore` v2.1.0 Rasch EAP & BCT/LMS DAZ, domain-balanced CAT, M-CHAT-R (reverse items 2/5/12), WHO 6 motor windows, PHQ-2, red flags, and Nurturing Care recommendations.
- **Backend (`backend/app`):** FastAPI + SQLAlchemy 2.0 (SQLite WAL for local dev, PostgreSQL 16 in Docker Compose), Argon2id password hashing (`memory_cost=64 MiB`, `time_cost=3`, `parallelism=4`, transparent rehash on login), password-strength policy, PyJWT 30m access + 7d rotating refresh tokens with JTI revocation (`revoked_tokens` table) and `/logout` revocation, brute-force account lockout (5 attempts → HTTP `429` + audit entry), fail-fast `SMILE_SECRET_KEY` check in production, security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`), RBAC (`chw`, `parent`, `clinician`, `supervisor`, `admin`), zero-CatBoost/LGB ONNX Runtime CPU inference (multi-head stacked monotone ensemble + severe + trajectory forecaster), HL7 FHIR R4 endpoints, DHIS2 k-anonymous export (`SMILE_ECD_MONTHLY`), and SHA-256 hash-chained `audit_events`.
- **Frontend (`frontend/`):** React 18 + Vite + Tailwind CSS + Recharts + jsPDF PWA with 7 languages (`en`, `es`, `fr`, `ar` RTL, `hi`, `te`, `sw`), silent JWT refresh interceptor, Session & Change Password security modal, Web Speech API TTS read-aloud, IndexedDB offline outbox queue with idempotent `client_uuid` sync, and client-side keypoint-only pose checks.

## 2. Privacy & Children's Data Controls (GDPR Art. 8/9 · COPPA · India DPDP Act 2023 §9)
- **Tiered, revocable parental consent** stored per child (`scope_service`, `scope_ai_triage`, `scope_video_keypoints`, `scope_research_export`, `scope_data_sharing`).
- **Hard API enforcement:** `/api/v2/assessments/video-keypoints/evaluate` returns HTTP `403 Forbidden` unless `scope_video_keypoints` is actively granted. Setting `scope_ai_triage = false` disables ONNX scoring while keeping deterministic clinical rules available.
- **Zero raw child video stored or uploaded:** only client-extracted 2D pose keypoint JSON enters the API for `[EXPERIMENTAL — requires CHW confirmation]` kinematic QC.
- **No Aadhaar / national ID numbers** stored in the core schema.
- **Tamper-evident audit chain:** every mutation (including failed logins, lockouts, token refreshes, logouts, and password changes) appends an `AuditEvent` whose SHA-256 digest chains `prev_hash | event_uuid | actor | action | entity | payload`. Verifiable live at `GET /api/v2/audit/verify`.

## 3. Initial ISO 14971-Style Hazard Analysis
| Hazard | Severity | Mitigation Implemented |
|---|---|---|
| False reassurance from ML on severe clinical case | High | Non-overridable deterministic red-flag rules execute outside/before ML fusion (`final_triage = "refer"` invariant). |
| Overconfident ML prediction under cross-country shift | High | Protocol-shortcut removal, country-balanced training weights, Platt calibration, and Mondrian conformal abstention (`needs_specialist_review`). |
| Unconsented child video/pose processing | Very High | On-device keypoints only (zero raw video) + backend HTTP 403 gate on `scope_video_keypoints`. |
| LLM hallucination during acute illness | Very High | Pre-generation deterministic IMCI/regression/crisis danger-sign interceptor runs before TF-IDF retrieval; zero free-form diagnosis generation. |
| Duplicate or lost offline records | Medium | IndexedDB outbox queue + unique `client_uuid` idempotent ingestion on `POST /api/v2/sync/batch`. |
| Small-group re-identification in analytics | High | DHIS2 aggregate export enforces `k >= 5` suppression (`<5_SUPPRESSED`). |
| Unauthorized modification of clinical outcome labels | High | `clinician_reference_outcome` restricted to `clinician` / `supervisor` / `admin` roles; logged in SHA-256 audit chain. |
| Regulatory classification creep (EU MDR Rule 11 / FDA / CDSCO) | High | `SMILE_AI_MODE=shadow` flag allows running deterministic rules-only while logging ML outputs for prospective evaluation prior to SaMD clearance. |
