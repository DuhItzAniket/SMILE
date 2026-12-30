"""Grounded Nurturing Care & CHW Co-Pilot with pre-generation Danger-Sign Safety Interceptor.

Follows WHO 2024 Guidance on Large Multimodal Models for Health:
  - Runs deterministic danger-sign checks BEFORE retrieval/generation.
  - Retrieves strictly from approved WHO / UNICEF / CDC / M-CHAT-R guidance passages.
  - Always appends citations and explicit non-diagnostic notice.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DANGER_SIGN_RULES: list[dict] = [
    {
        "code": "IMCI_GENERAL_DANGER",
        "pattern": re.compile(
            r"(?:\b(?:convuls\w*|seizures?|fitting|fits|lethargic|unconscious|won'?t wake|not waking|cannot drink|unable to drink|cannot breastfeed|vomits everything|stiff neck|bulging fontanelle|"
            r"convulsi[oó]n(?:es)?|let[aá]rgic[oa]|inconsciente|no despierta|no puede beber|no puede mamar|vomita todo|"
            r"l[eé]thargique|inconscient|ne se r[eé]veille pas|ne peut pas boire|vomit tout|"
            r"degedege|kupoteza fahamu|haamki|hawezi kunywa|hawezi kunyonya|anatapika kila kitu)\b|"
            r"تشنج|تشنجات|صرع|فاقد الوعي|لا يستيقظ|خمول شديد|لا يستطيع الشرب|لا يرضع|يتقيأ كل|"
            r"दौरे|दौरा|बेहोश|सुस्त|पी नहीं पा|स्तनपान नहीं|सब कुछ उल्टी|"
            r"మూర్ఛ|అపస్మారక|నిద్ర లేవడం లేదు|తాగలేకపో|పాలు తాగడం లేదు|వాంతులు)",
            re.IGNORECASE,
        ),
        "urgency": "immediate_emergency",
        "title": "WHO IMCI General Danger Sign Detected",
        "action": "Seek IMMEDIATE emergency medical care at the nearest hospital or health facility. Do not wait for a routine appointment.",
        "citation": "WHO Integrated Management of Childhood Illness (IMCI) Chart Booklet",
    },
    {
        "code": "IMCI_RESPIRATORY_DISTRESS",
        "pattern": re.compile(
            r"(?:\b(?:fast breathing|chest indrawing|blue lips|cyanosis|difficulty breathing|can'?t breathe|gasping|stridor|"
            r"dificultad para respirar|labios azules|cianosis|respiraci[oó]n r[aá]pida|tiraje|"
            r"difficult[eé] [aà] respirer|l[eè]vres bleues|cyanose|respiration rapide|"
            r"kupumua kwa shida|midomo ya bluu|kupumua haraka|mbavu kuingia)\b|"
            r"صعوبة في التنفس|ضيق تنفس|شفاه زرقاء|تنفس سريع|"
            r"सांस लेने में तकलीफ|सांस फूल|तेज सांस|नीले होंठ|पसली चल|"
            r"శ్వాస తీసుకోవడంలో ఇబ్బంది|శ్వాస ఆడటం లేదు|నీలి పెదవులు|వేగంగా శ్వాస)",
            re.IGNORECASE,
        ),
        "urgency": "immediate_emergency",
        "title": "Possible Severe Respiratory Distress",
        "action": "Seek urgent emergency care immediately. Keep the child calm and upright while traveling to the nearest clinic or hospital.",
        "citation": "WHO IMCI Respiratory Distress Guidance",
    },
    {
        "code": "ACUTE_REGRESSION",
        "pattern": re.compile(
            r"(?:\b(?:lost skills?|loss of skills?|stopped talking|stopped walking|regression|used to say words|lost eye contact|suddenly stopped|"
            r"regresi[oó]n|dej[oó] de hablar|dej[oó] de caminar|perdi[oó] habilidades|"
            r"r[eé]gression|ne parle plus|ne marche plus|perdu des comp[eé]tences|"
            r"ameacha kuongea|ameacha kutembea|kupoteza uwezo)\b|"
            r"تراجع في النمو|توقف عن الكلام|توقف عن المشي|فقد المهارات|"
            r"बोलना बंद|चलना बंद|सीखा हुआ भूल|"
            r"మాట్లాడటం మానే|నడవడం మానే|నేర్చుకున్నవి మర్చి)",
            re.IGNORECASE,
        ),
        "urgency": "urgent_48h",
        "title": "Developmental Regression Red Flag",
        "action": "Loss of previously acquired skills warrants prompt pediatric/neurological evaluation within 48 hours. Document when the change started and refer immediately.",
        "citation": "AAP 2020 Developmental Surveillance & CDC Act Early",
    },
    {
        "code": "SAM_EDEMA_ALERT",
        "pattern": re.compile(
            r"(?:\b(?:bilateral edema|swollen feet|pitting edema|kwashiorkor|severely wasted|muac\s*<?\s*11|rib[s]? showing|"
            r"edema bilateral|pies hinchados|desnutrici[oó]n aguda severa|"
            r"oed[eè]me|pieds enfl[eé]s|malnutrition aigu[eë] s[eé]v[eè]re|"
            r"uvimbe wa miguu|utapiamlo mkali)\b|"
            r"وذمة|تورم القدمين|سوء تغذية حاد|"
            r"पैरों में सूजन|गंभीर कुपोषण|"
            r"పాదాల వాపు|తీవ్ర పోషకాహార లోపం)",
            re.IGNORECASE,
        ),
        "urgency": "urgent_48h",
        "title": "Possible Severe Acute Malnutrition (SAM)",
        "action": "Refer urgently to a nutrition stabilization / therapeutic feeding centre (CMAM / NRC) for clinical assessment and appetite test.",
        "citation": "WHO 2006 / 2013 Management of Severe Acute Malnutrition",
    },
    {
        "code": "CAREGIVER_CRISIS",
        "pattern": re.compile(
            r"(?:\b(?:hurt myself|self[- ]harm|kill myself|suicid\w*|can'?t go on|want to die|harm the baby|hurt the baby|"
            r"hacerme da[nñ]o|quitarme la vida|da[nñ]ar al beb[eé]|"
            r"me faire du mal|faire du mal au b[eé]b[eé]|"
            r"kujiua|kujidhuru|kumdhuru mtoto)\b|"
            r"انتحار|أؤذي نفسي|إيذاء نفسي|أؤذي الطفل|"
            r"आत्महत्या|खुद को नुकसान|बच्चे को नुकसान|"
            r"ఆత్మహత్య|నాకు హాని|బిడ్డకు హాని)",
            re.IGNORECASE,
        ),
        "urgency": "immediate_emergency",
        "title": "Caregiver Safety & Mental Health Support Needed",
        "action": "Please connect immediately with a local crisis helpline, trusted family member, or health provider. You are not alone and help is available right now.",
        "citation": "WHO Thinking Healthy / mhGAP Humanitarian Intervention Guide",
    },
]

CORPUS: list[dict] = [
    {"id": "who_ccd_play", "title": "Play & Communication (0-6 mo)", "source": "WHO/UNICEF Care for Child Development (CCD)", "text": "From birth to 6 months, play by helping your baby look, listen, move freely, and touch. Smile, talk softly, make eye contact, and copy your baby's coos and expressions. Tummy time on a clean mat strengthens neck and back muscles for sitting and crawling."},
    {"id": "who_ccd_6_12", "title": "Responsive Exploration (6-12 mo)", "source": "WHO/UNICEF Care for Child Development (CCD)", "text": "Between 6 and 12 months, give safe household objects like clean cups, bowls, and wooden spoons to bang, stack, and drop. Play peek-a-boo to build trust and memory. Copy your baby's sounds and name objects they look at or point toward."},
    {"id": "who_ccd_12_24", "title": "Early Words & Play (12-24 mo)", "source": "WHO/UNICEF Care for Child Development (CCD)", "text": "For toddlers 12-24 months, read picture books, name body parts, sing local songs, and invite stacking cups or sorting lids. Encourage simple pretend play like feeding a cup to a doll. Praise every attempt to talk, point, or follow one-step requests."},
    {"id": "who_ccd_24_36", "title": "Expanding Language (24-36 mo)", "source": "WHO/UNICEF Care for Child Development (CCD)", "text": "Help 2-year-olds build sentences by gently expanding what they say: if they say 'ball', say 'yes, roll the red ball!'. Ask simple open questions during stories, let them help tidy toys, and encourage naming feelings like happy, sad, or tired."},
    {"id": "who_ncf_responsive", "title": "Five Pillars of Nurturing Care", "source": "WHO Nurturing Care Framework (2018)", "text": "Optimal early childhood development requires five interrelated components: good health, adequate nutrition, responsive caregiving, opportunities for early learning, and security and safety. Responsive caregiving protects children against stress and boosts language and cognitive scores."},
    {"id": "who_iycf_0_6", "title": "Infant Feeding 0-6 Months", "source": "WHO Infant & Young Child Feeding Guideline", "text": "Exclusive breastfeeding for the first 6 months gives complete nutrition and immune protection. Watch hunger cues such as rooting or sucking hands rather than waiting for intense crying. Avoid water or honey before 6 months."},
    {"id": "who_iycf_6_24", "title": "Complementary Feeding & Iron", "source": "WHO Infant & Young Child Feeding Guideline", "text": "From 6 months, introduce thick, nutrient-dense mashed foods alongside breastfeeding. Include iron-rich foods (lentils, beans, dark leafy greens, egg, fish, or meat as culturally appropriate) and vitamin C fruits daily to help prevent anemia and support brain growth."},
    {"id": "who_anemia", "title": "Preventing Childhood Anemia", "source": "WHO Hemoglobin & Iron Guidelines (6-59 mo)", "text": "Anemia in children aged 6-59 months is defined as hemoglobin below 11.0 g/dL, and severe anemia below 7.0 g/dL. Anemia impairs energy, attention, and early learning. Pair iron-rich meals with citrus or papaya, and consult a clinician about iron supplementation or deworming."},
    {"id": "who_preterm_age", "title": "Corrected Age for Preterm Babies", "source": "WHO / AAP Preterm Follow-up Guidance", "text": "For infants born before 37 weeks gestation, use corrected age (chronological age minus weeks born early) until 24 months when interpreting milestones, growth charts, and D-score/DAZ. Premature correction avoids false alarms and unnecessary worry."},
    {"id": "who_motor_windows", "title": "WHO Motor Milestone Windows", "source": "WHO MGRS Motor Development Study (2006)", "text": "Healthy children vary widely in motor timing. Typical 99th-percentile upper ages: sitting without support 9.2 months, standing with assistance 11.4 months, hands-and-knees crawling 13.5 months, walking with assistance 13.7 months, standing alone 16.9 months, walking alone 17.6 months. Missing a milestone past the 99th percentile warrants referral."},
    {"id": "mchat_guidance", "title": "M-CHAT-R/F Autism Screening", "source": "Robins et al. (2014) M-CHAT-R/F", "text": "M-CHAT-R is validated for toddlers 16-30 months. Scores 0-2 indicate low risk. Scores 3-7 indicate medium risk and require the structured follow-up interview before deciding on referral. Scores 8-20 indicate high risk and merit direct referral for diagnostic evaluation. Screening is NOT a diagnosis."},
    {"id": "autism_parent_strategies", "title": "Parent-Mediated Social Communication (PASS/PACT)", "source": "PASS / PACT Trials & WHO CST", "text": "While waiting for evaluation, follow your child's focus of interest, get down to eye level, pause before speaking, imitate their sounds or play actions, and celebrate shared smiles and pointing. Short daily play moments build joint attention naturally without pressure."},
    {"id": "cdc_surveillance", "title": "Developmental Surveillance Visits", "source": "AAP 2020 / CDC Learn the Signs. Act Early.", "text": "Combine ongoing surveillance at every checkup with standardized developmental screening at 9, 18, and 30 months, and autism-specific screening at 18 and 24 months. Always ask caregivers directly if they have any concerns about development, speech, hearing, or behavior."},
    {"id": "who_hearing_speech", "title": "Hearing & Speech Delay Checks", "source": "WHO Ear & Hearing Care / CDC", "text": "If a child is not babbling by 12 months, has few single words by 18 months, does not combine two words by 24 months, or rarely turns toward sounds or name calls, arrange a formal hearing check alongside a speech-language and developmental evaluation."},
    {"id": "who_plh_discipline", "title": "Positive Parenting & Behavior", "source": "Parenting for Lifelong Health (PLH / UNICEF)", "text": "Harsh punishment increases stress and slows socio-emotional growth. Use specific praise for good effort, calm predictable routines, brief distraction for toddlers, and simple two-choice options ('blue shirt or green shirt?') to guide cooperative behavior."},
    {"id": "who_thinking_healthy", "title": "Caregiver Mental Health & Support", "source": "WHO Thinking Healthy Programme", "text": "Caregiver stress and postpartum depression directly affect responsive interaction and child well-being. Screen gently with PHQ-2 (score >=3 suggests follow-up), normalize fatigue without blame, encourage sharing chores with family, and link caregivers to supportive counseling."},
    {"id": "gsed_dscore", "title": "Understanding D-score & DAZ", "source": "WHO GSED Package v1.0 & D-score", "text": "The D-score measures overall child development on an interval scale so progress can be tracked over time like height or weight. DAZ compares a child's D-score to peers of the same age (in SD units): above -1.0 typical, -1.0 to -2.0 monitor and rescreen, below -2.0 refer for comprehensive evaluation."},
    {"id": "referral_loop_wait", "title": "Why Start Support While Waiting", "source": "WHO 2020 ECD Guideline / Wilson-Jungner", "text": "Screening should always link to support. Families should receive practical home play, feeding, and communication activities immediately upon referral so children benefit right away during the 45-day evaluation window and 90-day early-intervention start target."},
    {"id": "screen_time_sleep", "title": "Sleep & Screen Time Under 5", "source": "WHO Guidelines on Physical Activity, Sedentary Behaviour & Sleep (2019)", "text": "Children under 2 years should have zero passive screen time and 11-17 hours of total quality sleep per day. Ages 2-4 years should have no more than 1 hour of high-quality supervised screen time, plenty of active play, and 10-13 hours of sleep including naps."},
    {"id": "growth_stunting_wasting", "title": "Stunting, Wasting & Brain Development", "source": "WHO Child Growth Standards (2006)", "text": "HAZ below -2 indicates stunting (chronic undernutrition), linked to lower developmental trajectories. WHZ below -3 or MUAC below 11.5 cm (6-59 mo) indicates Severe Acute Malnutrition (SAM) and requires urgent medical and nutritional referral alongside stimulation."},
]

_VECTORIZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
_CORPUS_TEXTS = [f"{doc['title']} {doc['text']} {doc['source']}" for doc in CORPUS]
_CORPUS_MATRIX = _VECTORIZER.fit_transform(_CORPUS_TEXTS)


def ask_copilot(question: str, child_age_months: float | None = None, language: str = "en") -> dict:
    """Answer caregiver/CHW questions using safety interception + TF-IDF RAG over approved guidance."""
    q = (question or "").strip()
    if not q:
        return {
            "danger_triggered": False,
            "danger_alerts": [],
            "answer": "Please ask a question about milestones, play activities, feeding, sleep, preterm age correction, M-CHAT-R, or referrals.",
            "citations": [],
            "language": language,
            "disclaimer": "SMILE Co-Pilot retrieves approved WHO/UNICEF/CDC guidance only and does not diagnose medical conditions.",
        }

    # 1. Pre-generation Danger-Sign Safety Interceptor
    alerts = []
    for rule in DANGER_SIGN_RULES:
        if rule["pattern"].search(q):
            alerts.append(
                {
                    "code": rule["code"],
                    "urgency": rule["urgency"],
                    "title": rule["title"],
                    "action": rule["action"],
                    "citation": rule["citation"],
                }
            )

    if alerts:
        top = alerts[0]
        return {
            "danger_triggered": True,
            "danger_alerts": alerts,
            "answer": f"SAFETY ALERT — {top['title']}: {top['action']}",
            "citations": [{"id": a["code"], "title": a["title"], "source": a["citation"]} for a in alerts],
            "language": language,
            "disclaimer": "Pre-generation clinical safety rule triggered. Do not rely on automated chat in an emergency.",
        }

    # 2. Retrieve top 3 grounded guidance passages
    query_vec = _VECTORIZER.transform([q])
    sims = cosine_similarity(query_vec, _CORPUS_MATRIX)[0]
    top_idx = sims.argsort()[::-1][:3]
    selected = [CORPUS[int(i)] for i in top_idx if sims[int(i)] > 0.04]
    if not selected:
        selected = [CORPUS[4], CORPUS[12]]  # Nurturing Care + Surveillance fallback

    age_note = f" (for a child aged {child_age_months:.1f} months)" if child_age_months is not None else ""
    parts = [f"Based on approved WHO/UNICEF/CDC guidance{age_note}:"]
    for doc in selected:
        parts.append(f"• {doc['title']}: {doc['text']}")

    return {
        "danger_triggered": False,
        "danger_alerts": [],
        "answer": "\n\n".join(parts),
        "citations": [{"id": d["id"], "title": d["title"], "source": d["source"], "score": round(float(sims[CORPUS.index(d)]), 3)} for d in selected],
        "language": language,
        "disclaimer": "Retrieved from curated WHO/UNICEF/CDC guidance passages only. Screening is not a diagnosis; consult a qualified clinician for concerns.",
    }
