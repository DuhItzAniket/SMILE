"""Evidence-graded Nurturing Care activity library (WHO CCD / WHO 2020 ECD Guideline / Reach Up).

Every recommended activity is routine-embedded (5-15 min/day), uses household items, and cites its
WHO/UNICEF evidence framework. These start immediately as 'activities while waiting' for any referral.
"""

from __future__ import annotations

ACTIVITY_LIBRARY: list[dict] = [
    # 0-6 months
    {"id": "nc_0_6_lang_1", "age_band": "0-6m", "min_m": 0, "max_m": 6, "domain": "language", "duration_min": 5, "routine": "Feeding / changing", "title": "Back-and-forth cooing", "instruction": "Look into your baby's eyes, smile, and repeat back the soft sounds and coos they make. Pause and wait for their turn.", "source": "WHO/UNICEF Care for Child Development (CCD)"},
    {"id": "nc_0_6_gm_1", "age_band": "0-6m", "min_m": 0, "max_m": 6, "domain": "gross_motor", "duration_min": 10, "routine": "Awake playtime", "title": "Supervised tummy time", "instruction": "Place your awake baby on their tummy on a clean cloth for a few minutes at a time; sit at eye level and encourage them to lift their head.", "source": "WHO 2020 ECD Guidelines / Nurturing Care"},
    {"id": "nc_0_6_fm_1", "age_band": "0-6m", "min_m": 0, "max_m": 6, "domain": "fine_motor", "duration_min": 5, "routine": "Awake playtime", "title": "Track a bright cloth or rattle", "instruction": "Slowly move a colorful cloth or safe rattle side to side about 25 cm from your baby's face so their eyes and head follow it.", "source": "WHO/UNICEF CCD"},
    {"id": "nc_0_6_se_1", "age_band": "0-6m", "min_m": 0, "max_m": 6, "domain": "social_cognitive", "duration_min": 5, "routine": "Soothing / holding", "title": "Skin-to-skin & responsive smiling", "instruction": "Hold your baby close, respond gently to cries, and smile warmly when they look at your face to build trust and emotional security.", "source": "WHO Nurturing Care Framework"},
    {"id": "nc_0_6_nut_1", "age_band": "0-6m", "min_m": 0, "max_m": 6, "domain": "nutrition", "duration_min": 5, "routine": "Feeding", "title": "Exclusive breastfeeding & responsive cues", "instruction": "Breastfeed exclusively on demand until 6 months, watching for early hunger cues (rooting, hand-to-mouth) and fullness cues.", "source": "WHO Infant & Young Child Feeding (IYCF)"},
    # 6-12 months
    {"id": "nc_6_12_lang_1", "age_band": "6-12m", "min_m": 6, "max_m": 12, "domain": "language", "duration_min": 10, "routine": "Daily chores", "title": "Name what your baby sees", "instruction": "Follow your baby's gaze or pointing and name everyday items (cup, spoon, water, dog) using warm, simple sentences.", "source": "WHO/UNICEF CCD"},
    {"id": "nc_6_12_gm_1", "age_band": "6-12m", "min_m": 6, "max_m": 12, "domain": "gross_motor", "duration_min": 10, "routine": "Floor play", "title": "Reach for a favorite toy", "instruction": "During floor play, place a clean plastic cup or soft ball just out of reach to invite rolling, pivoting, or crawling toward it.", "source": "WHO/UNICEF CCD"},
    {"id": "nc_6_12_fm_1", "age_band": "6-12m", "min_m": 6, "max_m": 12, "domain": "fine_motor", "duration_min": 10, "routine": "Meal prep", "title": "Container fill-and-dump", "instruction": "Give your baby clean cups or bowls and large safe objects (wooden spoons, big lids) to bang together, hold, and pass hand-to-hand.", "source": "WHO 2020 ECD Guidelines / Reach Up"},
    {"id": "nc_6_12_se_1", "age_band": "6-12m", "min_m": 6, "max_m": 12, "domain": "social_cognitive", "duration_min": 5, "routine": "Dressing / bathing", "title": "Peek-a-boo with a scarf", "instruction": "Hide your face briefly behind a clean cloth, say 'Where is baby?', then smile and reveal your face to teach object permanence and joy.", "source": "WHO/UNICEF CCD"},
    {"id": "nc_6_12_nut_1", "age_band": "6-12m", "min_m": 6, "max_m": 12, "domain": "nutrition", "duration_min": 10, "routine": "Mealtime", "title": "Diverse complementary feeding", "instruction": "Offer thick mashed foods alongside breastfeeding, including iron-rich foods (lentils, greens, egg/meat as culturally appropriate).", "source": "WHO IYCF Guideline"},
    # 12-24 months
    {"id": "nc_12_24_lang_1", "age_band": "12-24m", "min_m": 12, "max_m": 24, "domain": "language", "duration_min": 10, "routine": "Before sleep", "title": "Point and talk with pictures", "instruction": "Look at picture books, posters, or family photos together. Ask 'Where is the dog?' and praise every sound, point, or word.", "source": "Reach Up & Learn / Reach Out and Read"},
    {"id": "nc_12_24_lang_2", "age_band": "12-24m", "min_m": 12, "max_m": 24, "domain": "language", "duration_min": 5, "routine": "Dressing / bathing", "title": "One-step playful requests", "instruction": "Ask your toddler to find body parts or hand you a familiar object ('Give me your shoe'), celebrating together when they try.", "source": "WHO/UNICEF CCD"},
    {"id": "nc_12_24_fm_1", "age_band": "12-24m", "min_m": 12, "max_m": 24, "domain": "fine_motor", "duration_min": 10, "routine": "Floor play", "title": "Stacking cups or blocks", "instruction": "Build a small tower with 2-4 cups, plastic containers, or wooden blocks. Knock it down gently and let your toddler try stacking.", "source": "WHO/UNICEF CCD / Reach Up"},
    {"id": "nc_12_24_gm_1", "age_band": "12-24m", "min_m": 12, "max_m": 24, "domain": "gross_motor", "duration_min": 15, "routine": "Outdoor play", "title": "Roll, kick, and walk together", "instruction": "Roll or gently kick a soft ball back and forth in a safe open space, cheering each push, step, or squat to pick it up.", "source": "WHO Nurturing Care Framework"},
    {"id": "nc_12_24_se_1", "age_band": "12-24m", "min_m": 12, "max_m": 24, "domain": "social_cognitive", "duration_min": 10, "routine": "Kitchen play", "title": "Simple pretend play", "instruction": "Give your toddler a cup and spoon to 'feed' a doll, toy animal, or you. Follow their lead and narrate what is happening.", "source": "PASS / PACT & WHO/UNICEF CCD"},
    {"id": "nc_12_24_nut_1", "age_band": "12-24m", "min_m": 12, "max_m": 24, "domain": "nutrition", "duration_min": 10, "routine": "Family meals", "title": "Sit together & self-feed", "instruction": "Seat your child with the family at meals, offer varied fruits/vegetables/proteins, and let them practice eating with a spoon or clean hands.", "source": "WHO IYCF Guideline"},
    # 24-36 months
    {"id": "nc_24_36_lang_1", "age_band": "24-36m", "min_m": 24, "max_m": 36, "domain": "language", "duration_min": 10, "routine": "Afternoon / bedtime", "title": "Expand short sentences", "instruction": "When your child says 'cup' or 'big bus', expand it gently ('Yes, a big blue bus! Where is it going?') and pause for a reply.", "source": "WHO/UNICEF CCD / Jeong et al. (2021)"},
    {"id": "nc_24_36_fm_1", "age_band": "24-36m", "min_m": 24, "max_m": 36, "domain": "fine_motor", "duration_min": 10, "routine": "Quiet play", "title": "Scribble and sort by color or size", "instruction": "Invite your child to draw freely with chalk or crayons, or sort large household items (cups, cloths, big leaves) by size or color.", "source": "Reach Up & Learn"},
    {"id": "nc_24_36_gm_1", "age_band": "24-36m", "min_m": 24, "max_m": 36, "domain": "gross_motor", "duration_min": 15, "routine": "Outdoor play", "title": "Jump, balance & dance", "instruction": "Play music or clap rhythms for jumping over a chalk line, running safely, and balancing on one foot while holding your hand.", "source": "WHO 2020 ECD Guidelines"},
    {"id": "nc_24_36_se_1", "age_band": "24-36m", "min_m": 24, "max_m": 36, "domain": "social_cognitive", "duration_min": 10, "routine": "Daily routines", "title": "Name feelings & turn-taking", "instruction": "Label emotions gently ('You feel frustrated because the tower fell') and practice taking turns during simple games or tidy-up songs.", "source": "WHO Nurturing Care / Parenting for Lifelong Health"},
    {"id": "nc_24_36_rc_1", "age_band": "24-36m", "min_m": 24, "max_m": 36, "domain": "responsive_caregiving", "duration_min": 10, "routine": "Bedtime / chores", "title": "Specific praise & calm choices", "instruction": "Praise specific effort ('Thank you for putting your shoes by the door') and offer two simple positive choices instead of harsh words.", "source": "Parenting for Lifelong Health (PLH)"},
    # 36-72 months
    {"id": "nc_36_72_lang_1", "age_band": "36-72m", "min_m": 36, "max_m": 72, "domain": "language", "duration_min": 15, "routine": "Evening storytime", "title": "Dialogic storytelling", "instruction": "Share a story or book and ask open-ended questions ('What do you think happens next? Why was the rabbit happy?').", "source": "WHO/UNICEF CCD / Reach Out and Read"},
    {"id": "nc_36_72_fm_1", "age_band": "36-72m", "min_m": 36, "max_m": 72, "domain": "fine_motor", "duration_min": 15, "routine": "Creative play", "title": "Draw people, shapes & stringing", "instruction": "Encourage drawing shapes and family pictures, folding paper boats, or threading large beads onto yarn to prepare hands for writing.", "source": "WHO Nurturing Care Framework"},
    {"id": "nc_36_72_gm_1", "age_band": "36-72m", "min_m": 36, "max_m": 72, "domain": "gross_motor", "duration_min": 20, "routine": "Active play", "title": "Hopscotch, catch & obstacle course", "instruction": "Set up safe chalk squares or cushions for hopping on one foot, catching a bounced ball, and moving under and over obstacles.", "source": "WHO Physical Activity Guidelines (Under 5)"},
    {"id": "nc_36_72_se_1", "age_band": "36-72m", "min_m": 36, "max_m": 72, "domain": "social_cognitive", "duration_min": 15, "routine": "Group / family play", "title": "Counting games & role play", "instruction": "Count spoons while setting the table, play 'shopkeeper' or 'doctor', and let children solve small rules disagreements together.", "source": "WHO/UNICEF CCD / PLH"},
    # Caregiver well-being support (any age)
    {"id": "nc_all_rc_support", "age_band": "0-72m", "min_m": 0, "max_m": 72, "domain": "responsive_caregiving", "duration_min": 10, "routine": "Self-care break", "title": "Caregiver pause & support circle", "instruction": "Raising a young child takes community. Take 10 quiet minutes with slow breaths today and reach out to a trusted family member, friend, or health worker for a hand.", "source": "WHO Thinking Healthy Programme"},
]


def recommend_activities(
    age_months: float,
    domain_residuals: dict[str, float | None] | None = None,
    triage: str = "typical",
    nutrition_flag: bool = False,
    caregiver_distress: bool = False,
    limit: int = 4,
) -> list[dict]:
    """Select evidence-graded daily activities tailored to age and weakest domains."""
    age_m = max(0.0, min(72.0, float(age_months)))
    candidates = [a for a in ACTIVITY_LIBRARY if a["min_m"] <= age_m < a["max_m"] or (age_m >= 72.0 and a["max_m"] == 72)]
    if not candidates:
        candidates = [a for a in ACTIVITY_LIBRARY if a["age_band"] == "12-24m"]

    priority_domains: set[str] = set()
    if domain_residuals:
        scored = [(d, v) for d, v in domain_residuals.items() if v is not None]
        scored.sort(key=lambda x: x[1])  # lowest residual = relatively weaker domain
        for dom, val in scored[:2]:
            if val < 0.0:
                priority_domains.add(dom)
    if nutrition_flag:
        priority_domains.add("nutrition")
    if caregiver_distress:
        priority_domains.add("responsive_caregiving")

    ranked = sorted(
        candidates,
        key=lambda a: (
            0 if a["domain"] in priority_domains else 1,
            0 if (caregiver_distress and a["id"] == "nc_all_rc_support") else 1,
            a["id"],
        ),
    )

    selected = ranked[:limit]
    if caregiver_distress and all(a["id"] != "nc_all_rc_support" for a in selected):
        support = next((a for a in ACTIVITY_LIBRARY if a["id"] == "nc_all_rc_support"), None)
        if support:
            selected = selected[:-1] + [support]

    tag = "Activities while waiting for evaluation" if triage in ("refer", "needs_specialist_review") else "Daily nurturing care plan"
    return [{**a, "plan_context": tag} for a in selected]
