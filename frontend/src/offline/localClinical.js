/**
 * Instant client-side preview rules for offline field visits (before server-side WHO/ONNX sync).
 * Exact WHO LMS & Rasch EAP scoring is authoritatively reconciled by smile-core on sync.
 */
const MCHAT_REVERSE = new Set([2, 5, 12]);
const WHO_MOTOR_P99 = {
  sitting_without_support: 9.2,
  standing_with_assistance: 11.4,
  hands_and_knees_crawling: 13.5,
  walking_with_assistance: 13.7,
  standing_alone: 16.9,
  walking_alone: 17.6,
};

export function localPreviewAssessment(payload, ageMonths = 18) {
  const ageM = Number(ageMonths) || 0;
  const flags = [];
  let monitorReasons = 0;

  if (payload.lost_previously_acquired_skills) {
    flags.push({ code: 'SKILL_REGRESSION', severity: 'urgent_48h', title: 'Loss of previously acquired skills' });
  }
  if (ageM >= 6 && payload.muac_cm) {
    const muac = Number(payload.muac_cm);
    if (muac < 11.5) {
      flags.push({ code: 'MUAC_SAM', severity: 'urgent_48h', title: 'Possible Severe Acute Malnutrition (MUAC < 11.5 cm)' });
    } else if (muac < 12.5) {
      monitorReasons += 1;
    }
  }
  if (ageM >= 6 && payload.hemoglobin_g_dl) {
    const hb = Number(payload.hemoglobin_g_dl);
    if (hb < 7.0) {
      flags.push({ code: 'SEVERE_ANEMIA', severity: 'urgent_48h', title: 'Severe anemia (Hb < 7.0 g/dL)' });
    } else if (hb < 11.0) {
      monitorReasons += 1;
    }
  }

  // Offline M-CHAT-R parity (16-30.5 months; reverse items 2, 5, 12)
  if (ageM >= 16.0 && ageM <= 30.5 && payload.mchat_responses) {
    let answered = 0;
    let riskPts = 0;
    for (let i = 1; i <= 20; i += 1) {
      const raw = payload.mchat_responses[i] ?? payload.mchat_responses[String(i)];
      if (raw === undefined || raw === null) continue;
      answered += 1;
      const isYes = raw === true || raw === 1 || raw === '1' || raw === 'yes';
      if (MCHAT_REVERSE.has(i) ? isYes : !isYes) riskPts += 1;
    }
    if (answered >= 15) {
      if (riskPts >= 8) {
        flags.push({ code: 'MCHAT_HIGH_RISK', severity: 'priority_30d', title: `High-risk autism screen (M-CHAT-R ${riskPts}/20)` });
      } else if (riskPts >= 3) {
        monitorReasons += 1;
      }
    }
  }

  // Offline WHO motor 99th-percentile window parity
  if (payload.who_motor_milestones) {
    Object.entries(WHO_MOTOR_P99).forEach(([k, p99]) => {
      if (payload.who_motor_milestones[k] === false && ageM > p99) {
        flags.push({ code: 'WHO_MOTOR_WINDOW_OVERDUE', severity: 'priority_30d', title: `Motor milestone past WHO p99 (${k.replaceAll('_', ' ')})` });
      }
    });
  }

  const values = Object.values(payload.item_responses || {}).filter((v) => v === 0 || v === 1);
  const passRate = values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : null;
  let triage = 'typical';
  if (flags.length > 0) triage = 'refer';
  else if (payload.parent_concern === 'high' || monitorReasons > 0 || (passRate !== null && passRate < 0.35)) triage = 'monitor';

  return {
    offline_preview: true,
    final_triage: triage,
    rule_triage: triage,
    red_flags: flags,
    items_answered: values.length,
    pass_proportion: passRate !== null ? Number(passRate.toFixed(2)) : null,
    fusion_reason:
      flags.length > 0
        ? 'Offline clinical red flag triggered. Arrange urgent evaluation and sync when connected.'
        : 'Saved in local device offline outbox — syncs when online and clears on sign-out. Exact WHO LMS z-scores, D-score/DAZ, and ONNX conformal prediction run on sync.',
  };
}

/**
 * Generates synthetic keypoint skeleton frames client-side for demonstrating the privacy-first
 * Pose Keypoint QC pipeline WITHOUT ever uploading or storing raw child video.
 */
export function generateSamplePoseKeypoints(quality = 'good_sitting') {
  const frames = [];
  for (let i = 0; i < 24; i += 1) {
    const t = Number((i * 0.15).toFixed(2));
    if (quality === 'low_visibility') {
      frames.push({
        t,
        keypoints: {
          left_shoulder: [0.42, 0.32, 0.30],
          right_shoulder: [0.58, 0.32, 0.25],
          left_hip: [0.44, 0.60, 0.28],
          right_hip: [0.56, 0.60, 0.30],
        },
      });
    } else if (quality === 'walking') {
      const swing = Math.sin(i * 0.8) * 0.08;
      frames.push({
        t,
        keypoints: {
          left_shoulder: [0.44, 0.25, 0.92],
          right_shoulder: [0.56, 0.25, 0.92],
          left_hip: [0.45, 0.50, 0.92],
          right_hip: [0.55, 0.50, 0.92],
          left_ankle: [0.50 + swing, 0.88, 0.89],
          right_ankle: [0.50 - swing, 0.88, 0.89],
        },
      });
    } else {
      const sway = Math.sin(i * 0.3) * 0.01;
      frames.push({
        t,
        keypoints: {
          left_shoulder: [0.42 + sway, 0.30, 0.94],
          right_shoulder: [0.58 + sway, 0.30, 0.94],
          left_hip: [0.44, 0.58, 0.95],
          right_hip: [0.56, 0.58, 0.95],
        },
      });
    }
  }
  return frames;
}

/**
 * Selects an age-centered, domain-balanced 12-item GSED checklist around the child's expected
 * p50 D-score (fixing the newborn slice(0,10) bug during offline field visits).
 */
export function selectAgeCenteredOfflineItems(catalog, ageMonths = 12, count = 12) {
  const items = catalog?.gsed_sf_items || [];
  if (!items.length) return [];

  let targetD = 20 + 22 * Math.log1p(Math.max(0, Number(ageMonths) || 0) / 6);
  const centiles = catalog?.dscore_centiles || [];
  if (centiles.length >= 2) {
    const sorted = [...centiles].sort((a, b) => Number(a.age_months) - Number(b.age_months));
    const am = Math.max(0, Number(ageMonths) || 0);
    if (am <= Number(sorted[0].age_months)) {
      targetD = Number(sorted[0].p50);
    } else if (am >= Number(sorted[sorted.length - 1].age_months)) {
      targetD = Number(sorted[sorted.length - 1].p50);
    } else {
      for (let i = 0; i < sorted.length - 1; i += 1) {
        const a0 = Number(sorted[i].age_months);
        const a1 = Number(sorted[i + 1].age_months);
        if (am >= a0 && am <= a1) {
          const w = (am - a0) / Math.max(0.001, a1 - a0);
          targetD = Number(sorted[i].p50) * (1 - w) + Number(sorted[i + 1].p50) * w;
          break;
        }
      }
    }
  }

  const ranked = [...items].sort((a, b) => Math.abs(Number(a.tau) - targetD) - Math.abs(Number(b.tau) - targetD));
  const domains = ['language', 'fine_motor', 'gross_motor', 'social_cognitive'];
  const perDomain = Math.max(1, Math.floor(count / domains.length));
  const picked = [];
  const used = new Set();

  for (const dom of domains) {
    const matches = ranked.filter((it) => {
      if (used.has(it.item)) return false;
      return it.domain === dom || (dom === 'gross_motor' && it.domain === 'motor');
    });
    for (const it of matches.slice(0, perDomain)) {
      picked.push(it);
      used.add(it.item);
    }
  }
  for (const it of ranked) {
    if (picked.length >= count) break;
    if (!used.has(it.item)) {
      picked.push(it);
      used.add(it.item);
    }
  }
  return picked.sort((a, b) => Number(a.tau) - Number(b.tau));
}
