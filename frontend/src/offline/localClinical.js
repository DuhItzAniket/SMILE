/**
 * Instant client-side preview rules for offline field visits (before server-side WHO/ONNX sync).
 * Exact WHO LMS & Rasch EAP scoring is authoritatively reconciled by backend/smile-core on sync.
 */
export function localPreviewAssessment(payload) {
  const flags = [];
  if (payload.lost_previously_acquired_skills) {
    flags.push({ code: 'SKILL_REGRESSION', severity: 'urgent_48h', title: 'Loss of previously acquired skills' });
  }
  if (payload.muac_cm && Number(payload.muac_cm) < 11.5) {
    flags.push({ code: 'MUAC_SAM', severity: 'urgent_48h', title: 'Possible Severe Acute Malnutrition (MUAC < 11.5 cm)' });
  }
  if (payload.hemoglobin_g_dl && Number(payload.hemoglobin_g_dl) < 7.0) {
    flags.push({ code: 'SEVERE_ANEMIA', severity: 'urgent_48h', title: 'Severe anemia (Hb < 7.0 g/dL)' });
  }

  const values = Object.values(payload.item_responses || {}).filter((v) => v === 0 || v === 1);
  const passRate = values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : null;
  let triage = 'typical';
  if (flags.length > 0) triage = 'refer';
  else if (payload.parent_concern === 'high' || (passRate !== null && passRate < 0.35)) triage = 'monitor';

  return {
    offline_preview: true,
    final_triage: triage,
    rule_triage: triage,
    red_flags: flags,
    items_answered: values.length,
    pass_proportion: passRate !== null ? Number(passRate.toFixed(2)) : null,
    fusion_reason:
      flags.length > 0
        ? 'Offline safety red-flag triggered. Seek urgent evaluation and sync when connected.'
        : 'Queued in encrypted device outbox. Exact WHO LMS z-scores, D-score/DAZ, and ONNX conformal prediction will run upon sync.',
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
