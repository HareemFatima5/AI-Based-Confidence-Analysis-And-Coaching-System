# Feature analysis and model data (auto-generated)

- Usable samples: **253**; excluded (logged in excluded_samples.csv): **47**
- Selected features (12): f0_std_semitones, energy_std_db, voiced_ratio_active, pause_ratio, pause_mean_s, syllable_rate_proxy_per_s, speech_span_s, speech_rate_wpm, fillers_per_min, f0_mean_hz, f0_range_hz, voiced_ratio
- Split counts: {'train': 201, 'test': 52}; test speaker-groups per source: {'code_style (e.g. B611-002)': 1, 'name_style (e.g. AlGore_2006...)': 34}
- Group leakage checks: train/test overlap = 0, multi-fold groups = 0
- Rater ICC (only clips where all three raters gave 1-3, n=245): {'ICC(2,1)': 0.410327104394295, 'ICC(2,k)': 0.6761203238048943, 'ICC(3,1)': 0.43983508464681814}
- Can the features alone predict the recording source? grouped-CV AUC = 0.77 (0.5 = no, 1.0 = perfectly)
- Feature-vs-rating correlations use TRAIN rows only; the test split is untouched.
- Speaker groups are filename guesses (UNVERIFIED).