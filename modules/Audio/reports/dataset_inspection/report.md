# Dataset inspection report (auto-generated)

- Label rows: **300**, mapping rows: **300**, WAV files found: **253**
- Clips with audio AND labels: **253**, total audio: **0.523 h**
- Duration (s): {'count': 253.0, 'mean': 7.44, 'std': 2.46, 'min': 3.11, '25%': 5.38, '50%': 7.27, '75%': 9.18, 'max': 14.93}
- Sample rates: {'16000': 199, '44100': 54}, channels: {'1': 236, '2': 17}
- ICC, clips where all three raters gave 1-3 (n=245): {'ICC(2,1)': 0.41032710439429515, 'ICC(2,k)': 0.6761203238048944, 'ICC(3,1)': 0.43983508464681836}
- ICC if 0 ('not sure') were wrongly counted as a score (NOT recommended): {'ICC(2,1)': 0.3496731598045507, 'ICC(2,k)': 0.6173076478342312, 'ICC(3,1)': 0.37527063123857707}
- Speaker groups (guess): 177

## Warnings

- 47 of 300 labelled rows have no WAV file (listed in missing_wav_files.csv). Only 253 clips are usable.
- Ratings are 1=low, 2=medium, 3=high confidence plus 0='not sure' (dataset provider's email). 0 is treated as MISSING, not as lowest confidence. This is not the 1-5 scale of the proposal.
- Rater agreement is low: ICC(2,1) = 0.41 on the 245 clips where all three raters gave 1-3 (proposal success criterion for the human ratings is ICC >= 0.50).
- Strong ceiling effect: rater 2 gave '3' to 82% of clips.