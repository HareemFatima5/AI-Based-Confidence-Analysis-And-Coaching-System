"""Central settings for the audio module. Edit paths and constants here only.

Milestone 1 settings are unchanged; Milestones 2-7 add the lines below them.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "audioFiles_with_ids"
MAPPING_CSV = RAW_DIR / "id_mapping.csv"
LABELS_CSV = RAW_DIR / "ConfidenceLabellingSystem - Sheet1.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_inspection"

RATER_COLUMNS = ["user1", "user2", "user3"]
SEED = 42

# ---------------------------------------------------------------- Milestone 2
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_AUDIO_DIR = PROCESSED_DIR / "audio_16k_mono"
MANIFEST_CSV = PROCESSED_DIR / "manifest.csv"
PREPROCESS_REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"
TARGET_SR = 16000          # Hz, every processed file
MIN_DURATION_S = 1.0       # shorter files are recorded as failures
SILENT_RMS_DBFS = -70.0    # quieter than this = treated as silent (failure)
QUIET_RMS_DBFS = -45.0     # quieter than this = warning only

# ---------------------------------------------------------------- Milestone 3
FEATURES_CSV = PROCESSED_DIR / "features.csv"
FEATURE_REPORT_DIR = PROJECT_ROOT / "reports" / "features"
FRAME_LENGTH = 400         # 25 ms at 16 kHz (energy / pause detection)
HOP_LENGTH = 160           # 10 ms
PITCH_FMIN_HZ = 65.0
PITCH_FMAX_HZ = 450.0
PITCH_FRAME_LENGTH = 1024  # 64 ms
MIN_VOICED_FRAMES = 20     # fewer voiced frames -> pitch features set to NaN
SPEECH_TOP_DB = 25.0       # a frame is "speech" if within this many dB of the loud level (chosen by checking pause counts on sample clips, NOT by using ratings)
MIN_PAUSE_S = 0.20         # silent gaps shorter than this are not pauses
WHISPER_MODEL = "base.en"  # used only if faster-whisper is installed and the model can be downloaded
WHISPER_LANGUAGE = "en"
# CPU + int8 works everywhere (Windows, Colab with or without GPU) and is fast enough for short clips.
# "cuda"/"auto" can fail on Colab when the GPU libraries do not match; the code then falls back to CPU automatically.
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# ---------------------------------------------------------------- Milestone 4
MODEL_TABLE_CSV = PROCESSED_DIR / "model_table.csv"
MODEL_DATA_DECISIONS_JSON = PROCESSED_DIR / "model_data_decisions.json"
MAX_MISSING_FRACTION = 0.20   # drop a feature if more than 20% of values are missing
CORRELATION_LIMIT = 0.90      # drop a feature if |Spearman| with an already-kept feature is above this
TEST_FRACTION = 0.20          # fraction of speaker groups (per recording source) held out as the final test set
N_CV_FOLDS = 5

# ---------------------------------------------------------------- Milestone 5-7
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "audio_model.joblib"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
EVAL_REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"
TARGET_COLUMN = "rating_mean"   # mean of the VALID rater scores (1=low, 2=medium, 3=high); "not sure" is ignored
UNSURE_VALUE = 0                # provider: 0 = "not sure". It is MISSING information, not the lowest confidence.
MIN_VALID_RATINGS = 2           # a clip needs at least this many valid (1-3) ratings to get a target value

# Label meaning, confirmed by the dataset provider (email): annotators labelled each clip
# low (1), medium (2) or high (3) confidence, or "not sure" (0). Clips come from TED-LIUM and SEP-28k.
# (This confirms what the numbers mean. It does NOT make the labels reliable: see the ICC in the reports.)
LABEL_MEANING_CONFIRMED = True
