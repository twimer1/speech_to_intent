# ---------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------

TEXT_VERSION = "v2"
SPEECH_VERSION = "v2"

SPEECH_DATASET_NAME = (
    f"text_{TEXT_VERSION}_speech_{SPEECH_VERSION}"
)

# ---------------------------------------------------------
# Model training and evaluation
# ---------------------------------------------------------

TRAIN_SPEECH_VERSION = SPEECH_DATASET_NAME
VALIDATION_SPEECH_VERSION = SPEECH_DATASET_NAME
TEST_SPEECH_VERSION = SPEECH_DATASET_NAME

# ---------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------

PREPROCESSING_VERSION = SPEECH_DATASET_NAME