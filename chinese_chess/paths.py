from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STUDIES_DIR = DATA_DIR / "studies"
OPENINGS_DIR = DATA_DIR / "openings"
REAL_OPENINGS_DIR = OPENINGS_DIR / "wxf_real"
PLAY_BOOK_PATH = DATA_DIR / "play_book" / "eleeye_book_tree.json"
ENDGAME_DIR = DATA_DIR / "endgame"
ENDGAME_CORPUS_DIR = ENDGAME_DIR / "corpus"
ENDGAME_SUPPLEMENTS_DIR = ENDGAME_DIR / "strategy_card_supplements"
ENDGAME_EXTENSION_RULES = ENDGAME_DIR / "extension_rules.json"
MODELS_DIR = DATA_DIR / "models"
DEFAULT_NNUE_MODEL = MODELS_DIR / "current.npz"
LOCAL_MODELS_DIR = PROJECT_ROOT / "local" / "models"

ASSETS_DIR = PROJECT_ROOT / "assets"
APP_ICON_PATH = ASSETS_DIR / "app-icon.png"
BRUSH_FONT_PATH = (
    ASSETS_DIR / "fonts" / "MaShanZheng" / "MaShanZheng-Regular.ttf"
)
