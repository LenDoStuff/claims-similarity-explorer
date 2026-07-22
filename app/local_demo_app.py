from app.streamlit_app import main
from scripts.run_local_demo import DEMO_DIR
from src.config import AppConfig


main(
    AppConfig(
        chroma_dir=DEMO_DIR / "chroma_db",
        artifacts_dir=DEMO_DIR / "artifacts",
    )
)
