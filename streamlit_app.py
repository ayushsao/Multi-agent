"""Default Streamlit entry point so `streamlit run` works without a target filename."""

from pathlib import Path
import runpy


# Execute app.py as a script to ensure Streamlit renders top-level UI code.
runpy.run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
