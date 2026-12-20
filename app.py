"""Stage 9 demo launcher: `python app.py` (public gradio.live link) or `python app.py --no-share`.

All the logic lives in src/demo/app.py; this file only exists so the demo starts from the
repository root, as the guide asks. See README.md "Run the demo" for the Colab launch cell.
"""
from src.demo.app import main

if __name__ == "__main__":
    main()
