from pathlib import Path
import sys
import joblib
import webview
import sklearn.feature_extraction.text
import sklearn.linear_model
import sklearn.pipeline

def resource_path(relative_path: str) -> str:
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return str(base_dir / relative_path)


class Api:
    def __init__(self):
        self.model = joblib.load(resource_path("otousta_model.joblib"))

    def predict_fault(self, symptom_text: str) -> dict:
        text = (symptom_text or "").strip()
        if not text:
            return {"fault": "Belirti girilmedi", "confidence": 0.0}

        pred = self.model.predict([text])[0]
        probs = self.model.predict_proba([text])[0]
        conf = round(float(max(probs)) * 100, 1)
        return {"fault": str(pred), "confidence": conf}


if __name__ == "__main__":
    width = 1100
    height = 760

    try:
        screen = webview.screens[0]
        x = (screen.width - width) // 2
        y = (screen.height - height) // 2
    except Exception:
        x = None
        y = None

    api = Api()
    webview.create_window(
        title="OtoUsta AI",
        url=resource_path("index.html"),
        js_api=api,
        width=width,
        height=height,
        x=x,
        y=y,
    )
    webview.start()