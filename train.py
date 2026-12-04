import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

texts = [
    "motor rölantide titriyor ve tekliyor",
    "gaz verince tekleme yapıyor çekiş düştü",
    "yakıt tüketimi arttı fakir karışım rölanti dalgalı",
    "emme manifoldu hava kaçağı var",
    "marş basmıyor tık sesi geliyor akü zayıf",
    "sabahları zor çalışıyor akü bitik gibi"
]

labels = [
    "P0300 - Rastgele Ateşleme Teklemesi",
    "P0300 - Rastgele Ateşleme Teklemesi",
    "P0171 - Sistem Çok Fakir",
    "P0171 - Sistem Çok Fakir",
    "AKU_SARJ - Akü / Marş Sistemi",
    "AKU_SARJ - Akü / Marş Sistemi"
]

pipeline = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
pipeline.fit(texts, labels)
joblib.dump(pipeline, "otousta_model.joblib")
print("otousta_model.joblib hazır.")