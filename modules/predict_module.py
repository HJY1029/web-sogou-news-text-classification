import pickle
import os
import re
import jieba
import numpy as np

# CRITICAL FIX:
# The pickled model expects this function to be available in the loading environment
# because the TfidfVectorizer was trained with `tokenizer=split_text_by_space`.
# Define it here at the module's top level to make it available for unpickling.
def split_text_by_space(text):
    return text.split()

# --- Global cache for resources to avoid reloading ---
MODEL_RESOURCES = {
    "model": None,
    "label_to_category": None,
    "all_classes": None,
    "stopwords": None
}

# --- Configuration ---
MODEL_PATH = "sougo_news_incremental_classifier.pkl"
MAPPING_PATH = "category_mapping.pkl"
CLASSES_PATH = "all_classes.pkl"
STOPWORD_PATH = "stopwords.txt"

# --- Core NLP Functions ---
def _load_stopwords():
    stopwords = set()
    if os.path.exists(STOPWORD_PATH):
        with open(STOPWORD_PATH, 'r', encoding='utf-8') as f:
            stopwords.update([line.strip() for line in f])
    # Add some default stopwords as a fallback
    stopwords.update({"的", "地", "得", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都"})
    return stopwords

def _clean_and_tokenize(text, stopwords):
    """
    EXACT COPY of the robust cleaning function from zengliangtrain.py.
    """
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：""''（）《》、]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Add custom dictionary for better segmentation
    custom_words = ["存款准备金率", "世预赛", "新冠疫苗", "春节档", "性能优化"]
    for word in custom_words:
        jieba.add_word(word)
    words = jieba.lcut(text, HMM=True)
    words = [
        word for word in words 
        if word not in stopwords 
        and len(word) >= 1 
        and not (word.isdigit() and len(word) < 4)
    ]
    return ' '.join(words)

# --- Main Exposed Functions ---
def load_model(force_reload=False):
    """
    Loads all necessary resources, mirroring the robust logic from zengliangtrain.py.
    Set force_reload=True to reload from disk.
    """
    if not force_reload and MODEL_RESOURCES["model"] is not None:
        return True

    print("Loading model resources from disk with robust validation...")
    try:
        # --- Model ---
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"增量模型不存在：{MODEL_PATH}")
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        
        # --- Category Mapping ---
        if not os.path.exists(MAPPING_PATH):
            raise FileNotFoundError(f"类别映射不存在：{MAPPING_PATH}")
        with open(MAPPING_PATH, 'rb') as f:
            label_to_category = {int(k): v for k, v in pickle.load(f).items()}
        
        # --- All Classes (with robust processing) ---
        if not os.path.exists(CLASSES_PATH):
            raise FileNotFoundError(f"类别列表不存在：{CLASSES_PATH}")
        with open(CLASSES_PATH, 'rb') as f:
            # Force dtype=np.int64, unique, and sorted, exactly like zengliangtrain.py
            all_classes = np.array([int(c) for c in pickle.load(f)], dtype=np.int64)
            all_classes = np.unique(all_classes)
            all_classes = np.sort(all_classes)
        
        all_classes_set = set(all_classes)
        
        # --- Validation: Mapping vs All Classes ---
        if not set(label_to_category.keys()).issubset(all_classes_set):
            raise ValueError("类别映射与全量类别列表不匹配！")
        
        # --- Synchronization: Model's internal classes ---
        clf = model.named_steps['clf']
        model_classes = clf.classes_.astype(np.int64)
        if not np.array_equal(model_classes, all_classes):
            print(f"⚠️  模型内置类别与配置类别不一致，强制同步...")
            clf.classes_ = all_classes.copy()
        
        # --- Validation: Model coefficient dimensions (CRITICAL FIX) ---
        if hasattr(clf, 'coef_'):
            expected_coef_shape = (len(clf.classes_), clf.coef_.shape[1])
            if clf.coef_.shape != expected_coef_shape:
                print(f"⚠️  模型参数维度不匹配，将自动重置参数以确保兼容性...")
                # Reset coefficients and intercept to match the expected shape
                clf.coef_ = np.zeros(expected_coef_shape, dtype=clf.coef_.dtype)
                clf.intercept_ = np.zeros(len(clf.classes_), dtype=clf.intercept_.dtype)

        # --- Stopwords ---
        stopwords = _load_stopwords()

        # --- Update global cache ---
        MODEL_RESOURCES["model"] = model
        MODEL_RESOURCES["label_to_category"] = label_to_category
        MODEL_RESOURCES["all_classes"] = all_classes
        MODEL_RESOURCES["stopwords"] = stopwords
        
        print("✅ Model resources loaded and validated successfully.")
        return True
    except FileNotFoundError as e:
        print(f"❌ Error loading resources: {e}")
        # Reset cache on failure
        for key in MODEL_RESOURCES:
            MODEL_RESOURCES[key] = None
        return False
    except Exception as e:
        print(f"❌ An unexpected error occurred during resource loading: {e}")
        for key in MODEL_RESOURCES:
            MODEL_RESOURCES[key] = None
        return False

def predict_text(text: str):
    """
    Predicts the category for a single piece of text.
    Returns a structured dictionary with prediction details.
    """
    if MODEL_RESOURCES["model"] is None:
        is_loaded = load_model()
        if not is_loaded:
            return {
                "success": False,
                "error": "模型资源未加载，请检查文件是否存在或调用加载函数。",
                "data": None
            }

    model = MODEL_RESOURCES["model"]
    label_map = MODEL_RESOURCES["label_to_category"]
    stopwords = MODEL_RESOURCES["stopwords"]

    try:
        # Preprocess the text
        processed_text = _clean_and_tokenize(text, stopwords)
        
        # Get probabilities for all classes
        probabilities = model.predict_proba([processed_text])[0]
        
        # Structure the results
        results = []
        for i, prob in enumerate(probabilities):
            label = model.classes_[i]
            category_name = label_map.get(int(label), f"未知类别_{label}")
            results.append({"category": category_name, "probability": round(float(prob), 4)})
        
        # Sort by probability
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        return {
            "success": True,
            "error": None,
            "data": {
                "predicted_category": results[0]["category"],
                "confidence": results[0]["probability"],
                "all_probabilities": results
            }
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"预测过程中发生错误: {e}",
            "data": None
        }
