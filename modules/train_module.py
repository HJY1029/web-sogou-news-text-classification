import pickle
import os
import re
import jieba
import numpy as np
from scipy.sparse import vstack, csr_matrix
from sklearn.metrics import accuracy_score

from . import predict_module as predictor

# --- Configuration ---
MODEL_PATH = "sougo_news_incremental_classifier.pkl"
MAPPING_PATH = "category_mapping.pkl"
CLASSES_PATH = "all_classes.pkl"

def run_incremental_training(new_cases: list, confidence_threshold=0.5):
    """
    Main function to run the incremental training pipeline.
    
    Args:
        new_cases (list): A list of raw text strings to be auto-labeled and used for training.
        confidence_threshold (float): The minimum confidence for a prediction to be accepted as a pseudo-label.

    Returns:
        dict: A structured result of the training process.
    """
    print("="*60)
    print("🎯 Starting Incremental Model Training...")
    print("="*60)

    try:
        # --- 1. Load existing model and resources ---
        # We use the predictor module's loader, but we need the raw model object
        if not predictor.load_model():
            raise RuntimeError("无法加载基础模型资源，请先确保模型文件存在。")
        
        model = predictor.MODEL_RESOURCES["model"]
        label_to_category = predictor.MODEL_RESOURCES["label_to_category"]
        all_classes = predictor.MODEL_RESOURCES["all_classes"]
        stopwords = predictor.MODEL_RESOURCES["stopwords"]
        all_classes_set = set(all_classes)

        # --- 2. Auto-label new cases ---
        print("\n🚀 Step 1: Auto-labeling new data...")
        auto_labeled_cases = _auto_label_cases(
            model=model,
            test_texts=new_cases,
            stopwords=stopwords,
            label_to_category=label_to_category,
            confidence_threshold=confidence_threshold,
            all_classes_set=all_classes_set
        )

        if not auto_labeled_cases:
            print("\n✅ No high-confidence cases found. No update needed.")
            return {"success": True, "message": "没有找到高置信度的用例，模型未更新。", "data": {"updated": False}}

        # --- 3. Perform incremental update ---
        print("\n🚀 Step 2: Performing incremental model update...")
        updated_model = _incremental_update_model(model, auto_labeled_cases, all_classes)

        # --- 4. Validate the updated model ---
        print("\n🚀 Step 3: Validating updated model...")
        validation_results = _validate_updated_model(updated_model, auto_labeled_cases, label_to_category)

        # --- 5. Save the new model ---
        print("\n🚀 Step 4: Saving updated model...")
        _save_updated_model(updated_model, label_to_category, all_classes)

        print("\n" + "="*60)
        print("🎉 Incremental training process completed successfully!")
        print("="*60)
        
        return {
            "success": True,
            "message": "增量训练成功完成！",
            "data": {
                "updated": True,
                "new_cases_count": len(auto_labeled_cases),
                "validation_accuracy": validation_results["accuracy"]
            }
        }

    except Exception as e:
        print(f"\n❌ Incremental training failed: {e}")
        return {"success": False, "error": f"增量训练过程中发生错误: {e}", "data": None}


def _auto_label_cases(model, test_texts, stopwords, label_to_category, confidence_threshold, all_classes_set):
    """Auto-labels cases and filters for high confidence ones."""
    # Use the corrected cleaning function
    processed_texts = [_clean_and_tokenize(text, stopwords) for text in test_texts]
    
    if not processed_texts:
        return []

    pred_labels = model.predict(processed_texts)
    pred_probs = model.predict_proba(processed_texts)
    max_probs = np.max(pred_probs, axis=1)
    
    auto_labeled_cases = []
    for text, processed_text, label, max_prob in zip(test_texts, processed_texts, pred_labels, max_probs):
        label = np.int64(label)
        if label in all_classes_set and max_prob >= confidence_threshold:
            auto_labeled_cases.append({
                "text": processed_text,
                "label": label,
                "original_text": text
            })
    print(f"Found {len(auto_labeled_cases)} high-confidence cases for training.")
    return auto_labeled_cases

def _incremental_update_model(model, auto_labeled_cases, all_classes):
    """Performs the partial_fit update, with a workaround for the scipy/numpy error."""
    X_new_original = [case["text"] for case in auto_labeled_cases]
    y_new_original = np.array([case["label"] for case in auto_labeled_cases], dtype=np.int64)

    tfidf = model.named_steps['tfidf']
    X_new_tfidf_original = tfidf.transform(X_new_original)
    
    clf = model.named_steps['clf']
    
    # --- Start of Bug Workaround ---
    print("\n" + "-"*10 + " APPLYING BUG WORKAROUND " + "-"*10)
    
    unique_labels_in_batch = np.unique(y_new_original)
    missing_labels = np.setdiff1d(clf.classes_, unique_labels_in_batch)
    
    # Use a list of matrices to be vertically stacked
    list_of_X_matrices = [X_new_tfidf_original]
    y_new_combined = y_new_original.tolist()
    
    if missing_labels.size > 0:
        print(f"Batch is missing {len(missing_labels)} classes. Creating 'ghost' samples to workaround scikit-learn bug.")
        num_features = X_new_tfidf_original.shape[1]
        
        # Create a single ghost sample feature vector (all zeros) in CSR format
        ghost_sample_X = csr_matrix((1, num_features), dtype=X_new_tfidf_original.dtype)

        for label in missing_labels:
            list_of_X_matrices.append(ghost_sample_X)
            y_new_combined.append(label)
            
    # Correctly combine the list of sparse matrices using vstack
    X_new_final = vstack(list_of_X_matrices, format='csr')
    y_new_final = np.array(y_new_combined, dtype=np.int64)
    
    print(f"Final batch size for partial_fit: {X_new_final.shape[0]} samples.")
    print(f"Labels in final batch: {np.unique(y_new_final)}")
    print("-" * 10 + " END BUG WORKAROUND " + "-" * 10 + "\n")
    # --- End of Bug Workaround ---

    try:
        clf.partial_fit(X_new_final, y_new_final)
    except Exception as e:
        print(f"❌ partial_fit failed even with workaround. Debug info:")
        print(f"  - Final y_new shape: {y_new_final.shape}")
        print(f"  - Final unique y_new labels: {np.unique(y_new_final)}")
        raise e
    
    print("✅ Model weights updated via partial_fit.")
    return model

def _validate_updated_model(updated_model, auto_labeled_cases, label_to_category):
    """Validates the model on the cases it was just trained on."""
    X_val = [case["text"] for case in auto_labeled_cases]
    y_val_true = np.array([case["label"] for case in auto_labeled_cases], dtype=np.int64)
    y_val_pred = updated_model.predict(X_val)
    
    accuracy = accuracy_score(y_val_true, y_val_pred)
    print(f"Validation accuracy on new cases: {accuracy:.4f}")
    return {"accuracy": accuracy}

def _save_updated_model(updated_model, label_to_category, all_classes):
    """Saves the updated model and its associated files."""
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(updated_model, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(MAPPING_PATH, 'wb') as f:
        pickle.dump(label_to_category, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(CLASSES_PATH, 'wb') as f:
        pickle.dump(all_classes, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ Updated model saved to: {os.path.abspath(MODEL_PATH)}")

def _clean_and_tokenize(text, stopwords):
    """
    EXACT COPY of the robust cleaning function from zengliangtrain.py.
    """
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：""''（）《》、]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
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
