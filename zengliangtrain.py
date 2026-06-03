import pickle
import os
import re
import jieba
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ---------------------- 1. 复用核心函数（不变） ----------------------
def load_stopwords(stopword_path="stopwords.txt"):
    stopwords = set()
    if os.path.exists(stopword_path):
        with open(stopword_path, 'r', encoding='utf-8') as f:
            stopwords.update([line.strip() for line in f])
    default_stopwords = {
        "的", "地", "得", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "个", "上", "也", "很", "到", "说"
    }
    stopwords.update(default_stopwords)
    return stopwords

def clean_and_tokenize(text, stopwords):
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；：""''（）《》、]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    jieba.add_word("存款准备金率")
    jieba.add_word("世预赛")
    jieba.add_word("新冠疫苗")
    jieba.add_word("春节档")
    jieba.add_word("性能优化")
    words = jieba.lcut(text, HMM=True)
    words = [
        word for word in words 
        if word not in stopwords 
        and len(word) >= 1 
        and not (word.isdigit() and len(word) < 4)
    ]
    return words

def split_text_by_space(text):
    return text.split()

# ---------------------- 2. 配置参数（不变） ----------------------
MODEL_PATH = "sougo_news_incremental_classifier.pkl"
MAPPING_PATH = "category_mapping.pkl"
CLASSES_PATH = "all_classes.pkl"
STOPWORD_PATH = "stopwords.txt"

TEST_CASES_TO_UPDATE = [
    "2024年春节档电影总票房突破80亿元，《流浪地球2》成为档期冠军",
]

CONFIDENCE_THRESHOLD = 0.5

# ---------------------- 3. 核心工具函数（终极规避 bug） ----------------------
def load_incremental_resources():
    """加载并强制统一所有资源的类型（强化版）"""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"增量模型不存在：{MODEL_PATH}\n请先运行基础训练脚本生成")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    if not os.path.exists(MAPPING_PATH):
        raise FileNotFoundError(f"类别映射不存在：{MAPPING_PATH}")
    with open(MAPPING_PATH, 'rb') as f:
        label_to_category = pickle.load(f)
    label_to_category = {int(k): v for k, v in label_to_category.items()}
    
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(f"类别列表不存在：{CLASSES_PATH}")
    with open(CLASSES_PATH, 'rb') as f:
        all_classes = pickle.load(f)
    # 强制：转为 numpy 数组 + 统一类型为 int64
    all_classes = np.array([int(c) for c in all_classes], dtype=np.int64)
    all_classes = np.unique(all_classes)
    all_classes = np.sort(all_classes)
    all_classes_set = set(all_classes)
    
    # 校验类别映射与全量类别一致
    mapping_labels = set(label_to_category.keys())
    if not mapping_labels.issubset(all_classes_set):
        raise ValueError(
            f"类别映射包含无效标签！\n"
            f"映射标签：{sorted(mapping_labels)} | 全量类别：{all_classes}"
        )
    
    # 同步模型内置类别（确保类型一致）
    model_classes = model.named_steps['clf'].classes_
    model_classes = model_classes.astype(np.int64)
    if not np.array_equal(model_classes, all_classes):
        print(f"⚠️  模型内置类别与配置类别不一致，强制同步...")
        print(f"模型内置：{model_classes} | 配置类别：{all_classes}")
        model.named_steps['clf'].classes_ = all_classes.copy()
    
    # 关键校验：模型参数维度与类别数量匹配（避免内部参数不完整）
    clf = model.named_steps['clf']
    if hasattr(clf, 'coef_'):
        expected_coef_shape = (len(clf.classes_), clf.coef_.shape[1])
        if clf.coef_.shape != expected_coef_shape:
            print(f"⚠️  模型参数维度不匹配，自动重置（仅首次修复）...")
            print(f"当前 coef_ 形状：{clf.coef_.shape} | 期望形状：{expected_coef_shape}")
            # 重置模型参数（仅当参数维度异常时，确保能适配所有类别）
            clf.coef_ = np.zeros(expected_coef_shape, dtype=clf.coef_.dtype)
            clf.intercept_ = np.zeros(len(clf.classes_), dtype=clf.intercept_.dtype)
    
    stopwords = load_stopwords(STOPWORD_PATH)
    
    print(f"\n✅ 增量资源加载完成！")
    print(f"  - 全量类别：{all_classes}")
    print(f"  - 模型类别：{model.named_steps['clf'].classes_}")
    print(f"  - 模型参数维度：{model.named_steps['clf'].coef_.shape if hasattr(clf, 'coef_') else '无'}")
    
    return model, label_to_category, all_classes, all_classes_set

def preprocess_data(text_list, stopwords):
    """预处理文本（不变）"""
    processed = []
    for text in text_list:
        tokens = clean_and_tokenize(text, stopwords)
        processed_text = ' '.join(tokens)
        processed.append(processed_text)
    return processed

def auto_label_test_cases(model, test_texts, stopwords, label_to_category, confidence_threshold, all_classes_set):
    """自动标注+完整输出所有类别概率（不变）"""
    processed_texts = preprocess_data(test_texts, stopwords)
    pred_labels = model.predict(processed_texts)
    pred_probs = model.predict_proba(processed_texts)
    max_probs = np.max(pred_probs, axis=1)
    
    auto_labeled_cases = []
    filtered_cases = []
    
    print("\n" + "="*80)
    print("📊 所有测试用例预测概率详情（按置信度降序）")
    print("="*80)
    
    for idx, (text, processed_text, label, prob_matrix, max_prob) in enumerate(
        zip(test_texts, processed_texts, pred_labels, pred_probs, max_probs)
    ):
        label = np.int64(label)
        is_valid = label in all_classes_set
        is_high_confidence = is_valid and (max_prob >= confidence_threshold)
        
        category_prob_dict = {}
        for cat_label, prob in enumerate(prob_matrix):
            cat_label_int = np.int64(cat_label)
            category_name = label_to_category.get(int(cat_label_int), f"未知类别_{cat_label_int}")
            category_prob_dict[category_name] = round(prob, 4)
        
        sorted_category_probs = sorted(category_prob_dict.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\n[{idx+1}] 原文：{text[:60]}..." if len(text) > 60 else f"\n[{idx+1}] 原文：{text}")
        print(f"   🔍 预测标签：{label} → {label_to_category.get(int(label), '未知类别')}")
        print(f"   📈 最高置信度：{max_prob:.4f} | 状态：{'高置信度（将增量更新）' if is_high_confidence else '低置信度（已过滤）' if is_valid else '无效标签（已过滤）'}")
        print(f"   📋 所有类别预测概率（降序）：")
        for cat_name, prob in sorted_category_probs:
            print(f"     - {cat_name:<15} | 概率：{prob:.4f}")
        
        if is_high_confidence:
            auto_labeled_cases.append({
                "text": processed_text,
                "label": label,
                "confidence": float(max_prob),
                "original_text": text,
                "category_probs": sorted_category_probs
            })
        elif is_valid:
            filtered_cases.append({
                "original_text": text,
                "confidence": float(max_prob),
                "category_probs": sorted_category_probs
            })
    
    print(f"\n" + "-"*80)
    print(f"📊 自动标注统计：")
    print(f"总测试用例数：{len(test_texts)}")
    print(f"有效标签用例数：{len(auto_labeled_cases) + len(filtered_cases)}")
    print(f"高置信度用例数（≥{confidence_threshold}）：{len(auto_labeled_cases)}（将用于增量更新）")
    print(f"低置信度用例数（<{confidence_threshold}）：{len(filtered_cases)}（已过滤）")
    print("-"*80)
    
    return auto_labeled_cases

def incremental_update_model(model, auto_labeled_cases, all_classes):
    """终极修复：去掉 classes 参数，规避 sklearn bug"""
    if not auto_labeled_cases:
        print("\n❌ 无有效用例，无需更新")
        return model
    
    # 提取新数据并强制类型统一
    X_new = [case["text"] for case in auto_labeled_cases]
    y_new = np.array([case["label"] for case in auto_labeled_cases], dtype=np.int64)
    
    # 最终校验：y_new 所有标签都在全量类别中
    invalid_mask = ~np.isin(y_new, all_classes)
    if np.any(invalid_mask):
        invalid_labels = y_new[invalid_mask]
        raise ValueError(f"发现无效标签：{invalid_labels} | 全量类别：{all_classes}")
    
    print(f"\n📥 增量更新数据：{len(X_new)} 条，标签：{y_new}")
    print(f"  - y_new 类型：{y_new.dtype} | 全量类别类型：{all_classes.dtype}")
    print(f"  - 标签是否在全量类别中：{np.all(np.isin(y_new, all_classes))}")
    
    # 处理特征
    tfidf = model.named_steps['tfidf']
    X_new_tfidf = tfidf.transform(X_new)
    
    clf = model.named_steps['clf']
    try:
        # 核心修复：去掉 classes 参数！模型已通过首次 fit 获取 classes_，无需重复传递
        clf.partial_fit(
            X_new_tfidf,
            y_new  # 仅传特征和标签，不传递 classes
        )
    except Exception as e:
        print(f"\n❌ partial_fit 执行失败，终极调试信息：")
        print(f"  - 模型 classes_：{clf.classes_}（类型：{clf.classes_.dtype}）")
        print(f"  - y_new：{y_new}（类型：{y_new.dtype}）")
        print(f"  - 模型参数维度：{clf.coef_.shape}（行数=类别数：{clf.coef_.shape[0] == len(clf.classes_)}）")
        print(f"  - 错误详情：{str(e)}")
        raise e
    
    print(f"\n✅ 增量更新完成！")
    return model

def validate_updated_model(updated_model, auto_labeled_cases, label_to_category):
    """验证模型+输出更新后完整概率（不变）"""
    if not auto_labeled_cases:
        return
    
    X_val = [case["text"] for case in auto_labeled_cases]
    y_val = np.array([case["label"] for case in auto_labeled_cases], dtype=np.int64)
    y_pred_val = updated_model.predict(X_val)
    pred_probs_val = updated_model.predict_proba(X_val)
    
    accuracy = accuracy_score(y_val, y_pred_val)
    print(f"\n" + "="*80)
    print(f"📋 增量更新后模型验证结果")
    print("="*80)
    print(f"自动标注用例准确率：{accuracy:.4f}")
    print(f"\n更新后预测详情（完整概率）：")
    
    for idx, (case, pred_label, prob_matrix) in enumerate(zip(auto_labeled_cases, y_pred_val, pred_probs_val), 1):
        true_label = case["label"]
        true_cat = label_to_category[int(true_label)]
        pred_label_int = np.int64(pred_label)
        pred_cat = label_to_category[int(pred_label_int)]
        max_prob = round(np.max(prob_matrix), 4)
        
        print(f"\n[{idx}] 原文：{case['original_text'][:60]}..." if len(case['original_text'])>60 else f"\n[{idx}] 原文：{case['original_text']}")
        print(f"   📌 伪标签：{int(true_label)} → {true_cat} | 更新后预测：{int(pred_label_int)} → {pred_cat}")
        print(f"   📈 更新后最高置信度：{max_prob:.4f}")
        print(f"   📋 更新后所有类别概率（降序）：")
        
        updated_prob_dict = {}
        for cat_label, prob in enumerate(prob_matrix):
            cat_label_int = np.int64(cat_label)
            cat_name = label_to_category.get(int(cat_label_int), f"未知类别_{int(cat_label_int)}")
            updated_prob_dict[cat_name] = round(prob, 4)
        
        sorted_updated_probs = sorted(updated_prob_dict.items(), key=lambda x: x[1], reverse=True)
        for cat_name, prob in sorted_updated_probs:
            print(f"     - {cat_name:<15} | 概率：{prob:.4f}")
    
    print(f"\n" + "="*80)

def save_updated_model(updated_model, label_to_category, all_classes):
    """保存模型（不变）"""
    all_classes = np.array(all_classes, dtype=np.int64)
    all_classes = np.unique(all_classes)
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(updated_model, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(MAPPING_PATH, 'wb') as f:
        pickle.dump(label_to_category, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(CLASSES_PATH, 'wb') as f:
        pickle.dump(all_classes, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"\n✅ 模型已保存到：{os.path.abspath(MODEL_PATH)}")

# ---------------------- 4. 主流程（不变） ----------------------
def main():
    print("="*60)
    print("🎯 模型增量更新脚本（终极规避 sklearn bug）")
    print("="*60)
    
    try:
        # 1. 加载资源
        model, label_to_category, all_classes, all_classes_set = load_incremental_resources()
        
        # 2. 自动标注
        print("\n🚀 开始自动标注+预测概率计算...")
        auto_labeled_cases = auto_label_test_cases(
            model=model,
            test_texts=TEST_CASES_TO_UPDATE,
            stopwords=load_stopwords(STOPWORD_PATH),
            label_to_category=label_to_category,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            all_classes_set=all_classes_set
        )
        
        # 3. 增量更新（去掉 classes 参数）
        updated_model = incremental_update_model(model, auto_labeled_cases, all_classes)
        
        # 4. 验证
        validate_updated_model(updated_model, auto_labeled_cases, label_to_category)
        
        # 5. 保存
        save_updated_model(updated_model, label_to_category, all_classes)
        
        print("\n" + "="*60)
        print("🎉 增量更新流程完成！")
        print("="*60)
    
    except Exception as e:
        print(f"\n❌ 流程失败：{str(e)}")
        print("="*60)

if __name__ == "__main__":
    main()