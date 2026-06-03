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

CONFIDENCE_THRESHOLD = 0.6

# ---------------------- 3. 核心工具函数（优化概率输出） ----------------------
def load_incremental_resources():
    """加载并强制统一所有资源的类型"""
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
    all_classes = [int(c) for c in all_classes]
    all_classes = sorted(list(set(all_classes)))
    all_classes_set = set(all_classes)
    
    # 校验类别映射与全量类别一致
    mapping_labels = set(label_to_category.keys())
    if mapping_labels != all_classes_set:
        raise ValueError(
            f"类别映射与全量类别不匹配！\n"
            f"映射标签：{sorted(mapping_labels)} | 全量标签：{all_classes}"
        )
    
    # 同步模型内置类别
    model_classes = model.named_steps['clf'].classes_
    model_classes = [int(c) for c in model_classes]
    model_classes_set = set(model_classes)
    if model_classes_set != all_classes_set:
        print(f"⚠️  模型内置类别与配置类别不一致，自动同步为配置类别...")
        print(f"模型内置：{sorted(model_classes)} | 配置类别：{all_classes}")
        model.named_steps['clf'].classes_ = np.array(all_classes)
    
    stopwords = load_stopwords(STOPWORD_PATH)
    
    print(f"\n✅ 增量资源加载完成！")
    print(f"  - 全量类别：{all_classes}")
    print(f"  - 类别类型：Python list，元素类型：{type(all_classes[0])}")
    print(f"  - 模型内置类别：{sorted(model.named_steps['clf'].classes_.tolist())}")
    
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
    """自动标注+完整输出所有类别概率（核心优化）"""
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
        label = int(label)
        is_valid = label in all_classes_set
        is_high_confidence = is_valid and (max_prob >= confidence_threshold)
        
        # 构建完整概率字典（所有类别，保留4位小数）
        category_prob_dict = {}
        for cat_label, prob in enumerate(prob_matrix):
            cat_label_int = int(cat_label)
            category_name = label_to_category.get(cat_label_int, f"未知类别_{cat_label_int}")
            category_prob_dict[category_name] = round(prob, 4)
        
        # 按概率降序排序（方便阅读）
        sorted_category_probs = sorted(category_prob_dict.items(), key=lambda x: x[1], reverse=True)
        
        # 输出当前用例完整信息
        print(f"\n[{idx+1}] 原文：{text[:60]}..." if len(text) > 60 else f"\n[{idx+1}] 原文：{text}")
        print(f"   🔍 预测标签：{label} → {label_to_category.get(label, '未知类别')}")
        print(f"   📈 最高置信度：{max_prob:.4f} | 状态：{'高置信度（将增量更新）' if is_high_confidence else '低置信度（已过滤）' if is_valid else '无效标签（已过滤）'}")
        print(f"   📋 所有类别预测概率（降序）：")
        for cat_name, prob in sorted_category_probs:
            # 用对齐格式输出，更易读
            print(f"     - {cat_name:<15} | 概率：{prob:.4f}")
        
        # 收集有效用例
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
    
    # 输出统计摘要
    print(f"\n" + "-"*80)
    print(f"📊 自动标注统计：")
    print(f"总测试用例数：{len(test_texts)}")
    print(f"有效标签用例数：{len(auto_labeled_cases) + len(filtered_cases)}")
    print(f"高置信度用例数（≥{confidence_threshold}）：{len(auto_labeled_cases)}（将用于增量更新）")
    print(f"低置信度用例数（<{confidence_threshold}）：{len(filtered_cases)}（已过滤）")
    print("-"*80)
    
    return auto_labeled_cases

def incremental_update_model(model, auto_labeled_cases, all_classes):
    """增量更新（不变）"""
    if not auto_labeled_cases:
        print("\n❌ 无有效用例，无需更新")
        return model
    
    X_new = [case["text"] for case in auto_labeled_cases]
    y_new = [case["label"] for case in auto_labeled_cases]
    y_new_np = np.array(y_new)
    
    # 最终校验
    all_classes_set = set(all_classes)
    invalid_labels = [lab for lab in y_new if lab not in all_classes_set]
    if invalid_labels:
        raise ValueError(f"发现无效标签：{invalid_labels} | 全量类别：{all_classes}")
    
    print(f"\n📥 增量更新数据：{len(X_new)} 条，标签：{sorted(list(set(y_new)))}")
    print(f"  - 标签类型：{type(y_new[0])}，模型类别类型：{type(model.named_steps['clf'].classes_[0])}")
    
    # 处理特征并更新
    tfidf = model.named_steps['tfidf']
    X_new_tfidf = tfidf.transform(X_new)
    
    clf = model.named_steps['clf']
    try:
        clf.partial_fit(
            X_new_tfidf,
            y_new_np,
            classes=np.array(all_classes)
        )
    except Exception as e:
        print(f"\n❌ partial_fit 执行失败，详细信息：")
        print(f"  - classes 类型：{type(np.array(all_classes))}，内容：{np.array(all_classes)}")
        print(f"  - y_new 类型：{type(y_new_np)}，内容：{y_new_np}")
        print(f"  - 错误详情：{str(e)}")
        raise e
    
    print(f"\n✅ 增量更新完成！")
    return model

def validate_updated_model(updated_model, auto_labeled_cases, label_to_category):
    """验证模型+输出更新后完整概率（核心优化）"""
    if not auto_labeled_cases:
        return
    
    X_val = [case["text"] for case in auto_labeled_cases]
    y_val = [case["label"] for case in auto_labeled_cases]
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
        true_cat = label_to_category[true_label]
        pred_label_int = int(pred_label)
        pred_cat = label_to_category[pred_label_int]
        max_prob = round(np.max(prob_matrix), 4)
        
        print(f"\n[{idx}] 原文：{case['original_text'][:60]}..." if len(case['original_text'])>60 else f"\n[{idx}] 原文：{case['original_text']}")
        print(f"   📌 伪标签：{true_label} → {true_cat} | 更新后预测：{pred_label_int} → {pred_cat}")
        print(f"   📈 更新后最高置信度：{max_prob:.4f}")
        print(f"   📋 更新后所有类别概率（降序）：")
        
        # 构建更新后完整概率字典
        updated_prob_dict = {}
        for cat_label, prob in enumerate(prob_matrix):
            cat_label_int = int(cat_label)
            cat_name = label_to_category.get(cat_label_int, f"未知类别_{cat_label_int}")
            updated_prob_dict[cat_name] = round(prob, 4)
        
        # 按概率降序输出
        sorted_updated_probs = sorted(updated_prob_dict.items(), key=lambda x: x[1], reverse=True)
        for cat_name, prob in sorted_updated_probs:
            print(f"     - {cat_name:<15} | 概率：{prob:.4f}")
    
    print(f"\n" + "="*80)

def save_updated_model(updated_model, label_to_category, all_classes):
    """保存模型（不变）"""
    all_classes = [int(c) for c in all_classes]
    all_classes = sorted(list(set(all_classes)))
    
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
    print("🎯 模型增量更新脚本（完整输出预测概率）")
    print("="*60)
    
    try:
        # 1. 加载资源
        model, label_to_category, all_classes, all_classes_set = load_incremental_resources()
        
        # 2. 自动标注（完整输出概率）
        print("\n🚀 开始自动标注+预测概率计算...")
        auto_labeled_cases = auto_label_test_cases(
            model=model,
            test_texts=TEST_CASES_TO_UPDATE,
            stopwords=load_stopwords(STOPWORD_PATH),
            label_to_category=label_to_category,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            all_classes_set=all_classes_set
        )
        
        # 3. 增量更新
        updated_model = incremental_update_model(model, auto_labeled_cases, all_classes)
        
        # 4. 验证（输出更新后概率）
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