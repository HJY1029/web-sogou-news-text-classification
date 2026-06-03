# 搜狗新闻分类 Web 应用

一个基于 Flask 和 scikit-learn 的新闻分类演示项目，支持在线预测和增量训练。

## 使用方法

### 1. 安装依赖（可选，使用requirements.txt文件）
```bash
pip install -r requirements.txt
```

### 2. 运行 (开发环境)
```bash
python app.py
```

### 3. 访问
在浏览器中打开 `http://localhost:5000`

## 项目结构

- **`app.py`**: 唯一的 Web 应用入口。负责处理 HTTP 请求和调度业务逻辑。
- **`modules/`**: 核心业务逻辑模块。
  - **`predict_module.py`**: 封装了所有与模型加载、文本预处理和预测相关的功能。
  - **`train_module.py`**: 封装了所有与模型增量训练相关的功能。
- **`templates/`**: 前端页面模板。
- **`static/`**: CSS 和 JavaScript 文件。

## API 接口
将zengliangtrain和predict的内容做进了module中，并优化了bug
应用通过以下 API 端点与前端交互：

- **`POST /api/predict`**: 预测单个文本的分类。 (同步)
- **`POST /api/retrain`**: 启动一个增量训练任务。 (异步)
- **`GET /api/train-status`**: 查询当前增量训练任务的状态。 (同步)
- **`POST /api/reload-model`**: 在训练完成后，通知服务器重新加载最新的模型。 (同步)

## 注意事项

- **模型文件**: 项目启动时需要 `sougo_news_incremental_classifier.pkl`, `category_mapping.pkl`, `all_classes.pkl` 这三个文件。如果文件不存在，应用会引导你上传。
- **模型兼容性**: 请确保使用的 `.pkl` 模型文件是由与 `modules` 文件夹中**逻辑一致**的脚本生成的。旧的 `sougo_news_classification.py` 已经废弃，其生成的模型与当前应用不兼容。



## 页面优化
留空给后续组员完成

## 部署

留空给后续组员完成。