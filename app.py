import os
import threading
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename

# 1. 导入新的业务逻辑模块
from modules import predict_module as predictor
from modules import train_module as trainer

# CRITICAL FIX for unpickling:
# The model file was pickled in an environment where `split_text_by_space`
# was defined in the `__main__` script. To load it, we must provide
# that function in our `__main__` script, which is app.py.
def split_text_by_space(text):
    return text.split()

# 2. 为异步训练设置全局状态和线程锁
training_status_lock = threading.Lock()
TRAINING_STATUS = {'status': 'idle', 'message': ''}

app = Flask(__name__)
app.config['SECRET_KEY'] = 'a_very_secret_key_for_demo'
app.config['UPLOAD_FOLDER'] = '.'

# --- 页面路由 (保持不变) ---
@app.route('/')
def index():
    """根据模型是否存在，渲染主页或上传页。"""
    # 检查 predictor 模块的缓存
    if predictor.MODEL_RESOURCES["model"] is None:
        return render_template('upload.html')
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    """处理文件上传，并调用模块的加载函数。"""
    if 'model' not in request.files or 'mapping' not in request.files:
        flash('请求中缺少模型或映射文件')
        return redirect(url_for('index'))
    
    model_file = request.files['model']
    mapping_file = request.files['mapping']

    if model_file.filename == '' or mapping_file.filename == '':
        flash('未选择文件')
        return redirect(url_for('index'))

    try:
        # 使用模块中定义的路径来保存文件
        model_filename = os.path.basename(predictor.MODEL_PATH)
        mapping_filename = os.path.basename(predictor.MAPPING_PATH)
        
        model_file.save(os.path.join(app.config['UPLOAD_FOLDER'], model_filename))
        mapping_file.save(os.path.join(app.config['UPLOAD_FOLDER'], mapping_filename))

        # 调用模块函数强制从磁盘重新加载模型
        if predictor.load_model(force_reload=True):
            flash('模型文件上传并加载成功！')
        else:
            flash('文件上传成功，但加载模型失败。请检查文件是否正确。')
    except Exception as e:
        flash(f'文件上传或处理失败：{str(e)}')

    return redirect(url_for('index'))

# --- 前端调用的API路由 ---

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    接收前端发来的文本，调用 predict_module 进行预测，返回结构化JSON。
    """
    data = request.get_json()
    if not data or 'text' not in data or not data['text'].strip():
        return jsonify({"success": False, "error": "文本内容不能为空"}), 400
    
    text = data['text']
    # 调用模块的预测函数
    result = predictor.predict_text(text)
    
    if result["success"]:
        return jsonify(result)
    else:
        return jsonify(result), 500

@app.route('/api/retrain', methods=['POST'])
def api_retrain():
    """
    启动一个异步的增量训练任务。
    """
    global TRAINING_STATUS
    with training_status_lock:
        if TRAINING_STATUS['status'] == 'training':
            return jsonify({"success": False, "error": "已有训练任务在进行中，请稍后再试"}), 409 # Conflict

        TRAINING_STATUS = {'status': 'training', 'message': '训练任务已启动...'}

    data = request.get_json()
    new_cases = data.get('texts')
    if not new_cases or not isinstance(new_cases, list):
        TRAINING_STATUS = {'status': 'error', 'message': '输入数据格式错误'}
        return jsonify({"success": False, "error": "需要提供待训练的文本列表"}), 400

    # 在后台线程中执行训练
    thread = threading.Thread(target=training_worker, args=(new_cases,))
    thread.daemon = True
    thread.start()

    return jsonify({"success": True, "data": {"message": "增量训练任务已在后台启动"}})

def training_worker(new_cases):
    """
    这是在后台线程中运行的函数，它调用 train_module 来执行实际的训练。
    """
    global TRAINING_STATUS
    print(f"后台训练 worker 已启动，处理 {len(new_cases)} 个案例。")
    # 调用模块的训练函数
    result = trainer.run_incremental_training(new_cases)
    
    with training_status_lock:
        if result['success']:
            TRAINING_STATUS = {'status': 'finished', 'message': result.get('message', '训练成功完成！')}
        else:
            TRAINING_STATUS = {'status': 'error', 'message': result.get('error', '未知训练错误')}
    print(f"后台训练 worker 已结束，状态: {TRAINING_STATUS['status']}")


@app.route('/api/train-status', methods=['GET'])
def api_train_status():
    """
    轮询此接口以获取当前训练任务的状态。
    """
    global TRAINING_STATUS
    with training_status_lock:
        status_copy = TRAINING_STATUS.copy()
        # 在报告最终状态（完成或错误）后，重置状态以允许新任务
        if status_copy['status'] in ['finished', 'error']:
            TRAINING_STATUS = {'status': 'idle', 'message': ''}
        return jsonify({"success": True, "data": status_copy})

@app.route('/api/reload-model', methods=['POST'])
def api_reload_model():
    """
    强制服务器重新从磁盘加载最新的模型。
    """
    print("接收到前端请求，强制重新加载模型...")
    success = predictor.load_model(force_reload=True)
    if success:
        return jsonify({"success": True, "message": "模型已成功从磁盘重新加载"})
    else:
        return jsonify({"success": False, "error": "重新加载模型失败"}), 500

# --- 应用启动 ---
if __name__ == '__main__':
    # 应用启动时，首次尝试加载模型
    predictor.load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)

