"""
三分类事件检测系统 - 精简机器学习版本
解决中文字符编码问题
修改说明：支持任意数量的事件文件夹，每个文件夹下直接存放.npy文件
"""

import sys
import os

# 解决编码问题 - 添加到最前面
import locale
try:
    locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
except:
    pass

import numpy as np
import pickle
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 机器学习库
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# 机器学习算法 - 仅使用三种
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# 评估指标
from sklearn.metrics import (precision_score, recall_score, f1_score, 
                           accuracy_score, confusion_matrix, classification_report,
                           precision_recall_curve, average_precision_score)

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

# 设置UTF-8编码输出
if sys.version_info.major == 3:
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 设置样式
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

# ==================== 1. 配置类 ====================
class Config:
    def __init__(self):
        # 数据集路径
        self.data_dir ="data"  # 主数据集目录
        
        # 自动检测数据集中的类别文件夹
        self.classes = self._detect_classes()
        
        # 特征工程参数
        self.use_pca = True
        self.n_components_pca = 0.95  # 保留95%的方差
        
        # 模型参数
        self.test_size = 0.2
        self.val_size = 0.1
        self.random_state = 42
        self.cv_folds = 5
        
        # 保存路径
        self.results_dir = "result/ml"
        self.model_dir = os.path.join(self.results_dir, "simple_models")
        self.scaler_dir = os.path.join(self.results_dir, "simple_scalers")
        self.results_dir = os.path.join(self.results_dir, "simple_results")
        self.figures_dir = os.path.join(self.results_dir, "simple_figures")
        
        # 推理设置
        self.best_model_name = "best_model.pkl"
        
    def _detect_classes(self):
        """自动检测数据集中的类别文件夹"""
        classes = []
        if os.path.exists(self.data_dir):
            for item in os.listdir(self.data_dir):
                item_path = os.path.join(self.data_dir, item)
                # 检查是否是文件夹
                if os.path.isdir(item_path):
                    # 检查文件夹内是否有.npy文件
                    npy_files = [f for f in os.listdir(item_path) if f.endswith('.npy')]
                    if npy_files:
                        classes.append(item)
        
        if not classes:
            print(f"警告: 在 {self.data_dir} 中未找到有效的类别文件夹，使用默认类别")
            classes = ['背景噪声', '人工挖掘', '挖掘机']
        
        print(f"自动检测到的类别: {classes}")
        return classes
    
    def create_directories(self):
        """创建所有必要的目录"""
        for directory in [self.model_dir, self.scaler_dir, 
                         self.results_dir, self.figures_dir]:
            os.makedirs(directory, exist_ok=True)
            print(f"目录已创建: {directory}")

# ==================== 2. 数据加载和特征工程类 ====================
class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()
        self.pca = None
        self.label_encoder = LabelEncoder()
        
    def safe_load_npy(self, file_path):
        """安全加载.npy文件，处理编码问题"""
        try:
            # 尝试直接加载
            return np.load(file_path)
        except (UnicodeDecodeError, OSError):
            try:
                # 尝试用bytes方式加载
                file_path_bytes = file_path.encode('utf-8')
                return np.load(file_path_bytes)
            except:
                try:
                    # 尝试用Latin-1编码
                    file_path_bytes = file_path.encode('latin-1', errors='ignore')
                    return np.load(file_path_bytes)
                except:
                    # 最后尝试用内存映射方式
                    return np.load(file_path, allow_pickle=True, mmap_mode='r')
    
    def load_data(self):
        """加载所有.npy文件并提取核心特征"""
        print("开始加载数据...")
        all_features = []
        all_labels = []
        file_paths = []
        
        # 自动检测类别
        detected_classes = self.config.classes
        print(f"检测到 {len(detected_classes)} 个类别: {detected_classes}")
        
        for class_idx, class_name in enumerate(detected_classes):
            class_dir = os.path.join(self.config.data_dir, class_name)
            
            # 打印调试信息
            print(f"\n检查目录: {class_dir}")
            print(f"目录是否存在: {os.path.exists(class_dir)}")
            
            if not os.path.exists(class_dir):
                print(f"警告: 目录不存在 {class_dir}")
                continue
            
            try:
                # 安全列出文件 - 只查找.npy文件
                all_files = os.listdir(class_dir)
                npy_files = [f for f in all_files if f.endswith('.npy')]
                print(f"找到 {len(npy_files)} 个.npy文件")
                
                # 显示前几个文件示例
                if npy_files:
                    print(f"文件示例: {npy_files[:3]}")
                    
            except (UnicodeDecodeError, OSError) as e:
                print(f"读取目录 {class_dir} 时出错: {str(e)}")
                continue
            
            if not npy_files:
                print(f"警告: 在 {class_dir} 中未找到.npy文件")
                continue
                
            print(f"加载类别 '{class_name}' 的 {len(npy_files)} 个文件...")
            loaded_count = 0
            
            for file in npy_files:
                try:
                    # 安全构建文件路径
                    file_path = os.path.join(class_dir, file)
                    
                    # 安全加载数据
                    data = self.safe_load_npy(file_path)
                    
                    # 检查数据是否有效
                    if data is None or data.size == 0:
                        print(f"警告: 文件 {file} 数据为空")
                        continue
                    
                    # 提取特征
                    features = self.extract_core_features(data)
                    
                    all_features.append(features)
                    all_labels.append(class_name)
                    file_paths.append(file_path)
                    loaded_count += 1
                    
                except Exception as e:
                    print(f"加载文件 {file} 时出错: {type(e).__name__}: {str(e)}")
                    continue
            
            print(f"成功加载 {loaded_count}/{len(npy_files)} 个文件")
        
        if not all_features:
            raise ValueError("未加载到任何有效数据")
        
        # 转换为numpy数组
        X = np.array(all_features)
        y = np.array(all_labels)
        
        print(f"\n数据加载完成。总样本数: {X.shape[0]}, 特征数: {X.shape[1]}")
        
        # 显示类别分布
        unique, counts = np.unique(y, return_counts=True)
        for cls, count in zip(unique, counts):
            print(f"  类别 {cls}: {count} 个样本 ({count/len(y)*100:.1f}%)")
        
        # 检查数据是否平衡
        if len(counts) > 1:
            balance_ratio = counts.max() / counts.min()
            if balance_ratio > 3:
                print(f"警告: 数据类别不平衡，最大/最小样本比: {balance_ratio:.2f}")
        
        return X, y, file_paths
    
    def extract_core_features(self, data):
        """从原始数据中提取核心特征"""
        features = []
        
        try:
            # 确保数据是一维的
            if len(data.shape) > 1:
                data = data.flatten()
            
            # 检查数据是否有效
            if len(data) == 0:
                return np.zeros(14)  # 返回零特征
            
            # 1. 基本统计特征 (8个)
            features.extend([
                np.mean(data),                    # 均值
                np.std(data),                     # 标准差
                np.var(data),                     # 方差
                np.min(data),                      # 最小值
                np.max(data),                      # 最大值
                np.median(data),                   # 中位数
                np.percentile(data, 25),           # 25%分位数
                np.percentile(data, 75),           # 75%分位数
            ])
            
            # 2. 简化的频域特征 (4个)
            try:
                # FFT变换
                fft_data = np.abs(np.fft.fft(data))
                fft_freq = np.fft.fftfreq(len(data))
                
                # 选择正频率部分
                positive_freq = fft_freq > 0
                fft_data = fft_data[positive_freq]
                fft_freq = fft_freq[positive_freq]
                
                if len(fft_data) > 0:
                    features.extend([
                        np.mean(fft_data),                    # 平均幅度
                        np.std(fft_data),                     # 幅度标准差
                        fft_freq[np.argmax(fft_data)],        # 主频
                        np.sum(fft_data[:len(fft_data)//4]) / (np.sum(fft_data) + 1e-10),  # 低频能量比
                    ])
                else:
                    features.extend([0] * 4)
            except:
                features.extend([0] * 4)
            
            # 3. 关键时域特征 (2个)
            features.extend([
                np.sum(np.abs(np.diff(data))),        # 总变差
                len(np.where(np.diff(np.sign(data)))[0]) / (len(data) + 1e-10),  # 过零率
            ])
            
        except Exception as e:
            # 如果特征提取失败，返回零特征
            print(f"特征提取失败: {str(e)}")
            features = [0] * 14
        
        return np.array(features)
    
    def preprocess_data(self, X, y, fit=True):
        """数据预处理：标准化和PCA降维"""
        print("\n开始数据预处理...")
        
        if fit:
            # 编码标签
            y_encoded = self.label_encoder.fit_transform(y)
            
            # 检查数据
            print(f"原始数据形状: X={X.shape}, y={y_encoded.shape}")
            
            # 标准化
            X_scaled = self.scaler.fit_transform(X)
            print(f"标准化后数据形状: {X_scaled.shape}")
            
            # PCA降维
            if self.config.use_pca and X_scaled.shape[1] > 2:
                print("进行PCA降维...")
                self.pca = PCA(n_components=self.config.n_components_pca)
                X_scaled = self.pca.fit_transform(X_scaled)
                print(f"PCA后维度: {X_scaled.shape[1]}")
                print(f"解释方差比例: {np.sum(self.pca.explained_variance_ratio_):.3f}")
            
            # 保存预处理对象
            self.save_preprocessors()
        else:
            # 编码标签
            y_encoded = self.label_encoder.transform(y)
            
            # 标准化
            X_scaled = self.scaler.transform(X)
            
            # PCA
            if self.pca:
                X_scaled = self.pca.transform(X_scaled)
        
        print(f"预处理完成。最终特征维度: {X_scaled.shape[1]}")
        return X_scaled, y_encoded
    
    def save_preprocessors(self):
        """保存预处理对象"""
        try:
            pickle.dump(self.scaler, open(os.path.join(self.config.scaler_dir, 'scaler.pkl'), 'wb'))
            if self.pca:
                pickle.dump(self.pca, open(os.path.join(self.config.scaler_dir, 'pca.pkl'), 'wb'))
            pickle.dump(self.label_encoder, open(os.path.join(self.config.scaler_dir, 'label_encoder.pkl'), 'wb'))
            print("预处理对象已保存")
        except Exception as e:
            print(f"保存预处理对象时出错: {str(e)}")

# ==================== 3. 模型训练和评估类 ====================
class ModelTrainer:
    def __init__(self, config):
        self.config = config
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.history = {}
        
    def initialize_models(self):
        """初始化三种机器学习模型"""
        print("\n初始化机器学习模型...")
        
        # 简化参数，避免复杂调参
        self.models = {
            'Logistic Regression': {
                'model': LogisticRegression(
                    max_iter=1000,
                    random_state=self.config.random_state,
                    class_weight='balanced'
                ),
                'params': {
                    'C': [0.1, 1, 10],
                    'solver': ['lbfgs']
                }
            },
            'Random Forest': {
                'model': RandomForestClassifier(
                    n_estimators=100,
                    random_state=self.config.random_state,
                    class_weight='balanced'
                ),
                'params': {
                    'n_estimators': [50, 100],
                    'max_depth': [10, 20]
                }
            },
            'SVM': {
                'model': SVC(
                    probability=True,
                    random_state=self.config.random_state,
                    class_weight='balanced'
                ),
                'params': {
                    'C': [0.1, 1],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale']
                }
            }
        }
        
        print(f"已初始化 {len(self.models)} 个模型")
        for model_name in self.models.keys():
            print(f"  - {model_name}")
    
    def train_and_evaluate(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """训练并评估所有模型"""
        print("\n开始训练和评估模型...")
        
        best_score = 0
        results = {}
        
        for model_name, model_info in self.models.items():
            print(f"\n{'='*60}")
            print(f"训练模型: {model_name}")
            print(f"{'='*60}")
            
            try:
                model = model_info['model']
                params = model_info['params']
                
                # 检查数据
                if X_train.shape[0] < 10:
                    print(f"训练数据不足 ({X_train.shape[0]} 样本)，跳过 {model_name}")
                    continue
                
                # 简化的超参数调优
                print(f"训练样本数: {X_train.shape[0]}, 特征数: {X_train.shape[1]}")
                
                if params and X_train.shape[0] > 20:
                    print(f"进行超参数调优...")
                    try:
                        grid_search = GridSearchCV(
                            model, 
                            params, 
                            cv=min(3, X_train.shape[0]//5),  # 动态调整CV折数
                            scoring='f1_macro',
                            n_jobs=1,  # 减少并行以防止编码问题
                            verbose=0
                        )
                        grid_search.fit(X_train, y_train)
                        best_model = grid_search.best_estimator_
                        print(f"最佳参数: {grid_search.best_params_}")
                    except Exception as e:
                        print(f"网格搜索失败，使用默认参数: {str(e)}")
                        best_model = model
                        best_model.fit(X_train, y_train)
                else:
                    best_model = model
                    best_model.fit(X_train, y_train)
                
                # 在验证集上评估
                if X_val.shape[0] > 0:
                    y_val_pred = best_model.predict(X_val)
                    y_val_proba = best_model.predict_proba(X_val) if hasattr(best_model, 'predict_proba') else None
                    
                    # 计算指标
                    val_accuracy = accuracy_score(y_val, y_val_pred)
                    val_precision = precision_score(y_val, y_val_pred, average='macro', zero_division=0)
                    val_recall = recall_score(y_val, y_val_pred, average='macro', zero_division=0)
                    val_f1 = f1_score(y_val, y_val_pred, average='macro', zero_division=0)
                    
                    print(f"验证集结果:")
                    print(f"  准确率: {val_accuracy:.4f}")
                    print(f"  精确率: {val_precision:.4f}")
                    print(f"  召回率: {val_recall:.4f}")
                    print(f"  F1-Score: {val_f1:.4f}")
                else:
                    val_f1 = 0
                
                # 在测试集上评估
                if X_test.shape[0] > 0:
                    y_test_pred = best_model.predict(X_test)
                    y_test_proba = best_model.predict_proba(X_test) if hasattr(best_model, 'predict_proba') else None
                    
                    test_accuracy = accuracy_score(y_test, y_test_pred)
                    test_precision = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
                    test_recall = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
                    test_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)
                    
                    print(f"测试集结果:")
                    print(f"  准确率: {test_accuracy:.4f}")
                    print(f"  精确率: {test_precision:.4f}")
                    print(f"  召回率: {test_recall:.4f}")
                    print(f"  F1-Score: {test_f1:.4f}")
                    
                    # 计算mAP
                    if y_test_proba is not None:
                        n_classes = len(np.unique(y_test))
                        y_test_binarized = np.eye(n_classes)[y_test]
                        
                        ap_per_class = []
                        for i in range(n_classes):
                            ap = average_precision_score(y_test_binarized[:, i], y_test_proba[:, i])
                            ap_per_class.append(ap)
                        
                        mAP = np.mean(ap_per_class)
                        print(f"  mAP: {mAP:.4f}")
                    else:
                        mAP = 0.0
                    
                    # 计算FPS
                    try:
                        start_time = time.time()
                        for _ in range(100):
                            _ = best_model.predict(X_test[:min(10, X_test.shape[0])])
                        end_time = time.time()
                        fps = 1000 / (end_time - start_time) if (end_time - start_time) > 0 else 0
                        print(f"  推理速度: {fps:.2f} FPS")
                    except:
                        fps = 0
                else:
                    test_accuracy = test_precision = test_recall = test_f1 = mAP = fps = 0
                
                # 保存结果
                results[model_name] = {
                    'model': best_model,
                    'test_accuracy': test_accuracy,
                    'test_precision': test_precision,
                    'test_recall': test_recall,
                    'test_f1': test_f1,
                    'mAP': mAP,
                    'fps': fps,
                    'y_test_pred': y_test_pred if 'y_test_pred' in locals() else None,
                    'y_test_proba': y_test_proba if 'y_test_proba' in locals() else None,
                    'y_test': y_test
                }
                
                # 保存模型
                try:
                    model_path = os.path.join(self.config.model_dir, f"{model_name.replace(' ', '_')}.pkl")
                    pickle.dump(best_model, open(model_path, 'wb'))
                    print(f"模型已保存: {model_path}")
                except Exception as e:
                    print(f"保存模型时出错: {str(e)}")
                
                # 更新最佳模型
                if val_f1 > best_score:
                    best_score = val_f1
                    self.best_model = best_model
                    self.best_model_name = model_name
                    print(f"✓ 当前最佳模型: {model_name} (F1: {val_f1:.4f})")
                    
            except Exception as e:
                print(f"训练模型 {model_name} 时出错: {type(e).__name__}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        self.history = results
        return results
    
    def save_best_model(self):
        """保存最佳模型"""
        if self.best_model:
            try:
                best_model_path = os.path.join(self.config.model_dir, self.config.best_model_name)
                pickle.dump(self.best_model, open(best_model_path, 'wb'))
                print(f"\n最佳模型已保存: {best_model_path}")
                print(f"最佳模型: {self.best_model_name}")
            except Exception as e:
                print(f"保存最佳模型时出错: {str(e)}")
        else:
            print("没有可保存的最佳模型")

# ==================== 4. 可视化分析类 ====================
class Visualizer:
    def __init__(self, config, trainer):
        self.config = config
        self.trainer = trainer
        self.results = trainer.history
        
    def plot_model_comparison(self):
        """绘制模型性能比较图"""
        if not self.results:
            print("没有可用的结果进行可视化")
            return
        
        models = list(self.results.keys())
        metrics = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'mAP', 'fps']
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'mAP', 'FPS']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 为三个模型设置不同的颜色
        
        for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            values = [self.results[model][metric] for model in models]
            
            bars = axes[idx].bar(models, values, color=colors[:len(models)])
            axes[idx].set_title(f'{metric_name} Comparison', fontsize=14, fontweight='bold')
            axes[idx].set_ylabel(metric_name, fontsize=12)
            axes[idx].set_xlabel('Models', fontsize=12)
            axes[idx].tick_params(axis='x', rotation=45)
            
            # 在每个柱子上添加数值
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                              f'{value:.3f}',
                              ha='center', va='bottom', fontsize=10)
            
            # 为最佳模型添加特殊标记
            if self.trainer.best_model_name in models:
                best_idx = models.index(self.trainer.best_model_name)
                bars[best_idx].set_edgecolor('red')
                bars[best_idx].set_linewidth(3)
        
        plt.tight_layout()
        save_path = os.path.join(self.config.figures_dir, 'model_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"模型比较图已保存: {save_path}")
    
    def plot_pr_curves(self):
        """绘制P-R曲线"""
        if not self.results:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, result) in enumerate(self.results.items()):
            ax = axes[idx]
            
            if 'y_test_proba' not in result or result['y_test_proba'] is None:
                ax.text(0.5, 0.5, 'No Probability\nEstimates', 
                       ha='center', va='center', fontsize=12)
                ax.set_title(model_name, fontsize=12)
                continue
            
            y_test = result['y_test']
            y_proba = result['y_test_proba']
            n_classes = len(np.unique(y_test))
            
            # 二值化标签
            y_test_binarized = np.eye(n_classes)[y_test]
            
            # 为每个类别绘制P-R曲线
            for i in range(n_classes):
                precision, recall, _ = precision_recall_curve(
                    y_test_binarized[:, i], y_proba[:, i]
                )
                ap = average_precision_score(y_test_binarized[:, i], y_proba[:, i])
                ax.plot(recall, precision, lw=2, 
                       label=f'{self.config.classes[i]} (AP={ap:.3f})')
            
            ax.set_xlabel('Recall', fontsize=10)
            ax.set_ylabel('Precision', fontsize=10)
            ax.set_title(f'{model_name}\nmAP={result["mAP"]:.3f}', fontsize=12)
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
        
        plt.tight_layout()
        save_path = os.path.join(self.config.figures_dir, 'pr_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"P-R曲线图已保存: {save_path}")
    
    def plot_confusion_matrices(self):
        """绘制混淆矩阵"""
        if not self.results:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (model_name, result) in enumerate(self.results.items()):
            ax = axes[idx]
            
            y_test = result['y_test']
            y_pred = result['y_test_pred']
            
            cm = confusion_matrix(y_test, y_pred)
            
            # 计算归一化混淆矩阵
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            im = ax.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
            ax.set_title(f'{model_name}\nAccuracy: {result["test_accuracy"]:.3f}', fontsize=12)
            
            # 添加颜色条
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            # 设置刻度标签
            tick_marks = np.arange(len(self.config.classes))
            ax.set_xticks(tick_marks)
            ax.set_yticks(tick_marks)
            ax.set_xticklabels(self.config.classes, rotation=45, fontsize=10)
            ax.set_yticklabels(self.config.classes, fontsize=10)
            
            # 在格子中添加数值
            thresh = cm_normalized.max() / 2.
            for i in range(cm_normalized.shape[0]):
                for j in range(cm_normalized.shape[1]):
                    ax.text(j, i, f'{cm[i, j]}\n({cm_normalized[i, j]:.2f})',
                           ha="center", va="center",
                           color="white" if cm_normalized[i, j] > thresh else "black",
                           fontsize=9)
            
            ax.set_ylabel('True Label', fontsize=10)
            ax.set_xlabel('Predicted Label', fontsize=10)
        
        plt.tight_layout()
        save_path = os.path.join(self.config.figures_dir, 'confusion_matrices.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"混淆矩阵图已保存: {save_path}")
    
    def generate_report(self):
        """生成评估报告"""
        if not self.results:
            return
        
        report_path = os.path.join(self.config.results_dir, 'evaluation_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("三分类事件检测模型评估报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("数据集信息:\n")
            f.write("-" * 40 + "\n")
            f.write(f"检测到的类别: {self.config.classes}\n")
            f.write(f"类别数量: {len(self.config.classes)}\n\n")
            
            f.write("模型配置:\n")
            f.write("-" * 40 + "\n")
            f.write(f"使用模型: {list(self.results.keys())}\n\n")
            
            f.write("模型性能对比:\n")
            f.write("-" * 40 + "\n")
            
            # 性能表格
            f.write(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'mAP':<10} {'FPS':<10}\n")
            f.write("-" * 80 + "\n")
            
            for model_name, result in self.results.items():
                f.write(f"{model_name:<20} ")
                f.write(f"{result['test_accuracy']:<10.4f} ")
                f.write(f"{result['test_precision']:<10.4f} ")
                f.write(f"{result['test_recall']:<10.4f} ")
                f.write(f"{result['test_f1']:<10.4f} ")
                f.write(f"{result['mAP']:<10.4f} ")
                f.write(f"{result['fps']:<10.2f}\n")
            
            f.write("\n最佳模型信息:\n")
            f.write("-" * 40 + "\n")
            if self.trainer.best_model_name:
                best_result = self.results[self.trainer.best_model_name]
                f.write(f"模型名称: {self.trainer.best_model_name}\n")
                f.write(f"测试集F1-Score: {best_result['test_f1']:.4f}\n")
                f.write(f"测试集准确率: {best_result['test_accuracy']:.4f}\n")
                f.write(f"mAP: {best_result['mAP']:.4f}\n")
                f.write(f"推理速度: {best_result['fps']:.2f} FPS\n\n")
                
                f.write("详细分类报告:\n")
                f.write("-" * 40 + "\n")
                y_test = best_result['y_test']
                y_pred = best_result['y_test_pred']
                
                report = classification_report(y_test, y_pred, 
                                             target_names=self.config.classes,
                                             digits=4)
                f.write(report)
        
        print(f"\n评估报告已保存: {report_path}")
        
        # 控制台输出摘要
        print("\n" + "=" * 70)
        print("模型性能摘要")
        print("=" * 70)
        print(f"{'Model':<20} {'F1-Score':<10} {'Accuracy':<10} {'mAP':<10} {'FPS':<10}")
        print("-" * 70)
        
        for model_name, result in self.results.items():
            is_best = "*" if model_name == self.trainer.best_model_name else ""
            print(f"{model_name:<20} {result['test_f1']:<10.4f}{is_best} "
                  f"{result['test_accuracy']:<10.4f} {result['mAP']:<10.4f} {result['fps']:<10.2f}")

# ==================== 5. 推理器类 ====================
class InferenceEngine:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.processor = DataProcessor(config)
        
        # 加载预处理对象
        try:
            self.scaler = pickle.load(open(os.path.join(config.scaler_dir, 'scaler.pkl'), 'rb'))
            self.label_encoder = pickle.load(open(os.path.join(config.scaler_dir, 'label_encoder.pkl'), 'rb'))
            
            pca_path = os.path.join(config.scaler_dir, 'pca.pkl')
            self.pca = pickle.load(open(pca_path, 'rb')) if os.path.exists(pca_path) else None
            
            print("预处理对象加载成功")
        except Exception as e:
            print(f"警告: 预处理对象加载失败: {e}")
            self.scaler = None
            self.pca = None
            self.label_encoder = None
    
    def load_model(self, model_path):
        """加载训练好的模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        self.model = pickle.load(open(model_path, 'rb'))
        print(f"模型加载成功: {model_path}")
        print(f"模型类型: {type(self.model).__name__}")
        
        return self.model
    
    def predict_single_file(self, npy_file_path):
        """预测单个.npy文件"""
        if not os.path.exists(npy_file_path):
            raise FileNotFoundError(f"文件不存在: {npy_file_path}")
        
        # 加载数据
        data = np.load(npy_file_path)
        
        # 提取特征
        features = self.processor.extract_core_features(data)
        
        # 预处理特征
        features = features.reshape(1, -1)
        
        # 标准化
        if self.scaler:
            features = self.scaler.transform(features)
        
        # PCA降维
        if self.pca:
            features = self.pca.transform(features)
        
        # 预测
        if self.model is None:
            raise ValueError("模型未加载，请先加载模型")
        
        start_time = time.time()
        prediction = self.model.predict(features)[0]
        prediction_time = time.time() - start_time
        
        # 获取概率（如果可用）
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
        else:
            probabilities = None
        
        # 解码预测结果
        if self.label_encoder:
            predicted_class = self.label_encoder.inverse_transform([prediction])[0]
        else:
            predicted_class = self.config.classes[prediction]
        
        # 构建结果
        result = {
            'file': os.path.basename(npy_file_path),
            'file_path': npy_file_path,
            'predicted_class': predicted_class,
            'prediction_time': prediction_time,
            'confidence': None
        }
        
        if probabilities is not None:
            result['probabilities'] = {}
            for i, prob in enumerate(probabilities):
                if self.label_encoder:
                    class_name = self.label_encoder.inverse_transform([i])[0]
                else:
                    class_name = self.config.classes[i] if i < len(self.config.classes) else f"类别{i}"
                result['probabilities'][class_name] = float(prob)
            
            result['confidence'] = float(np.max(probabilities))
        
        return result
    
    def predict_batch(self, input_path):
        """批量预测.npy文件"""
        results = []
        
        if os.path.isfile(input_path) and input_path.endswith('.npy'):
            # 单个文件
            try:
                result = self.predict_single_file(input_path)
                results.append(result)
            except Exception as e:
                print(f"处理文件 {input_path} 时出错: {str(e)}")
        
        elif os.path.isdir(input_path):
            # 目录中的所有.npy文件
            npy_files = []
            for root, dirs, files in os.walk(input_path):
                for file in files:
                    if file.endswith('.npy'):
                        npy_files.append(os.path.join(root, file))
            
            print(f"找到 {len(npy_files)} 个.npy文件")
            
            for npy_file in npy_files:
                try:
                    result = self.predict_single_file(npy_file)
                    results.append(result)
                except Exception as e:
                    print(f"处理文件 {npy_file} 时出错: {str(e)}")
        else:
            raise ValueError(f"输入路径无效: {input_path}")
        
        return results
    
    def print_results(self, results):
        """打印预测结果"""
        if not results:
            print("没有预测结果")
            return
        
        print("\n" + "=" * 60)
        print("预测结果")
        print("=" * 60)
        
        # 统计预测结果
        class_counts = {}
        total_time = 0
        
        for result in results:
            pred_class = result['predicted_class']
            class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
            total_time += result['prediction_time']
        
        print(f"\n总体统计:")
        print(f"  总文件数: {len(results)}")
        print(f"  总预测时间: {total_time:.4f}秒")
        print(f"  平均预测时间: {total_time/len(results):.6f}秒/文件")
        print(f"  预测分布:")
        for class_name, count in class_counts.items():
            percentage = (count / len(results)) * 100
            print(f"    {class_name}: {count} ({percentage:.1f}%)")
        
        # 显示前5个详细结果
        print(f"\n详细结果 (前5个):")
        print("-" * 60)
        
        for i, result in enumerate(results[:5]):
            print(f"\n[{i+1}] 文件: {result['file']}")
            print(f"    预测类别: {result['predicted_class']}")
            
            if result['confidence'] is not None:
                print(f"    置信度: {result['confidence']:.4f}")
            
            if 'probabilities' in result:
                print("    各类别概率:")
                for class_name, prob in sorted(result['probabilities'].items(), 
                                              key=lambda x: x[1], reverse=True):
                    print(f"      {class_name}: {prob:.4f}")
        
        if len(results) > 5:
            print(f"\n... 还有 {len(results) - 5} 个文件未显示")

# ==================== 6. 主函数 ====================
def main():
    """主训练流程"""
    print("=" * 60)
    print("事件检测系统 - 精简机器学习版")
    print("使用模型: Logistic Regression, Random Forest, SVM")
    print("=" * 60)
    
    # 1. 初始化配置
    config = Config()
    config.create_directories()
    
    # 2. 加载和预处理数据
    print("\n[1/4] 数据加载和预处理")
    processor = DataProcessor(config)
    
    try:
        X, y, file_paths = processor.load_data()
    except ValueError as e:
        print(f"数据加载失败: {str(e)}")
        print(f"请确保数据集目录结构正确:")
        print(f"{config.data_dir}/")
        print(f"  ├── 类别1/")
        print(f"  │   ├── file1.npy")
        print(f"  │   ├── file2.npy")
        print(f"  │   └── ...")
        print(f"  ├── 类别2/")
        print(f"  │   ├── file1.npy")
        print(f"  │   ├── file2.npy")
        print(f"  │   └── ...")
        print(f"  └── ...")
        return
    
    # 3. 数据预处理
    X_processed, y_encoded = processor.preprocess_data(X, y, fit=True)
    
    # 4. 划分数据集
    print("\n[2/4] 划分数据集")
    # 先划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_encoded, 
        test_size=config.test_size, 
        random_state=config.random_state,
        stratify=y_encoded
    )
    
    # 再从训练集中划分验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=config.val_size/(1-config.test_size),
        random_state=config.random_state,
        stratify=y_train
    )
    
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"验证集: {X_val.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")
    
    # 5. 训练模型
    print("\n[3/4] 训练机器学习模型")
    trainer = ModelTrainer(config)
    trainer.initialize_models()
    
    results = trainer.train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test)
    
    if not results:
        print("没有模型训练成功，请检查数据和参数")
        return
    
    # 6. 可视化分析
    print("\n[4/4] 可视化分析和报告生成")
    visualizer = Visualizer(config, trainer)
    
    # 生成可视化图表
    visualizer.plot_model_comparison()
    visualizer.plot_pr_curves()
    visualizer.plot_confusion_matrices()
    
    # 生成评估报告
    visualizer.generate_report()
    
    # 保存最佳模型
    trainer.save_best_model()
    
    # 演示推理
    print("\n" + "=" * 60)
    print("演示推理功能")
    print("=" * 60)
    
    inference_engine = InferenceEngine(config)
    
    # 加载最佳模型
    best_model_path = os.path.join(config.model_dir, config.best_model_name)
    if os.path.exists(best_model_path):
        inference_engine.load_model(best_model_path)
        
        # 从测试集中选一个样本进行演示
        if file_paths:
            demo_file = file_paths[0]
            if os.path.exists(demo_file):
                print(f"\n演示推理 - 文件: {os.path.basename(demo_file)}")
                result = inference_engine.predict_single_file(demo_file)
                
                print(f"预测结果:")
                print(f"  类别: {result['predicted_class']}")
                if result['confidence']:
                    print(f"  置信度: {result['confidence']:.4f}")
                print(f"  预测时间: {result['prediction_time']:.6f}秒")
    
    print("\n" + "=" * 60)
    print("训练流程完成!")
    print("=" * 60)
    
    # 打印使用说明
    print("\n使用说明:")
    print("-" * 40)
    print("1. 批量推理:")
    print("   python script.py --mode inference --model simple_models/best_model.pkl --input path/to/npy/files/")
    print("\n2. 单个文件推理:")
    print("   python script.py --mode inference --model simple_models/best_model.pkl --input path/to/file.npy")

# ==================== 7. 命令行接口 ====================
if __name__ == "__main__":
    main()