import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import time
from datetime import datetime
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.family'] = 'SimHei' 

# 设置随机种子保证可复现性
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)

# ==================== 1. 配置类 ====================
class Config:
    def __init__(self):
        # 数据集路径配置
        self.data_dir = "data"  # 主数据集目录
        
        # 自动检测数据集中的类别文件夹
        self.classes = self._detect_classes()
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
        # 训练参数
        self.batch_size = 32
        self.learning_rate = 0.001
        self.num_epochs = 10
        self.patience = 10  # 早停耐心值
        
        # 模型参数
        self.input_size = None  # 将从数据中自动推断
        self.hidden_size = 128
        self.num_classes = len(self.classes)
        
        # 路径参数
        self.results_dir = "result/CNN"
        self.model_save_path = os.path.join(self.results_dir, "best_model.pth")
        
        # 设备配置
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def _detect_classes(self):
        """自动检测数据集中的类别文件夹"""
        classes = []
        if os.path.exists(self.data_dir):
            for item in os.listdir(self.data_dir):
                item_path = os.path.join(self.data_dir, item)
                if os.path.exists(item_path) and os.path.isdir(item_path):
                    # 检查是否有.npy文件
                    npy_files = [f for f in os.listdir(item_path) if f.endswith('.npy')]
                    if npy_files:
                        classes.append(item)
        
        if not classes:
            print(f"警告: 在 {self.data_dir} 中未找到有效的类别文件夹，使用默认类别")
            classes = ['背景噪声', '人工挖掘', '挖掘机']
        
        print(f"自动检测到的类别: {classes}")
        return classes
    
    def create_directories(self):
        """创建必要的目录"""
        os.makedirs(self.results_dir, exist_ok=True)

# ==================== 2. 自定义数据集类 ====================
class Dataset(Dataset):
    def __init__(self, data_dir, classes, class_to_idx, transform=None):
        """
        初始化数据集 - 自动读取所有类别文件夹下的npy_slices中的.npy文件
        Args:
            data_dir: 数据集根目录
            classes: 类别列表
            class_to_idx: 类别到索引的映射
        """
        self.data = []
        self.labels = []
        self.transform = transform
        
        print(f"开始加载数据集，根目录: {data_dir}")
        
        # 遍历所有类别文件夹
        for class_name in classes:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"警告: {class_dir} 不存在，跳过")
                continue
            
            class_files = []
            # 读取所有.npy文件
            for file_name in os.listdir(class_dir):
                if file_name.endswith('.npy'):
                    file_path = os.path.join(class_dir, file_name)
                    self.data.append(file_path)
                    self.labels.append(class_to_idx[class_name])
                    class_files.append(file_name)
            
            print(f"  类别 '{class_name}': 找到 {len(class_files)} 个.npy文件")
        
        if len(self.data) == 0:
            print("错误: 未找到任何.npy文件！")
            print("请确保目录结构如下:")
            print(f"{data_dir}/")
            print("  ├── 类别1/")
            print("  │   └── npy_slices/")
            print("  │       ├── file1.npy")
            print("  │       ├── file2.npy")
            print("  │       └── ...")
            print("  ├── 类别2/")
            print("  │   └── npy_slices/")
            print("  │       ├── file1.npy")
            print("  │       └── ...")
            print("  └── ...")
        else:
            label_counts = np.bincount(self.labels)
            print(f"\n数据集加载完成，共 {len(self.data)} 个样本")
            print("类别分布:")
            for i, class_name in enumerate(classes):
                count = label_counts[i] if i < len(label_counts) else 0
                print(f"  {class_name}: {count} 个样本 ({count/len(self.data)*100:.1f}%)")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # 加载.npy文件
        file_path = self.data[idx]
        data = np.load(file_path)
        
        # 转换为tensor
        data = torch.FloatTensor(data)
        
        # 如果是1D数据，添加通道维度
        if len(data.shape) == 1:
            data = data.unsqueeze(0)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        if self.transform:
            data = self.transform(data)
            
        return data, label

# ==================== 3. 神经网络模型 ====================
class EventClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_classes=3):
        super(EventClassifier, self).__init__()
        
        # 动态构建模型结构
        if len(input_size) == 2:  # 2D数据 (channels, length)
            channels, length = input_size
            self.conv1 = nn.Conv1d(channels, 32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
            self.pool = nn.MaxPool1d(2)
            
            # 计算全连接层输入大小
            conv_output_size = length // 4  # 经过两次池化
            self.fc_input_size = 64 * conv_output_size
            
            self.fc1 = nn.Linear(self.fc_input_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, num_classes)
            
            self.is_conv = True
            
        elif len(input_size) == 1:  # 1D数据
            self.fc1 = nn.Linear(input_size[0], hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
            self.fc3 = nn.Linear(hidden_size // 2, num_classes)
            self.is_conv = False
            
        else:
            raise ValueError(f"不支持的输入维度: {input_size}")
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.bn1 = nn.BatchNorm1d(32) if self.is_conv else None
        self.bn2 = nn.BatchNorm1d(64) if self.is_conv else None
        
    def forward(self, x):
        if self.is_conv:
            # CNN分支
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.pool(x)
            x = self.relu(self.bn2(self.conv2(x)))
            x = self.pool(x)
            x = x.view(x.size(0), -1)  # 展平
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
        else:
            # MLP分支
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.relu(self.fc2(x))
            x = self.dropout(x)
            x = self.fc3(x)
        
        return x

# ==================== 4. 训练器类 ====================
class Trainer:
    def __init__(self, model, config, train_loader, val_loader):
        self.model = model.to(config.device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.5)
        
        # 训练记录
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.patience_counter = 0
        
    def train_epoch(self):
        self.model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            data, targets = data.to(self.config.device), targets.to(self.config.device)
            
            # 前向传播
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # 进度显示
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}')
        
        epoch_loss /= len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, targets in self.val_loader:
                data, targets = data.to(self.config.device), targets.to(self.config.device)
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        val_loss /= len(self.val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc, all_predictions, all_targets
    
    def train(self):
        print(f"开始训练，使用设备: {self.config.device}")
        print(f"训练样本数: {len(self.train_loader.dataset)}")
        print(f"验证样本数: {len(self.val_loader.dataset)}")
        
        start_time = time.time()
        
        for epoch in range(self.config.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print("-" * 50)
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # 验证
            val_loss, val_acc, _, _ = self.validate()
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # 学习率调整
            self.scheduler.step(val_loss)
            
            print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
            print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%")
            
            # 早停和模型保存
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0
                
                # 保存最佳模型
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'config': self.config.__dict__,
                    'input_size': self.config.input_size,
                    'classes': self.config.classes  # 保存类别信息
                }, self.config.model_save_path)
                print(f"模型已保存到 {self.config.model_save_path}")
            else:
                self.patience_counter += 1
                
            if self.patience_counter >= self.config.patience:
                print(f"早停触发，最佳验证准确率: {self.best_val_acc:.2f}%")
                break
        
        training_time = time.time() - start_time
        print(f"\n训练完成！总时间: {training_time:.2f}秒")
        
        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.model

# ==================== 5. 评估器类 ====================
class Evaluator:
    def __init__(self, model, config, test_loader):
        self.model = model.to(config.device)
        self.config = config
        self.test_loader = test_loader
        self.classes = config.classes
        
    def calculate_metrics(self):
        """计算所有评估指标"""
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_probabilities = []
        inference_times = []
        
        with torch.no_grad():
            for data, targets in self.test_loader:
                data, targets = data.to(self.config.device), targets.to(self.config.device)
                
                # 测量推理时间
                start_time = time.time()
                outputs = self.model(data)
                end_time = time.time()
                
                inference_times.append(end_time - start_time)
                
                # 获取预测结果和概率
                probabilities = torch.softmax(outputs, dim=1)
                _, predictions = outputs.max(1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # 转换为numpy数组
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # 计算指标
        metrics = {}
        
        # 计算每个类别的指标
        from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average=None, zero_division=0
        )
        
        # 计算macro平均指标
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='macro', zero_division=0
        )
        
        # 计算mAP
        # 将标签二值化用于多类别mAP计算
        y_true_bin = label_binarize(all_targets, classes=list(range(len(self.classes))))
        mAP = average_precision_score(y_true_bin, all_probabilities, average='macro')
        
        # 计算FPS
        total_time = sum(inference_times)
        fps = len(all_targets) / total_time if total_time > 0 else 0
        
        # 存储结果
        for i, class_name in enumerate(self.classes):
            metrics[class_name] = {
                'precision': precision[i] if i < len(precision) else 0,
                'recall': recall[i] if i < len(recall) else 0,
                'f1': f1[i] if i < len(f1) else 0
            }
        
        metrics['macro'] = {
            'precision': precision_macro,
            'recall': recall_macro,
            'f1': f1_macro,
            'mAP': mAP,
            'fps': fps
        }
        
        # 计算混淆矩阵
        cm = confusion_matrix(all_targets, all_predictions)
        
        return metrics, all_probabilities, all_targets, cm
    
    def plot_pr_curve(self, probabilities, targets):
        """绘制P-R曲线"""
        # 二值化标签
        y_true_bin = label_binarize(targets, classes=list(range(len(self.classes))))
        
        plt.figure(figsize=(12, 8))
        
        for i in range(len(self.classes)):
            precision, recall, _ = precision_recall_curve(
                y_true_bin[:, i], probabilities[:, i]
            )
            ap = average_precision_score(y_true_bin[:, i], probabilities[:, i])
            
            plt.plot(recall, precision, lw=2, 
                    label=f'{self.classes[i]} (AP = {ap:.3f})')
        
        # 绘制macro平均P-R曲线
        precision_macro, recall_macro, _ = precision_recall_curve(
            y_true_bin.ravel(), probabilities.ravel()
        )
        ap_macro = average_precision_score(y_true_bin, probabilities, average='macro')
        
        plt.plot(recall_macro, precision_macro, lw=3, linestyle='--',
                color='black', label=f'Macro-average (AP = {ap_macro:.3f})')
        
        plt.xlabel('Recall', fontsize=14)
        plt.ylabel('Precision', fontsize=14)
        plt.title('Precision-Recall Curve', fontsize=16)
        plt.legend(loc='best', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        
        pr_curve_path = os.path.join(self.config.results_dir, 'pr_curve.png')
        plt.savefig(pr_curve_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return pr_curve_path
    
    def plot_confusion_matrix(self, cm):
        """绘制混淆矩阵"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.classes,
                   yticklabels=self.classes)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.title('Confusion Matrix', fontsize=16)
        
        cm_path = os.path.join(self.config.results_dir, 'confusion_matrix.png')
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm_path
    
    def plot_training_history(self, trainer):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        axes[0].plot(trainer.train_losses, label='Training Loss')
        axes[0].plot(trainer.val_losses, label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 准确率曲线
        axes[1].plot(trainer.train_accs, label='Training Accuracy')
        axes[1].plot(trainer.val_accs, label='Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        history_path = os.path.join(self.config.results_dir, 'training_history.png')
        plt.savefig(history_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return history_path
    
    def save_metrics_report(self, metrics):
        """保存评估报告"""
        report_path = os.path.join(self.config.results_dir, 'evaluation_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("模型评估报告\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            
            # 数据集信息
            f.write("数据集信息:\n")
            f.write("-" * 40 + "\n")
            f.write(f"类别总数: {len(self.classes)}\n")
            f.write("类别列表:\n")
            for i, class_name in enumerate(self.classes):
                f.write(f"  {i}: {class_name}\n")
            f.write("\n")
            
            # 各个类别的指标
            f.write("各个类别的评估指标:\n")
            f.write("-" * 40 + "\n")
            for class_name in self.classes:
                class_metrics = metrics[class_name]
                f.write(f"{class_name}:\n")
                f.write(f"  精确率 (Precision): {class_metrics['precision']:.4f}\n")
                f.write(f"  召回率 (Recall): {class_metrics['recall']:.4f}\n")
                f.write(f"  F1-Score: {class_metrics['f1']:.4f}\n\n")
            
            # Macro平均指标
            macro_metrics = metrics['macro']
            f.write("Macro平均指标:\n")
            f.write("-" * 40 + "\n")
            f.write(f"精确率 (Precision): {macro_metrics['precision']:.4f}\n")
            f.write(f"召回率 (Recall): {macro_metrics['recall']:.4f}\n")
            f.write(f"F1-Score: {macro_metrics['f1']:.4f}\n")
            f.write(f"mAP: {macro_metrics['mAP']:.4f}\n")
            f.write(f"FPS: {macro_metrics['fps']:.2f}\n")
        
        print(f"评估报告已保存到: {report_path}")
        return report_path

# ==================== 6. 推理器类 ====================
class InferenceEngine:
    def __init__(self, model_path, config):
        self.config = config
        self.model, self.classes = self.load_model(model_path)
        self.model.to(config.device)
        self.model.eval()
        
    def load_model(self, model_path):
        """加载训练好的模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件 {model_path} 不存在")
        
        checkpoint = torch.load(model_path, map_location=self.config.device)
        
        # 获取类别信息，如果没有保存则使用配置中的类别
        classes = checkpoint.get('classes', self.config.classes)
        
        # 创建模型
        input_size = checkpoint['input_size']
        model = EventClassifier(
            input_size=input_size,
            hidden_size=self.config.hidden_size,
            num_classes=len(classes)
        )
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"模型加载成功，验证准确率: {checkpoint['val_acc']:.2f}%")
        print(f"模型类别: {classes}")
        
        return model, classes
    
    def predict_single_file(self, npy_file_path):
        """预测单个.npy文件"""
        if not os.path.exists(npy_file_path):
            raise FileNotFoundError(f"文件 {npy_file_path} 不存在")
        
        # 加载数据
        data = np.load(npy_file_path)
        data = torch.FloatTensor(data)
        
        # 调整数据维度
        if len(data.shape) == 1:
            data = data.unsqueeze(0)
        
        # 添加batch维度
        data = data.unsqueeze(0).to(self.config.device)
        
        # 推理
        with torch.no_grad():
            output = self.model(data)
            probabilities = torch.softmax(output, dim=1)
            _, prediction = output.max(1)
            
            # 获取各类别概率
            probs = probabilities[0].cpu().numpy()
        
        # 返回结果
        predicted_class = self.classes[prediction.item()]
        
        result = {
            'file': npy_file_path,
            'predicted_class': predicted_class,
            'probabilities': {
                self.classes[i]: float(probs[i])
                for i in range(len(self.classes))
            },
            'confidence': float(probs.max())
        }
        
        return result
    
    def predict_batch(self, npy_files_dir):
        """批量预测目录中的.npy文件"""
        results = []
        
        # 查找所有.npy文件
        npy_files = []
        for root, dirs, files in os.walk(npy_files_dir):
            for file in files:
                if file.endswith('.npy'):
                    npy_files.append(os.path.join(root, file))
        
        print(f"找到 {len(npy_files)} 个.npy文件")
        
        # 批量预测
        for npy_file in npy_files:
            try:
                result = self.predict_single_file(npy_file)
                results.append(result)
            except Exception as e:
                print(f"处理文件 {npy_file} 时出错: {str(e)}")
        
        return results
    
    def print_prediction_results(self, results):
        """打印预测结果"""
        print("\n" + "=" * 60)
        print("预测结果")
        print("=" * 60)
        
        for result in results:
            print(f"\n文件: {os.path.basename(result['file'])}")
            print(f"预测类别: {result['predicted_class']}")
            print(f"置信度: {result['confidence']:.4f}")
            print("各类别概率:")
            for class_name, prob in result['probabilities'].items():
                print(f"  {class_name}: {prob:.4f}")

# ==================== 7. 主函数 ====================
def main():
    # 初始化配置
    config = Config()
    config.create_directories()
    
    print("=" * 60)
    print("多分类事件检测模型训练和评估系统")
    print(f"设备: {config.device}")
    print(f"检测到的类别数: {len(config.classes)}")
    print(f"类别: {config.classes}")
    print("=" * 60)
    
    # 1. 加载数据集
    print("\n1. 加载数据集...")
    try:
        dataset = Dataset(
            data_dir=config.data_dir,
            classes=config.classes,
            class_to_idx=config.class_to_idx
        )
        
        if len(dataset) == 0:
            raise ValueError("未找到任何.npy文件，请检查数据集路径")
        
        # 从第一个样本推断输入尺寸
        sample_data, _ = dataset[0]
        config.input_size = sample_data.shape
        print(f"\n输入数据尺寸: {config.input_size}")
        
    except Exception as e:
        print(f"数据集加载失败: {str(e)}")
        return
    
    # 2. 划分数据集
    print("\n2. 划分数据集...")
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    print(f"训练集: {len(train_dataset)} 个样本")
    print(f"验证集: {len(val_dataset)} 个样本")
    print(f"测试集: {len(test_dataset)} 个样本")
    
    # 3. 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )
    
    # 4. 创建模型
    print("\n3. 创建模型...")
    model = EventClassifier(
        input_size=config.input_size,
        hidden_size=config.hidden_size,
        num_classes=config.num_classes
    )
    print(f"模型参数总数: {sum(p.numel() for p in model.parameters())}")
    
    # 5. 训练模型
    print("\n4. 开始训练模型...")
    trainer = Trainer(model, config, train_loader, val_loader)
    model = trainer.train()
    
    # 6. 评估模型
    print("\n5. 评估模型...")
    evaluator = Evaluator(model, config, test_loader)
    metrics, probabilities, targets, cm = evaluator.calculate_metrics()
    
    # 打印评估结果
    print("\n评估结果:")
    print("-" * 40)
    macro_metrics = metrics['macro']
    print(f"Macro Precision: {macro_metrics['precision']:.4f}")
    print(f"Macro Recall: {macro_metrics['recall']:.4f}")
    print(f"Macro F1-Score: {macro_metrics['f1']:.4f}")
    print(f"mAP: {macro_metrics['mAP']:.4f}")
    print(f"FPS: {macro_metrics['fps']:.2f}")
    
    # 7. 绘制图表
    print("\n6. 生成可视化图表...")
    pr_curve_path = evaluator.plot_pr_curve(probabilities, targets)
    cm_path = evaluator.plot_confusion_matrix(cm)
    history_path = evaluator.plot_training_history(trainer)
    
    print(f"P-R曲线已保存: {pr_curve_path}")
    print(f"混淆矩阵已保存: {cm_path}")
    print(f"训练历史已保存: {history_path}")
    
    # 8. 保存评估报告
    report_path = evaluator.save_metrics_report(metrics)
    
    # 9. 演示推理
    print("\n7. 演示模型推理...")
    inference_engine = InferenceEngine(config.model_save_path, config)
    
    # 查找一个测试样本进行演示
    test_sample = None
    for root, dirs, files in os.walk(config.data_dir):
        for file in files:
            if file.endswith('.npy'):
                test_sample = os.path.join(root, file)
                break
        if test_sample:
            break
    
    if test_sample:
        print(f"\n演示推理 - 文件: {test_sample}")
        result = inference_engine.predict_single_file(test_sample)
        print(f"预测类别: {result['predicted_class']}")
        print(f"置信度: {result['confidence']:.4f}")
    
    print("\n" + "=" * 60)
    print("流程完成！")
    print("=" * 60)
    print(f"模型已保存: {config.model_save_path}")
    print(f"评估结果已保存到: {config.results_dir}/")
    print("\n使用保存的模型进行新数据推理:")
    print(f"""
    from your_script import InferenceEngine, Config
    
    # 初始化配置
    config = Config()
    
    # 创建推理引擎
    inference_engine = InferenceEngine('best_model.pth', config)
    
    # 预测单个文件
    result = inference_engine.predict_single_file('path/to/your/file.npy')
    print(f"预测结果: {{result}}")
    
    # 批量预测
    results = inference_engine.predict_batch('path/to/your/npy/files/')
    """)

# ==================== 8. 命令行接口 ====================
if __name__ == "__main__":
    main()