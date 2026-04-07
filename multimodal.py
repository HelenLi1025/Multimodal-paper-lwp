import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score,average_precision_score, precision_recall_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import glob
from scipy.fftpack import dct
from scipy.linalg import toeplitz
from scipy.signal import lfilter, stft
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 查看PyTorch和CUDA信息
import torch
print("="*50)
print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA 版本:", torch.version.cuda)
    print("GPU 设备数量:", torch.cuda.device_count())
    print("当前GPU设备:", torch.cuda.current_device())
    print("GPU 名称:", torch.cuda.get_device_name(0))
    print("GPU 内存:", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")
print("="*50)

# 查看CPU信息
import platform
print("操作系统:", platform.system(), platform.release())
print("处理器:", platform.processor())
print("Python版本:", platform.python_version())

# 查看内存信息
import psutil
print("内存总量:", psutil.virtual_memory().total / 1024**3, "GB")
print("可用内存:", psutil.virtual_memory().available / 1024**3, "GB")

# 1. 时序数据增强类
class TimeSeriesAugmentation:
    """时序数据增强类"""
    def __init__(self, apply_prob=0.5):
        self.apply_prob = apply_prob
        self.methods = [
            self.add_gaussian_noise,
            self.add_impulsive_noise,
        ]
    
    def add_gaussian_noise(self, signal, snr_db_range=(15, 25)):
        """添加高斯噪声"""
        snr_db = np.random.uniform(*snr_db_range)
        signal_power = np.mean(signal**2)
        noise_power = signal_power / (10**(snr_db/10))
        noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
        return signal + noise
    
    def add_impulsive_noise(self, signal, prob=0.01, amplitude=3.0):
        """添加脉冲噪声（模拟瞬时干扰）"""
        noisy_signal = signal.copy()
        mask = np.random.random(signal.shape) < prob
        noisy_signal[mask] += amplitude * np.random.randn(np.sum(mask))
        return noisy_signal
    
    def apply(self, signal, augmentation_count=2):
        """随机应用多种增强"""
        if np.random.random() > self.apply_prob:
            return signal
        
        augmented = signal.copy()
        methods = np.random.choice(self.methods, size=min(augmentation_count, len(self.methods)), replace=False)
        
        for method in methods:
            augmented = method(augmented)
        
        return augmented

# 2. 特征提取器
class FeatureExtractor:
    """特征提取器"""
    def __init__(self, Fs=1000, use_correlation=True, use_tf_features=True):
        # 信号参数
        self.Fs = Fs  # 采样率1kHz
        self.pre_emphasis = 0.97  # 预加重系数
        
        # MFCC参数
        self.win_len_mfcc = 0.5  # MFCC分帧长度500ms
        self.win_shift_mfcc = 0.25  # MFCC帧移250ms
        self.n_mfcc = 13  # 静态MFCC维度
        self.n_mel = 26  # Mel滤波器数量
        self.g = 20  # 改进Mel转换公式的缩放因子
        
        # LPCC参数
        self.win_len_lpcc = 1.0  # LPCC分帧长度1000ms
        self.win_shift_lpcc = 0.5  # LPCC帧移500ms
        self.lpc_order = 13  # LPC阶数
        self.n_lpcc = 13  # 静态LPCC维度
        
        # 动态特征参数
        self.q = 1  # 帧偏移范围
        
        # 新增功能开关
        self.use_correlation = use_correlation  # 是否使用通道相关性
        self.use_tf_features = use_tf_features  # 是否使用时频特征
        
        # 预计算的互信息权重
        self.mi_weights = None
        
        # 时序增强器
        self.augmenter = TimeSeriesAugmentation(apply_prob=0.5)
    
    def preprocess_signal(self, signal, win_len, win_shift, augment=False):
        """信号预处理：预加重→分帧→加窗"""
        # 时序增强
        if augment:
            signal = self.augmenter.apply(signal)
        
        # （1）预加重
        pre_emphasized = lfilter([1, -self.pre_emphasis], [1], signal)
        
        # （2）分帧
        win_len_samples = int(win_len * self.Fs)  # 帧长（采样点）
        win_shift_samples = int(win_shift * self.Fs)  # 帧移（采样点）
        n_frames = int(np.ceil((len(pre_emphasized) - win_len_samples) / win_shift_samples)) + 1
        
        # 补零（确保最后一帧长度一致）
        pad_len = n_frames * win_shift_samples + win_len_samples - len(pre_emphasized)
        pre_emphasized = np.pad(pre_emphasized, (0, pad_len), mode='constant')
        
        # 生成帧索引并分帧
        frame_indices = np.tile(np.arange(win_len_samples), (n_frames, 1)) + \
                        np.tile(np.arange(n_frames) * win_shift_samples, (win_len_samples, 1)).T
        framed_signals = pre_emphasized[frame_indices]
        
        # （3）加窗（汉明窗）
        n = np.arange(win_len_samples)
        win = 0.54 - 0.46 * np.cos(2 * np.pi * n / (win_len_samples - 1))
        framed_signals = framed_signals * win
        
        return framed_signals
    
    def extract_improved_mfcc(self, signal, augment=False):
        """提取改进MFCC（静态+动态）"""
        # （1）预处理：分帧+加窗
        framed = self.preprocess_signal(signal, self.win_len_mfcc, self.win_shift_mfcc, augment)
        win_len_samples = int(self.win_len_mfcc * self.Fs)
        n_frames = framed.shape[0]
        
        # 如果帧数不足，返回零特征
        if n_frames < 1:
            return np.zeros(self.n_mfcc), np.zeros(self.n_mfcc)
        
        # （2）FFT与能量谱
        fft = np.fft.rfft(framed, n=win_len_samples)  # 实值FFT
        power_spectrum = np.abs(fft) ** 2  # 能量谱
        
        # （3）改进Mel滤波+对数运算
        mel_filters = self.mel_filter_bank(win_len_samples)
        mel_energy = np.dot(power_spectrum, mel_filters.T)  # Mel滤波
        log_mel_energy = np.log10(mel_energy + 1e-10)  # 加小值避免log(0)
        
        # （4）DCT提取静态MFCC
        mfcc_static_frames = dct(log_mel_energy, type=2, axis=1, norm='ortho')[:, :self.n_mfcc]
        mfcc_static = np.mean(mfcc_static_frames, axis=0)
        
        # （5）动态MFCC计算
        mfcc_static_padded = np.pad(mfcc_static_frames, ((self.q, self.q), (0, 0)), mode='edge')
        mfcc_dynamic_frames = np.zeros_like(mfcc_static_frames)
        denom = np.sqrt(np.sum(np.arange(-self.q, self.q+1) ** 2))  # 分母：√(sum(d²))
        
        for i in range(n_frames):
            padded_idx = i + self.q
            for d in range(-self.q, self.q+1):
                mfcc_dynamic_frames[i] += d * mfcc_static_padded[padded_idx + d]
            mfcc_dynamic_frames[i] /= denom
        
        mfcc_dynamic = np.mean(mfcc_dynamic_frames, axis=0)
        
        return mfcc_static, mfcc_dynamic
    
    def extract_lpcc(self, signal, augment=False):
        """提取LPCC（静态+动态）"""
        # （1）预处理：分帧+加窗
        framed = self.preprocess_signal(signal, self.win_len_lpcc, self.win_shift_lpcc, augment)
        n_frames = framed.shape[0]
        
        # 如果帧数不足，返回零特征
        if n_frames < 1:
            return np.zeros(self.n_lpcc), np.zeros(self.n_lpcc)
        
        # （2）计算LPC系数
        def lpc_coeff(frame, order):
            n = len(frame)
            r = np.correlate(frame, frame, mode='full')[n-1:n+order]
            toeplitz_r = toeplitz(r[:-1])
            try:
                a = np.linalg.solve(toeplitz_r, r[1:])
            except np.linalg.LinAlgError:
                a = np.zeros(order)
            return a
        
        lpc_frames = np.array([lpc_coeff(frame, self.lpc_order) for frame in framed])
        
        # （3）递归计算LPCC
        def lpc_to_lpcc(lpc, order):
            lpcc = np.zeros(order)
            if order > 0 and len(lpc) > 0:
                lpcc[0] = -lpc[0] if len(lpc) > 0 else 0
                for n in range(2, order+1):
                    if n-1 < len(lpc):
                        sum_term = 0
                        for t in range(1, n):
                            if t-1 < len(lpc) and n-t-1 < len(lpcc):
                                sum_term += (t / n) * lpc[t-1] * lpcc[n-t-1]
                        lpcc[n-1] = -lpc[n-1] - sum_term
            return lpcc
        
        lpcc_static_frames = np.array([lpc_to_lpcc(lpc, self.lpc_order) for lpc in lpc_frames])
        lpcc_static = np.mean(lpcc_static_frames, axis=0)
        
        # （4）动态LPCC计算
        lpcc_static_padded = np.pad(lpcc_static_frames, ((self.q, self.q), (0, 0)), mode='edge')
        lpcc_dynamic_frames = np.zeros_like(lpcc_static_frames)
        denom = np.sqrt(np.sum(np.arange(-self.q, self.q+1) ** 2))
        
        for i in range(n_frames):
            padded_idx = i + self.q
            for d in range(-self.q, self.q+1):
                lpcc_dynamic_frames[i] += d * lpcc_static_padded[padded_idx + d]
            lpcc_dynamic_frames[i] /= denom
        
        lpcc_dynamic = np.mean(lpcc_dynamic_frames, axis=0)
        
        return lpcc_static, lpcc_dynamic
    
    def extract_spectral_features(self, signal):
        """提取额外的频域特征"""
        spectrum = np.abs(np.fft.rfft(signal))
        freq = np.fft.rfftfreq(len(signal), 1/self.Fs)
        
        # 防止除零
        if np.sum(spectrum) == 0:
            spectrum = spectrum + 1e-10
        
        # 1. 谱质心
        spectral_centroid = np.sum(freq * spectrum) / np.sum(spectrum)
        
        # 2. 谱带宽
        spectral_bandwidth = np.sqrt(
            np.sum((freq - spectral_centroid)**2 * spectrum) / np.sum(spectrum)
        )
        
        # 3. 谱滚降点 (85%能量)
        total_energy = np.sum(spectrum)
        cumulative_energy = np.cumsum(spectrum)
        rolloff_idx = np.where(cumulative_energy >= 0.85*total_energy)[0]
        spectral_rolloff = freq[rolloff_idx[0]] if len(rolloff_idx) > 0 else freq[-1]
        
        # 4. 零交叉率
        zero_crossing_rate = np.sum(np.diff(np.signbit(signal)) != 0) / len(signal)
        
        # 5. 谱平坦度
        spectral_flatness = np.exp(np.mean(np.log(spectrum + 1e-10))) / np.mean(spectrum)
        
        # 6. 谱斜率
        spectral_slope = np.polyfit(freq, spectrum, 1)[0]
        
        return np.array([
            spectral_centroid, spectral_bandwidth, spectral_rolloff,
            zero_crossing_rate, spectral_flatness, spectral_slope
        ])
    
    def extract_time_frequency_features(self, signal):
        """提取时频联合特征"""
        try:
            # 短时傅里叶变换
            nperseg = min(256, len(signal) // 4)  # 自适应窗口大小
            noverlap = nperseg // 2
            
            if len(signal) < nperseg:
                # 如果信号太短，填充
                signal = np.pad(signal, (0, nperseg - len(signal)), mode='edge')
            
            f, t, Zxx = stft(signal, self.Fs, nperseg=nperseg, noverlap=noverlap, 
                            boundary='zeros', padded=True)
            
            # 时频矩阵统计特征
            tf_energy = np.abs(Zxx)**2
            
            features = []
            
            # 1. 时频能量统计
            features.append(np.mean(tf_energy, axis=1))  # 每个频带的平均能量
            features.append(np.std(tf_energy, axis=1))   # 每个频带的能量标准差
            
            # 2. 时频矩阵的奇异值特征
            if tf_energy.shape[0] > 1 and tf_energy.shape[1] > 1:
                try:
                    U, s, Vh = np.linalg.svd(tf_energy, full_matrices=False)
                    features.append(s[:min(10, len(s))])  # 前10个奇异值
                except:
                    features.append(np.zeros(10))
            else:
                features.append(np.zeros(10))
            
            # 3. 时频矩阵的熵特征
            tf_normalized = tf_energy / (np.sum(tf_energy) + 1e-10)
            spectral_entropy = -np.sum(tf_normalized * np.log(tf_normalized + 1e-10))
            features.append([spectral_entropy])
            
            # 4. 时频相关性
            tf_corr = np.corrcoef(tf_energy)
            features.append([np.mean(tf_corr), np.std(tf_corr)])
            
            return np.concatenate(features)
        except Exception as e:
            print(f"时频特征提取失败: {e}")
            # 返回零特征
            return np.zeros(100)  # 保守估计的维度
    
    def analyze_channel_correlation(self, multi_channel_data):
        """分析多通道数据相关性"""
        if len(multi_channel_data.shape) < 2:
            # 单通道数据，返回空特征
            return np.array([])
        
        n_channels = min(multi_channel_data.shape[0], 50)  # 限制通道数
        
        correlation_features = []
        
        # 计算通道间相关性矩阵
        corr_matrix = np.zeros((n_channels, n_channels))
        for i in range(n_channels):
            for j in range(n_channels):
                if i == j:
                    corr_matrix[i, j] = 1.0
                else:
                    try:
                        corr, _ = pearsonr(multi_channel_data[i], multi_channel_data[j])
                        corr_matrix[i, j] = corr
                    except:
                        corr_matrix[i, j] = 0
        
        # 提取相关性特征
        # 1. 平均相关性
        mean_corr = np.mean(corr_matrix, axis=1)
        correlation_features.append(mean_corr)
        
        # 2. 最大相关性
        np.fill_diagonal(corr_matrix, -np.inf)  # 忽略自相关
        max_corr = np.max(corr_matrix, axis=1)
        correlation_features.append(max_corr)
        
        # 3. 最小相关性
        min_corr = np.min(corr_matrix, axis=1)
        correlation_features.append(min_corr)
        
        # 4. 相关性矩阵的特征值
        try:
            eigvals = np.linalg.eigvals(corr_matrix)
            correlation_features.append(np.real(eigvals[:5]))  # 前5个特征值
        except:
            correlation_features.append(np.zeros(5))
        
        return np.concatenate(correlation_features)
    
    def extract_enhanced_msd_mfcf(self, signal, augment=False):
        """提取增强的MSD-MFCF特征"""
        # 基础特征
        mfcc_s, mfcc_d = self.extract_improved_mfcc(signal, augment)
        lpcc_s, lpcc_d = self.extract_lpcc(signal, augment)
        
        # 初始化特征列表
        all_features = []
        
        # 1. 基础MSD-MFCF特征
        base_features = np.concatenate([mfcc_s, mfcc_d, lpcc_s, lpcc_d])
        all_features.append(base_features)
        
        # 2. 谱特征
        if self.use_tf_features:
            spectral_features = self.extract_spectral_features(signal)
            all_features.append(spectral_features)
            
            # 3. 时频特征
            time_freq_features = self.extract_time_frequency_features(signal)
            all_features.append(time_freq_features)
        
        # 拼接所有特征
        enhanced_features = np.concatenate(all_features)
        
        # 特征标准化（防止不同特征尺度差异）
        enhanced_features = (enhanced_features - np.mean(enhanced_features)) / (np.std(enhanced_features) + 1e-10)
        
        return enhanced_features
    
    def mel_filter_bank(self, win_len_samples):
        """生成改进Mel滤波器组"""
        def linear_to_mel_improved(f, g, Fs):
            return (2595 / (g / 2)) * np.log10(1 + (g * f) / 700 * (1000 / Fs))
        
        def mel_to_linear_improved(mel, g, Fs):
            return (700 / g) * ((10 ** (mel * (g / 2) / 2595)) - 1) * (Fs / 1000)
        
        f_min = 0
        f_max = self.Fs // 2
        mel_min = linear_to_mel_improved(f_min, self.g, self.Fs)
        mel_max = linear_to_mel_improved(f_max, self.g, self.Fs)
        mel_centers = np.linspace(mel_min, mel_max, self.n_mel + 2)
        linear_centers = mel_to_linear_improved(mel_centers, self.g, self.Fs)
        
        fft_bins = np.floor((win_len_samples // 2 + 1) * linear_centers / self.Fs).astype(int)
        
        mel_filters = np.zeros((self.n_mel, win_len_samples // 2 + 1))
        for m in range(self.n_mel):
            left_bin = fft_bins[m]
            center_bin = fft_bins[m + 1]
            right_bin = fft_bins[m + 2]
            if center_bin - left_bin > 0:
                mel_filters[m, left_bin:center_bin] = np.linspace(0, 1, center_bin - left_bin)
            if right_bin - center_bin > 0:
                mel_filters[m, center_bin:right_bin] = np.linspace(1, 0, right_bin - center_bin)
        
        return mel_filters
    
    def compute_mutual_info(self, all_features, all_labels):
        """计算特征与标签的互信息权重"""
        mi = mutual_info_classif(all_features, all_labels, random_state=42)
        mi_normalized = mi / (np.max(mi) + 1e-10)
        return mi_normalized

# 3. 多模态数据集 - 修改版，处理同一文件夹下的npy和png文件
class MultiModalDataset(Dataset):
    """增强的多模态数据加载器 - 支持同一文件夹下的npy和png文件"""
    def __init__(self, root_dirs, save_dir, transform=None, mode='train', 
                 feature_extractor=None, compute_weights=True,
                 use_augmentation=True):
        self.samples = []
        self.mode = mode
        self.use_augmentation = use_augmentation and mode == 'train'
        
        # 使用增强的特征提取器
        if feature_extractor is None:
            self.feature_extractor = FeatureExtractor(
                use_correlation=True, 
                use_tf_features=True
            )
        else:
            self.feature_extractor = feature_extractor
        
        self.compute_weights = compute_weights
        
        # 图像预处理管道
        if transform is None:
            if mode == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                    transforms.RandomRotation(10),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
        else:
            self.transform = transform
        
        # 事件类型映射字典
        self.event_mapping = {}
        self.event_names = []
        
        # 收集所有时序数据用于计算互信息权重
        all_signals = []
        all_labels = []
        
        # 遍历所有根目录
        for root_dir in root_dirs:
            if not os.path.exists(root_dir):
                print(f"警告: 目录不存在: {root_dir}")
                continue
            
            # 获取根目录下的所有子文件夹（事件类型）
            event_folders = [f for f in os.listdir(root_dir) 
                           if os.path.isdir(os.path.join(root_dir, f))]
            
            print(f"在 {root_dir} 中找到以下事件文件夹: {event_folders}")
            
            # 为每个事件文件夹分配ID
            for event_name in event_folders:
                if event_name not in self.event_mapping:
                    event_id = len(self.event_mapping)
                    self.event_mapping[event_name] = event_id
                    self.event_names.append(event_name)
            
            # 遍历每个事件文件夹
            for event_name in event_folders:
                event_dir = os.path.join(root_dir, event_name)
                event_id = self.event_mapping[event_name]
                
                # 获取该事件文件夹下的所有npy文件和png文件
                all_files = os.listdir(event_dir)
                
                # 找出所有的npy文件
                npy_files = [f for f in all_files if f.endswith('.npy')]
                
                # 找出所有的png文件
                png_files = [f for f in all_files if f.endswith('.png')]
                
                print(f"在 {event_name} 中找到 {len(npy_files)} 个npy文件, {len(png_files)} 个png文件")
                
                # 方法1: 根据文件名前缀匹配（假设npy和png文件名相同或相似）
                # 创建文件名到png文件的映射（去除扩展名）
                png_dict = {}
                for png_file in png_files:
                    png_name_without_ext = os.path.splitext(png_file)[0]
                    png_dict[png_name_without_ext] = png_file
                
                # 匹配npy文件
                matched_count = 0
                for npy_file in npy_files:
                    npy_name_without_ext = os.path.splitext(npy_file)[0]
                    npy_path = os.path.join(event_dir, npy_file)
                    
                    # 尝试直接匹配同名文件
                    png_file = None
                    if npy_name_without_ext in png_dict:
                        png_file = png_dict[npy_name_without_ext]
                    else:
                        # 尝试其他匹配策略：查找包含相同数字标识的png文件
                        # 例如：如果npy是"data_001.npy"，查找包含"001"的png文件
                        import re
                        numbers = re.findall(r'\d+', npy_name_without_ext)
                        if numbers:
                            for png_name in png_files:
                                if numbers[-1] in png_name:
                                    png_file = png_name
                                    break
                    
                    if png_file:
                        png_path = os.path.join(event_dir, png_file)
                        
                        # 收集时序数据用于权重计算
                        if self.compute_weights:
                            try:
                                npy_data = np.load(npy_path).astype(np.float32)
                                all_signals.append(npy_data)
                                all_labels.append(event_id)
                            except Exception as e:
                                print(f"加载npy文件失败: {npy_path}, 错误: {e}")
                                pass
                        
                        self.samples.append({
                            'npy_path': npy_path,
                            'png_path': png_path,
                            'event_type': event_id,
                            'event_name': event_name,
                            'npy_filename': npy_file,
                            'png_filename': png_file
                        })
                        matched_count += 1
                    else:
                        print(f"警告: npy文件 {npy_file} 没有对应的png文件")
                
                # 方法2: 如果文件名匹配失败，使用索引匹配（假设文件数量相等且顺序对应）
                if matched_count == 0 and len(npy_files) == len(png_files) and len(npy_files) > 0:
                    print(f"在 {event_name} 中使用索引匹配方法")
                    sorted_npy = sorted(npy_files)
                    sorted_png = sorted(png_files)
                    
                    for i in range(len(sorted_npy)):
                        npy_path = os.path.join(event_dir, sorted_npy[i])
                        png_path = os.path.join(event_dir, sorted_png[i])
                        
                        # 收集时序数据用于权重计算
                        if self.compute_weights:
                            try:
                                npy_data = np.load(npy_path).astype(np.float32)
                                all_signals.append(npy_data)
                                all_labels.append(event_id)
                            except Exception as e:
                                print(f"加载npy文件失败: {npy_path}, 错误: {e}")
                                pass
                        
                        self.samples.append({
                            'npy_path': npy_path,
                            'png_path': png_path,
                            'event_type': event_id,
                            'event_name': event_name,
                            'npy_filename': sorted_npy[i],
                            'png_filename': sorted_png[i]
                        })
                        matched_count += 1
                
                # 方法3: 如果还是没匹配到，列出前几个文件供用户参考
                if matched_count == 0:
                    print(f"警告: 在 {event_name} 中无法匹配npy和png文件")
                    if npy_files:
                        print(f"  npy文件示例: {npy_files[:3]}")
                    if png_files:
                        print(f"  png文件示例: {png_files[:3]}")
        
        # 如果没有任何事件文件夹，尝试直接处理根目录下的文件
        if len(self.event_mapping) == 0:
            print("未找到事件文件夹，尝试直接处理根目录下的文件...")
            for root_dir in root_dirs:
                if not os.path.exists(root_dir):
                    continue
                
                # 获取所有npy和png文件
                all_files = os.listdir(root_dir)
                npy_files = [f for f in all_files if f.endswith('.npy')]
                png_files = [f for f in all_files if f.endswith('.png')]
                
                # 创建一个默认的事件类型
                default_event = "未知事件"
                self.event_mapping[default_event] = 0
                self.event_names.append(default_event)
                
                # 尝试匹配文件
                png_dict = {}
                for png_file in png_files:
                    png_name_without_ext = os.path.splitext(png_file)[0]
                    png_dict[png_name_without_ext] = png_file
                
                for npy_file in npy_files:
                    npy_name_without_ext = os.path.splitext(npy_file)[0]
                    npy_path = os.path.join(root_dir, npy_file)
                    
                    if npy_name_without_ext in png_dict:
                        png_path = os.path.join(root_dir, png_dict[npy_name_without_ext])
                        
                        if self.compute_weights:
                            try:
                                npy_data = np.load(npy_path).astype(np.float32)
                                all_signals.append(npy_data)
                                all_labels.append(0)
                            except:
                                pass
                        
                        self.samples.append({
                            'npy_path': npy_path,
                            'png_path': png_path,
                            'event_type': 0,
                            'event_name': default_event,
                            'npy_filename': npy_file,
                            'png_filename': png_dict[npy_name_without_ext]
                        })
        
        # 计算互信息权重
        if self.mode == 'train' and self.compute_weights and len(all_signals) > 0:
            print("计算增强特征的互信息权重...")
            all_raw_features = []
            
            # 分批处理以避免内存问题
            batch_size = 100
            for i in range(0, len(all_signals), batch_size):
                batch_signals = all_signals[i:i+batch_size]
                batch_features = []
                for signal in batch_signals:
                    # 提取增强特征
                    features = self.feature_extractor.extract_enhanced_msd_mfcf(signal)
                    batch_features.append(features)
                all_raw_features.extend(batch_features)
            
            all_raw_features = np.array(all_raw_features)
            all_labels = np.array(all_labels)
            
            if len(all_raw_features) > 0 and len(all_labels) > 0:
                self.feature_extractor.mi_weights = self.feature_extractor.compute_mutual_info(
                    all_raw_features, all_labels
                )
                print(f"互信息权重计算完成，保存权重...")
                weight_path = os.path.join(save_dir, 'weights.npy')
                np.save(weight_path, self.feature_extractor.mi_weights)
                print(f"权重已保存到: {weight_path}")
        
        print(f"事件类型映射: {self.event_mapping}")
        print(f"总共加载了 {len(self.samples)} 个{mode}样本")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        try:
            # 加载时序数据
            npy_data = np.load(sample['npy_path']).astype(np.float32)
            
            # 判断是否为多通道数据
            is_multi_channel = len(npy_data.shape) > 1
            
            if is_multi_channel:
                # 多通道数据：提取主要通道的特征 + 通道相关性
                n_channels = min(npy_data.shape[0], 10)  # 限制通道数
                channel_features = []
                
                for i in range(n_channels):
                    # 提取每个通道的增强特征（训练时应用增强）
                    features = self.feature_extractor.extract_enhanced_msd_mfcf(
                        npy_data[i], 
                        augment=self.use_augmentation
                    )
                    channel_features.append(features)
                
                # 通道平均特征
                npy_features = np.mean(channel_features, axis=0)
                
                # 提取通道相关性特征
                correlation_features = self.feature_extractor.analyze_channel_correlation(
                    npy_data[:n_channels]
                )
                
                # 合并特征
                if len(correlation_features) > 0:
                    npy_features = np.concatenate([npy_features, correlation_features])
            else:
                # 单通道数据：直接提取增强特征
                npy_features = self.feature_extractor.extract_enhanced_msd_mfcf(
                    npy_data,
                    augment=self.use_augmentation
                )
            
            # 加载图像数据
            png_image = Image.open(sample['png_path']).convert('RGB')
            
            # 应用图像变换
            if self.transform:
                png_image = self.transform(png_image)
            
            return {
                'npy_data': torch.FloatTensor(npy_features),
                'png_image': png_image,
                'event_type': sample['event_type'],
                'has_anomaly': 1 if sample['event_type'] != 0 else 0,
                'file_path': sample['png_path'],
                'event_name': sample['event_name']
            }
        except Exception as e:
            print(f"错误: 加载样本失败: {sample.get('npy_path', 'unknown')}, 错误: {e}")
            # 返回下一个样本
            return self.__getitem__((idx + 1) % len(self.samples))

# 4. 注意力机制模块
class MultiModalAttentionFusion(nn.Module):
    """多模态注意力融合模块"""
    def __init__(self, image_dim=512, temporal_dim=512, hidden_dim=512):
        super().__init__()
        
        # 特征投影层
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # 模态内自注意力
        self.image_self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )
        
        self.temporal_self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )
        
        # 模态间交叉注意力
        self.cross_attention_image = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )
        
        self.cross_attention_temporal = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )
        
        # 门控融合
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
        # 残差连接
        self.image_residual = nn.Linear(image_dim, hidden_dim)
        self.temporal_residual = nn.Linear(temporal_dim, hidden_dim)
    
    def forward(self, image_features, temporal_features):
        # 特征投影
        img_proj = self.image_proj(image_features)
        temp_proj = self.temporal_proj(temporal_features)
        
        # 添加序列维度（batch, seq_len=1, hidden_dim）
        img_proj_seq = img_proj.unsqueeze(1)
        temp_proj_seq = temp_proj.unsqueeze(1)
        
        # 模态内自注意力
        img_self_att, _ = self.image_self_attention(img_proj_seq, img_proj_seq, img_proj_seq)
        temp_self_att, _ = self.temporal_self_attention(temp_proj_seq, temp_proj_seq, temp_proj_seq)
        
        # 模态间交叉注意力
        img_cross_att, _ = self.cross_attention_image(img_self_att, temp_self_att, temp_self_att)
        temp_cross_att, _ = self.cross_attention_temporal(temp_self_att, img_self_att, img_self_att)
        
        # 移除序列维度
        img_cross_att = img_cross_att.squeeze(1)
        temp_cross_att = temp_cross_att.squeeze(1)
        
        # 残差连接
        img_residual = self.image_residual(image_features)
        temp_residual = self.temporal_residual(temporal_features)
        
        img_fused = img_cross_att + img_residual
        temp_fused = temp_cross_att + temp_residual
        
        # 门控融合
        combined = torch.cat([img_fused, temp_fused], dim=-1)
        gate_weights = self.gate(combined)
        
        # 加权融合
        fused_features = gate_weights * img_fused + (1 - gate_weights) * temp_fused
        
        # 最终融合特征
        final_combined = torch.cat([img_fused, temp_fused], dim=-1)
        output_features = self.output_proj(final_combined)
        
        return output_features

# 5. 多模态异常检测模型
class MultiModalAnomalyDetector(nn.Module):
    """增强的多模态异常检测模型"""
    def __init__(self, temporal_feature_dim=200, num_classes=3, hidden_dim=512):
        super().__init__()
        
        # 图像特征提取分支
        self.cnn_backbone = models.resnet50(pretrained=True)
        self.cnn_backbone.fc = nn.Identity()
        self.image_proj = nn.Sequential(
            nn.Linear(2048, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
        # 时序特征提取分支 - 适应增强特征维度
        self.temporal_encoder = nn.Sequential(
            nn.Linear(temporal_feature_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, hidden_dim)
        )
        
        # 注意力融合模块
        self.attention_fusion = MultiModalAttentionFusion(
            image_dim=hidden_dim,
            temporal_dim=hidden_dim,
            hidden_dim=hidden_dim
        )
        
        # 异常检测头
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )
        
        # 事件分类头
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        # 特征重要性权重
        self.feature_weights = nn.Parameter(torch.ones(temporal_feature_dim))
        
    def forward(self, npy_data, png_image):
        # 图像特征提取
        image_features = self.cnn_backbone(png_image)
        image_features = self.image_proj(image_features)
        
        # 时序特征提取（应用特征权重）
        weighted_npy_data = npy_data * self.feature_weights.unsqueeze(0)
        temporal_features = self.temporal_encoder(weighted_npy_data)
        
        # 注意力融合
        fused_features = self.attention_fusion(image_features, temporal_features)
        
        # 双任务输出
        anomaly_pred = self.anomaly_head(fused_features)
        event_pred = self.classification_head(fused_features)
        
        return anomaly_pred, event_pred

# 6. 模型训练类
class Trainer:
    """增强的模型训练器"""
    def __init__(self, model, train_loader, val_loader=None, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Focal Loss（解决样本不均衡）
        class FocalLoss(nn.Module):
            def __init__(self, alpha=0.25, gamma=2.0):
                super().__init__()
                self.alpha = alpha
                self.gamma = gamma
            
            def forward(self, inputs, targets):
                ce_loss = F.cross_entropy(inputs, targets, reduction='none')
                pt = torch.exp(-ce_loss)
                focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
                return focal_loss.mean()
        
        # 异常检测使用Focal Loss，事件分类使用标准交叉熵
        self.criterion_anomaly = FocalLoss(alpha=0.25, gamma=2.0)
        self.criterion_event = nn.CrossEntropyLoss()
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=1e-4,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        # 训练历史记录
        self.train_history = {
            'loss': [],
            'anomaly_loss': [],
            'event_loss': [],
            'anomaly_acc': [],
            'event_acc': [],
            'val_loss': [],
            'val_anomaly_acc': [],
            'val_event_acc': [],
            'lr': [],
            'time_elapsed': [],
            'gradient_norms': []
        }
        
        self.start_time = datetime.now()
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        anomaly_correct = 0
        event_correct = 0
        total_samples = 0
        batch_losses = []
        gradient_norms = []
        anomaly_losses = []
        event_losses = []
        
        for batch_idx, batch in enumerate(self.train_loader):
            try:
                # 数据转移到设备
                npy_data = batch['npy_data'].to(self.device)
                png_image = batch['png_image'].to(self.device)
                
                # 确保标签是LongTensor
                has_anomaly = torch.tensor(batch['has_anomaly'], dtype=torch.long).to(self.device)
                event_type = torch.tensor(batch['event_type'], dtype=torch.long).to(self.device)
                
                # 检查输入维度
                if npy_data.dim() == 1:
                    npy_data = npy_data.unsqueeze(0)
                
                # 前向传播
                self.optimizer.zero_grad()
                anomaly_pred, event_pred = self.model(npy_data, png_image)
                
                # 计算损失
                batch_size = has_anomaly.size(0)
                if anomaly_pred.size(0) != batch_size:
                    continue
                    
                loss_anomaly = self.criterion_anomaly(anomaly_pred, has_anomaly)
                loss_event = self.criterion_event(event_pred, event_type)
                anomaly_losses.append(loss_anomaly.item())
                event_losses.append(loss_event.item())
                
                # 动态加权
                anomaly_weight = 1.0 + 0.5 * np.sin(epoch * np.pi / 10)  # 周期性调整权重
                event_weight = 1.0
                total_batch_loss = anomaly_weight * loss_anomaly + event_weight * loss_event
                
                # 反向传播
                total_batch_loss.backward()
                
                # 计算梯度范数
                total_norm = 0
                for p in self.model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                gradient_norms.append(total_norm)
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                self.optimizer.step()
                
                # 统计信息
                batch_losses.append(total_batch_loss.item())
                total_loss += total_batch_loss.item()
                anomaly_pred_class = anomaly_pred.argmax(dim=1)
                event_pred_class = event_pred.argmax(dim=1)
                anomaly_correct += (anomaly_pred_class == has_anomaly).sum().item()
                event_correct += (event_pred_class == event_type).sum().item()
                total_samples += has_anomaly.size(0)
                
            except Exception as e:
                print(f"训练batch {batch_idx} 失败: {e}")
                continue
        
        # 计算epoch指标
        if total_samples > 0:
            epoch_loss = total_loss / len(self.train_loader)
            epoch_anomaly_acc = anomaly_correct / total_samples
            epoch_event_acc = event_correct / total_samples
        else:
            epoch_loss, epoch_anomaly_acc, epoch_event_acc = 0, 0, 0
        
        # 记录学习率
        current_lr = self.optimizer.param_groups[0]['lr']
        self.train_history['lr'].append(current_lr)
        
        # 记录时间
        time_elapsed = (datetime.now() - self.start_time).total_seconds()
        self.train_history['time_elapsed'].append(time_elapsed)
        
        # 记录梯度范数
        if gradient_norms:
            self.train_history['gradient_norms'].append(np.mean(gradient_norms))
        
        # 记录损失
        if anomaly_losses:
            self.train_history['anomaly_loss'].append(np.mean(anomaly_losses))
        if event_losses:
            self.train_history['event_loss'].append(np.mean(event_losses))
        
        # 更新学习率
        self.scheduler.step()
        
        # 记录历史
        self.train_history['loss'].append(epoch_loss)
        self.train_history['anomaly_acc'].append(epoch_anomaly_acc)
        self.train_history['event_acc'].append(epoch_event_acc)
        
        return epoch_loss, epoch_anomaly_acc, epoch_event_acc
    
    def validate(self):
        """验证模型"""
        if self.val_loader is None:
            return None, None, None
            
        self.model.eval()
        total_loss = 0
        anomaly_correct = 0
        event_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                try:
                    # 数据转移到设备
                    npy_data = batch['npy_data'].to(self.device)
                    png_image = batch['png_image'].to(self.device)
                    
                    has_anomaly = torch.tensor(batch['has_anomaly'], dtype=torch.long).to(self.device)
                    event_type = torch.tensor(batch['event_type'], dtype=torch.long).to(self.device)
                    
                    if has_anomaly.numel() == 0 or event_type.numel() == 0:
                        continue
                    
                    if npy_data.dim() == 1:
                        npy_data = npy_data.unsqueeze(0)
                    
                    anomaly_pred, event_pred = self.model(npy_data, png_image)
                    
                    batch_size = has_anomaly.size(0)
                    if anomaly_pred.size(0) != batch_size:
                        continue
                    
                    loss_anomaly = self.criterion_anomaly(anomaly_pred, has_anomaly)
                    loss_event = self.criterion_event(event_pred, event_type)
                    total_batch_loss = loss_anomaly + loss_event
                    
                    total_loss += total_batch_loss.item()
                    anomaly_pred_class = anomaly_pred.argmax(dim=1)
                    event_pred_class = event_pred.argmax(dim=1)
                    anomaly_correct += (anomaly_pred_class == has_anomaly).sum().item()
                    event_correct += (event_pred_class == event_type).sum().item()
                    total_samples += has_anomaly.size(0)
                    
                except Exception as e:
                    print(f"验证集batch {batch_idx} 处理失败: {e}")
                    continue
        
        if total_samples > 0:
            val_loss = total_loss / max(len(self.val_loader), 1)
            val_anomaly_acc = anomaly_correct / total_samples
            val_event_acc = event_correct / total_samples
        else:
            val_loss, val_anomaly_acc, val_event_acc = 0, 0, 0
        
        self.train_history['val_loss'].append(val_loss)
        self.train_history['val_anomaly_acc'].append(val_anomaly_acc)
        self.train_history['val_event_acc'].append(val_event_acc)
        
        return val_loss, val_anomaly_acc, val_event_acc

'''
# 7. 模型评估类
class ModelEvaluator:
    """模型评估器"""
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
    
    def evaluate(self, data_loader):
        """全面评估模型性能"""
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                try:
                    npy_data = batch['npy_data'].to(self.device)
                    png_image = batch['png_image'].to(self.device)
                    has_anomaly = batch['has_anomaly'].cpu().numpy()
                    event_type = batch['event_type'].cpu().numpy()
                    
                    anomaly_pred, event_pred = self.model(npy_data, png_image)
                    anomaly_pred_class = anomaly_pred.argmax(dim=1).cpu().numpy()
                    event_pred_class = event_pred.argmax(dim=1).cpu().numpy()
                    
                    for i in range(len(anomaly_pred_class)):
                        all_predictions.append({
                            'anomaly_pred': anomaly_pred_class[i],
                            'event_pred': event_pred_class[i],
                            'anomaly_prob': torch.softmax(anomaly_pred, dim=1)[i].cpu().numpy(),
                            'event_prob': torch.softmax(event_pred, dim=1)[i].cpu().numpy()
                        })
                        all_targets.append({
                            'has_anomaly': has_anomaly[i],
                            'event_type': event_type[i]
                        })
                        
                except Exception as e:
                    print(f"评估batch {batch_idx} 失败: {e}")
                    continue
        
        return self._calculate_metrics(all_predictions, all_targets)
    
    def _calculate_metrics(self, predictions, targets):
        """计算评估指标"""
        if not predictions or not targets:
            print("警告: 没有有效的预测结果")
            return {
                'anomaly_detection': {'accuracy': 0, 'classification_report': {}, 'confusion_matrix': np.array([[0, 0], [0, 0]])},
                'event_classification': {'accuracy': 0, 'classification_report': {}, 'confusion_matrix': np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])}
            }
        
        anomaly_pred = [p['anomaly_pred'] for p in predictions]
        event_pred = [p['event_pred'] for p in predictions]
        anomaly_true = [t['has_anomaly'] for t in targets]
        event_true = [t['event_type'] for t in targets]
        
        # 获取唯一的事件类型数量
        unique_events = sorted(set(event_true + event_pred))
        num_events = len(unique_events)
        
        # 创建事件名称映射
        event_names = [f'类别{i}' for i in unique_events]
        
        metrics = {
            'anomaly_detection': {
                'accuracy': accuracy_score(anomaly_true, anomaly_pred),
                'classification_report': classification_report(anomaly_true, anomaly_pred, 
                                                              target_names=['正常', '异常'], output_dict=True),
                'confusion_matrix': confusion_matrix(anomaly_true, anomaly_pred)
            },
            'event_classification': {
                'accuracy': accuracy_score(event_true, event_pred),
                'classification_report': classification_report(event_true, event_pred,
                                                              target_names=event_names, output_dict=True),
                'confusion_matrix': confusion_matrix(event_true, event_pred, labels=unique_events)
            }
        }
        
        return metrics
'''

class ComprehensiveEvaluator:
    """全面的模型评估器 - 支持准确率、召回率、mAP、F1-score、FPS评估和P-R曲线"""
    
    def __init__(self, model, device='cuda', save_dir='results/evaluation'):
        self.model = model
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.model.eval()
        
    def calculate_metrics(self, y_true, y_pred, y_scores=None):
        """计算各种评估指标"""
        from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
        
        # 转换为numpy数组
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # 计算基础指标
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # 计算mAP (mean Average Precision)
        if y_scores is not None:
            y_scores = np.array(y_scores)
            n_classes = y_scores.shape[1] if len(y_scores.shape) > 1 else 2
            
            if n_classes > 2:
                # 多分类情况
                ap_scores = []
                for i in range(n_classes):
                    try:
                        y_true_binary = (y_true == i).astype(int)
                        ap = average_precision_score(y_true_binary, y_scores[:, i])
                        ap_scores.append(ap)
                    except:
                        ap_scores.append(0)
                mAP = np.mean(ap_scores)
            else:
                # 二分类情况
                try:
                    mAP = average_precision_score(y_true, y_scores[:, 1] if len(y_scores.shape) > 1 else y_scores)
                except:
                    mAP = 0
        else:
            mAP = 0
        
        # 计算各类别的详细指标
        unique_classes = np.unique(y_true)
        per_class_metrics = {}
        
        for cls in unique_classes:
            y_true_binary = (y_true == cls).astype(int)
            y_pred_binary = (y_pred == cls).astype(int)
            
            cls_precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
            cls_recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
            cls_f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            
            per_class_metrics[f'类别_{cls}'] = {
                'precision': cls_precision,
                'recall': cls_recall,
                'f1_score': cls_f1,
                'support': np.sum(y_true_binary)
            }
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'mAP': mAP,
            'per_class_metrics': per_class_metrics,
            'total_samples': len(y_true)
        }
        
        return metrics
    
    def measure_inference_speed(self, data_loader, num_iterations=100, warmup=10):
        """测量模型推理速度(FPS)"""
        import time
        
        print(f"\n测量推理速度 (FPS)...")
        print(f"  迭代次数: {num_iterations}, 预热: {warmup}")
        
        self.model.eval()
        timings = []
        
        # 预热
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= warmup:
                    break
                try:
                    npy_data = batch['npy_data'].to(self.device)
                    png_image = batch['png_image'].to(self.device)
                    _ = self.model(npy_data, png_image)
                except:
                    continue
        
        # 正式测量
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= num_iterations:
                    break
                    
                npy_data = batch['npy_data'].to(self.device)
                png_image = batch['png_image'].to(self.device)
                
                # 同步以确保准确计时
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                
                start_time = time.time()
                _ = self.model(npy_data, png_image)
                
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                    
                end_time = time.time()
                timings.append(end_time - start_time)
        
        # 计算统计信息
        timings = np.array(timings) * 1000  # 转换为毫秒
        avg_time = np.mean(timings)
        std_time = np.std(timings)
        fps = 1000 / avg_time if avg_time > 0 else 0
        
        speed_metrics = {
            'avg_inference_time_ms': avg_time,
            'std_inference_time_ms': std_time,
            'min_time_ms': np.min(timings),
            'max_time_ms': np.max(timings),
            'fps': fps,
            'timings_ms': timings.tolist()
        }
        
        print(f"  平均推理时间: {avg_time:.2f} ± {std_time:.2f} ms")
        print(f"  FPS: {fps:.2f} 帧/秒")
        
        return speed_metrics
    
    def plot_pr_curves(self, y_true, y_scores, class_names=None, title="P-R曲线"):
        """绘制P-R曲线"""
        from sklearn.metrics import precision_recall_curve, auc
        
        y_true = np.array(y_true)
        y_scores = np.array(y_scores)
        
        # 确定类别数量
        if len(y_scores.shape) > 1:
            n_classes = y_scores.shape[1]
        else:
            n_classes = 2
            y_scores = np.column_stack([1 - y_scores, y_scores])
        
        if class_names is None:
            class_names = [f'类别 {i}' for i in range(n_classes)]
        
        # 设置图形
        plt.figure(figsize=(12, 8))
        
        # 为每个类别绘制P-R曲线
        colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
        
        all_precision = []
        all_recall = []
        all_ap = []
        
        for i in range(n_classes):
            # 转换为二分类问题
            y_true_binary = (y_true == i).astype(int)
            y_score_binary = y_scores[:, i]
            
            # 计算precision-recall曲线
            precision, recall, thresholds = precision_recall_curve(y_true_binary, y_score_binary)
            
            # 计算AP (Average Precision)
            ap = average_precision_score(y_true_binary, y_score_binary)
            all_ap.append(ap)
            
            # 绘制曲线
            plt.plot(recall, precision, color=colors[i], lw=2,
                    label=f'{class_names[i]} (AP = {ap:.3f})')
            
            all_precision.append(precision)
            all_recall.append(recall)
        
        # 计算micro-average
        y_true_onehot = np.eye(n_classes)[y_true]
        precision_micro, recall_micro, _ = precision_recall_curve(
            y_true_onehot.ravel(), y_scores.ravel()
        )
        ap_micro = average_precision_score(y_true_onehot, y_scores, average='micro')
        
        plt.plot(recall_micro, precision_micro, color='black', lw=3, linestyle='--',
                label=f'Micro-average (AP = {ap_micro:.3f})')
        
        plt.xlabel('召回率 (Recall)', fontsize=14)
        plt.ylabel('精确率 (Precision)', fontsize=14)
        plt.title(title, fontsize=16)
        plt.legend(loc='best', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        
        # 添加平均AP信息
        mean_ap = np.mean(all_ap)
        plt.text(0.05, 0.05, f'mAP: {mean_ap:.3f}', 
                transform=plt.gca().transAxes, fontsize=14,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # 保存图片
        save_path = os.path.join(self.save_dir, f'pr_curves_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"P-R曲线已保存到: {save_path}")
        
        # 返回平均AP
        return mean_ap
    
    def evaluate_comprehensive(self, data_loader, task='anomaly', class_names=None):
        """全面评估模型性能"""
        print("\n" + "="*60)
        print("全面模型评估")
        print("="*60)
        
        all_predictions = []
        all_targets = []
        all_scores = []
        
        # 收集所有预测结果
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                try:
                    npy_data = batch['npy_data'].to(self.device)
                    png_image = batch['png_image'].to(self.device)
                    
                    if task == 'anomaly':
                        targets = batch['has_anomaly'].cpu().numpy()
                    else:  # event classification
                        targets = batch['event_type'].cpu().numpy()
                    
                    anomaly_pred, event_pred = self.model(npy_data, png_image)
                    
                    if task == 'anomaly':
                        scores = torch.softmax(anomaly_pred, dim=1).cpu().numpy()
                        preds = anomaly_pred.argmax(dim=1).cpu().numpy()
                    else:
                        scores = torch.softmax(event_pred, dim=1).cpu().numpy()
                        preds = event_pred.argmax(dim=1).cpu().numpy()
                    
                    all_predictions.extend(preds)
                    all_targets.extend(targets)
                    all_scores.extend(scores)
                    
                except Exception as e:
                    print(f"评估batch {batch_idx} 失败: {e}")
                    continue
        
        if not all_predictions:
            print("警告: 没有有效的预测结果")
            return None
        
        # 计算评估指标
        metrics = self.calculate_metrics(all_targets, all_predictions, all_scores)
        
        # 测量推理速度
        speed_metrics = self.measure_inference_speed(data_loader)
        metrics['speed'] = speed_metrics
        
        # 绘制P-R曲线
        if task == 'anomaly':
            title = f"异常检测 P-R曲线 (mAP={metrics['mAP']:.3f})"
        else:
            title = f"事件分类 P-R曲线 (mAP={metrics['mAP']:.3f})"
        
        self.plot_pr_curves(all_targets, all_scores, class_names, title)
        
        return metrics
    
    def print_evaluation_report(self, metrics, task_name="模型"):
        """打印详细的评估报告"""
        print("\n" + "="*60)
        print(f"{task_name} 评估报告")
        print("="*60)
        
        print(f"\n1. 总体指标:")
        print(f"   准确率 (Accuracy):  {metrics['accuracy']:.4f}")
        print(f"   精确率 (Precision): {metrics['precision']:.4f}")
        print(f"   召回率 (Recall):    {metrics['recall']:.4f}")
        print(f"   F1分数 (F1-Score):  {metrics['f1_score']:.4f}")
        print(f"   mAP:                {metrics['mAP']:.4f}")
        
        print(f"\n2. 推理速度:")
        print(f"   平均推理时间: {metrics['speed']['avg_inference_time_ms']:.2f} ms")
        print(f"   标准差:       {metrics['speed']['std_inference_time_ms']:.2f} ms")
        print(f"   最小时间:     {metrics['speed']['min_time_ms']:.2f} ms")
        print(f"   最大时间:     {metrics['speed']['max_time_ms']:.2f} ms")
        print(f"   FPS:          {metrics['speed']['fps']:.2f} 帧/秒")
        
        print(f"\n3. 各类别详细指标:")
        for class_name, class_metrics in metrics['per_class_metrics'].items():
            print(f"   {class_name}:")
            print(f"     精确率: {class_metrics['precision']:.4f}")
            print(f"     召回率: {class_metrics['recall']:.4f}")
            print(f"     F1分数: {class_metrics['f1_score']:.4f}")
            print(f"     样本数: {class_metrics['support']}")
        
        print(f"\n4. 评估样本总数: {metrics['total_samples']}")
        print("="*60)
    
    def save_evaluation_results(self, metrics, filename='evaluation_results.json'):
        """保存评估结果到JSON文件"""
        import json
        
        # 转换numpy类型为Python原生类型
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        metrics_serializable = convert_numpy(metrics)
        
        save_path = os.path.join(self.save_dir, filename)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_serializable, f, indent=4, ensure_ascii=False)
        
        print(f"评估结果已保存到: {save_path}")
        return save_path

# 8. 结果保存类
class ResultSaver:
    """结果保存器"""
    def __init__(self, save_dir='results'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def save_test_results(self, test_results, model_name):
        """保存测试结果 - 生成文本报告"""
        if not test_results:
            print("没有测试结果可保存")
            return

        # 生成文本摘要报告
        self._generate_summary_report(test_results, model_name)
    
    def _generate_summary_report(self, test_results, model_name):
        """生成测试结果摘要报告 - 只保存异常通道和对应事件"""
        # 收集所有异常信息
        anomaly_summary = []
        
        for result in test_results:
            if result['has_anomaly'] and result['abnormal_channels']:
                for channel_info in result['abnormal_channels']:
                    anomaly_summary.append({
                        'rainbow_plot': os.path.basename(result['file_path']),
                        'channel_id': channel_info['channel_id'],
                        'event_type': result['event_type'],
                        'anomaly_score': channel_info['anomaly_score'],
                        'confidence': result['anomaly_confidence']
                    })
        
        # 保存为文本文件
        if anomaly_summary:
            report_file = os.path.join(self.save_dir, f'{model_name}_anomaly_summary_{self.timestamp}.txt')
            
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("异常检测结果摘要报告\n")
                f.write("=" * 50 + "\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"模型名称: {model_name}\n")
                f.write(f"总异常通道数: {len(anomaly_summary)}\n")
                f.write("=" * 50 + "\n\n")
                
                # 按彩虹图分组显示
                rainbow_groups = {}
                for anomaly in anomaly_summary:
                    rainbow_file = anomaly['rainbow_plot']
                    if rainbow_file not in rainbow_groups:
                        rainbow_groups[rainbow_file] = []
                    rainbow_groups[rainbow_file].append(anomaly)
                
                for rainbow_file, anomalies in rainbow_groups.items():
                    f.write(f"彩虹图: {rainbow_file}\n")
                    f.write(f"事件类型: {anomalies[0]['event_type']}\n")
                    f.write("异常通道:\n")
                    
                    for anomaly in anomalies:
                        f.write(f"  通道 {anomaly['channel_id']:3d} - 异常分数: {anomaly['anomaly_score']:.2f}, 置信度: {anomaly['confidence']:.3f}\n")
                    f.write("\n")
            
            print(f"异常摘要报告已保存到: {report_file}")
        else:
            print("未发现异常通道，无需生成摘要报告")

# 9. 结果可视化类
class ResultVisualizer:
    """结果可视化器"""
    def __init__(self, save_dir='results'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def plot_training_history(self, history, model_name):
        """绘制训练历史曲线"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 损失曲线
        axes[0, 0].plot(history['loss'], color='blue', label='训练损失', marker='o', linewidth=2)
        if history['val_loss'] and any(loss > 0 for loss in history['val_loss']):
            axes[0, 0].plot(history['val_loss'], color='red', label='验证损失', marker='s', linewidth=2)
        axes[0, 0].set_title('训练损失曲线')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 异常检测准确率
        axes[0, 1].plot(history['anomaly_acc'], color='green', label='训练准确率', marker='o', linewidth=2)
        if history['val_anomaly_acc'] and any(acc > 0 for acc in history['val_anomaly_acc']):
            axes[0, 1].plot(history['val_anomaly_acc'], color='magenta', label='验证准确率', marker='s', linewidth=2)
        axes[0, 1].set_title('异常检测准确率')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0, 1.1])
        
        # 事件分类准确率
        axes[0, 2].plot(history['event_acc'], color='cyan', label='训练准确率', marker='o', linewidth=2)
        if history['val_event_acc'] and any(acc > 0 for acc in history['val_event_acc']):
            axes[0, 2].plot(history['val_event_acc'], color='yellow', label='验证准确率', marker='s', linewidth=2)
        axes[0, 2].set_title('事件分类准确率')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Accuracy')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_ylim([0, 1.1])
        
        # 学习率变化
        if 'lr' in history and history['lr']:
            axes[1, 0].plot(history['lr'], color='purple', marker='o', linewidth=2)
            axes[1, 0].set_title('学习率变化')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 损失分解
        if 'anomaly_loss' in history and 'event_loss' in history:
            epochs_range = range(1, len(history['anomaly_loss']) + 1)
            width = 0.35
            axes[1, 1].bar([e - width/2 for e in epochs_range], 
                          history['anomaly_loss'], 
                          width, label='异常检测损失', alpha=0.6, color='red')
            axes[1, 1].bar([e + width/2 for e in epochs_range], 
                          history['event_loss'], 
                          width, label='事件分类损失', alpha=0.6, color='blue')
            axes[1, 1].set_title('损失分解')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # 统计信息
        axes[1, 2].axis('off')
        best_train_acc = max(history['anomaly_acc']) if history['anomaly_acc'] else 0
        best_val_acc = max(history['val_anomaly_acc']) if history['val_anomaly_acc'] else 0
        best_train_event = max(history['event_acc']) if history['event_acc'] else 0
        best_val_event = max(history['val_event_acc']) if history['val_event_acc'] else 0
        
        info_text = f'最佳训练准确率:\n'
        info_text += f'  异常检测: {best_train_acc:.4f}\n'
        info_text += f'  事件分类: {best_train_event:.4f}\n\n'
        info_text += f'最佳验证准确率:\n'
        info_text += f'  异常检测: {best_val_acc:.4f}\n'
        info_text += f'  事件分类: {best_val_event:.4f}\n\n'
        info_text += f'总训练轮次: {len(history["loss"])}\n'
        
        # 修复：处理time_elapsed列表
        time_history = history.get("time_elapsed", [])
        if time_history:
            total_time = time_history[-1]
            info_text += f'总训练时间: {total_time:.1f}秒'
        else:
            info_text += f'总训练时间: 0.0秒'
        
        axes[1, 2].text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle(f'{model_name} - 训练历史', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_training_history.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"训练历史图已保存")
    
    def plot_confusion_matrices(self, metrics, model_name):
        """绘制混淆矩阵"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 异常检测混淆矩阵
        sns.heatmap(metrics['anomaly_detection']['confusion_matrix'], 
                   annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=['正常', '异常'], yticklabels=['正常', '异常'])
        axes[0].set_title('异常检测混淆矩阵')
        axes[0].set_xlabel('预测标签')
        axes[0].set_ylabel('真实标签')
        
        # 事件分类混淆矩阵 - 动态获取类别名称
        cm = metrics['event_classification']['confusion_matrix']
        num_classes = cm.shape[0]
        event_labels = [f'类别{i}' for i in range(num_classes)]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                   xticklabels=event_labels, yticklabels=event_labels)
        axes[1].set_title('事件分类混淆矩阵')
        axes[1].set_xlabel('预测标签')
        axes[1].set_ylabel('真实标签')
        
        plt.suptitle(f'{model_name} - 混淆矩阵', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"混淆矩阵图已保存")

# 10. 测试数据处理类 - 修改版，处理同一文件夹下的npy和png文件
class TestDataProcessor:
    def __init__(self, test_dir, feature_extractor):
        self.test_dir = test_dir
        self.feature_extractor = feature_extractor
        print(f"测试目录: {test_dir}")
    
    def process_test_files(self):
        test_samples = []
        
        # 查找所有npy文件
        for root, dirs, files in os.walk(self.test_dir):
            for file in files:
                if file.endswith('.npy'):
                    npy_path = os.path.join(root, file)
                    # 查找对应的png文件（在同一目录下）
                    png_path = self._find_png_file(root, file)
                    
                    if png_path:
                        try:
                            npy_data = np.load(npy_path).astype(np.float32)
                            # 提取增强特征
                            features = self.feature_extractor.extract_enhanced_msd_mfcf(npy_data, augment=False)
                            
                            # 如果是多通道数据，添加相关性特征
                            if len(npy_data.shape) > 1:
                                n_channels = min(npy_data.shape[0], 10)
                                correlation_features = self.feature_extractor.analyze_channel_correlation(
                                    npy_data[:n_channels]
                                )
                                if len(correlation_features) > 0:
                                    features = np.concatenate([features, correlation_features])
                            
                            test_samples.append({
                                'npy_data': features,
                                'npy_path': npy_path,
                                'png_path': png_path
                            })
                        except Exception as e:
                            print(f"警告: 文件 {file} 特征提取失败: {e}")
                    else:
                        print(f"警告: 未找到对应的png文件: {file}")
        
        print(f"找到 {len(test_samples)} 个测试样本")
        return test_samples
    
    def _find_png_file(self, directory, npy_file):
        """在同一目录下查找与npy文件对应的png文件"""
        base_name = os.path.splitext(npy_file)[0]
        
        # 查找同名png文件
        png_path = os.path.join(directory, f"{base_name}.png")
        if os.path.exists(png_path):
            return png_path
        
        # 查找包含相同数字标识的png文件
        all_files = os.listdir(directory)
        png_files = [f for f in all_files if f.endswith('.png')]
        
        # 提取npy文件名中的数字部分
        import re
        numbers = re.findall(r'\d+', base_name)
        
        if numbers:
            last_number = numbers[-1]
            for png_file in png_files:
                if last_number in png_file:
                    return os.path.join(directory, png_file)
        
        # 如果只有一个png文件，直接使用它
        if len(png_files) == 1:
            return os.path.join(directory, png_files[0])
        
        return None

# 11. 推理类
class AnomalyDetector:
    def __init__(self, model, feature_extractor, device='cuda'):
        self.model = model
        self.feature_extractor = feature_extractor
        self.device = device
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def detect_anomalies(self, test_samples):
        results = []
        
        with torch.no_grad():
            for sample in test_samples:
                try:
                    # 加载和处理图像
                    png_image = Image.open(sample['png_path']).convert('RGB')
                    png_image = self.transform(png_image).unsqueeze(0)
                    
                    # 转换为tensor
                    npy_tensor = torch.FloatTensor(sample['npy_data']).unsqueeze(0)
                    
                    # 推理
                    anomaly_pred, event_pred = self.model(
                        npy_tensor.to(self.device), 
                        png_image.to(self.device)
                    )
                    
                    # 解析结果
                    anomaly_prob = torch.softmax(anomaly_pred, dim=1)[0, 1].item()
                    event_pred_class = torch.argmax(event_pred, dim=1).item()
                    
                    # 加载原始数据用于通道分析
                    npy_data = np.load(sample['npy_path']).astype(np.float32)
                    abnormal_channels = self.detect_abnormal_channels(npy_data)
                    
                    result = {
                        'file_path': sample['png_path'],
                        'has_anomaly': anomaly_prob > 0.5,
                        'anomaly_confidence': anomaly_prob,
                        'event_type': self.map_event_type(event_pred_class),
                        'abnormal_channels': abnormal_channels
                    }
                    
                    results.append(result)
                    
                except Exception as e:
                    print(f"处理样本失败: {sample.get('png_path', 'unknown')}, 错误: {e}")
                    continue
        
        return results
    
    def detect_abnormal_channels(self, npy_data):
        """检测具体异常通道 - 使用增强特征"""
        abnormal_channels = []
        
        if len(npy_data.shape) > 1:
            n_channels = min(npy_data.shape[0], 20)
            channel_features = []
            
            for i in range(n_channels):
                channel_feature = self.feature_extractor.extract_enhanced_msd_mfcf(npy_data[i], augment=False)
                channel_features.append(channel_feature)
            
            channel_features = np.array(channel_features)
            
            if len(channel_features) > 0:
                # 计算特征距离
                mean_feature = np.mean(channel_features, axis=0)
                
                for i in range(n_channels):
                    distance = np.linalg.norm(channel_features[i] - mean_feature)
                    mean_distance = np.mean([
                        np.linalg.norm(channel_features[j] - mean_feature) 
                        for j in range(n_channels)
                    ])
                    
                    # 动态阈值：基于特征分布的统计阈值
                    if mean_distance > 0 and distance > 2 * mean_distance:
                        abnormal_channels.append({
                            'channel_id': i + 1,
                            'anomaly_score': distance / mean_distance,
                            'reason': '增强特征异常'
                        })
        
        return abnormal_channels
    
    def map_event_type(self, event_id):
        # 注意：这里的事件映射需要在运行时动态更新
        # 在实际使用中，应该从数据集获取映射
        event_mapping = {
            0: "背景噪声",
            1: "人工挖掘", 
            2: "挖掘机"
        }
        return event_mapping.get(event_id, f"未知事件({event_id})")

# 12. 可视化工具类
class VisualizationTools:
    """可视化工具类，包含所有可视化功能"""
    
    def __init__(self, save_dir='results/visualizations'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def plot_data_distribution(self, dataset, title="数据集分布"):
        """可视化数据集中各类别的分布"""
        event_counts = {}
        for i in range(len(dataset)):
            try:
                sample = dataset[i]
                event_name = sample.get('event_name', str(sample['event_type']))
                event_counts[event_name] = event_counts.get(event_name, 0) + 1
            except:
                continue
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.Set3(np.linspace(0, 1, len(event_counts)))
        bars = ax.bar(event_counts.keys(), event_counts.values(), color=colors)
        
        # 在每个柱子上添加数值
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom')
        
        ax.set_title(f'{title} (总样本数: {sum(event_counts.values())})')
        ax.set_xlabel('事件类别')
        ax.set_ylabel('样本数量')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        save_path = os.path.join(self.save_dir, f'data_distribution_{self.timestamp}.png')
        plt.savefig(save_path, dpi=150)
        plt.show()
        print(f"数据分布图已保存: {save_path}")
        
    def plot_training_progress_live(self, history, current_epoch, total_epochs):
        """实时可视化训练进度"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'训练进度 - Epoch {current_epoch+1}/{total_epochs}', fontsize=16)
        
        # 损失曲线
        axes[0, 0].plot(history['loss'][:current_epoch+1], color='blue', label='训练损失', marker='o')
        if len(history['val_loss']) > 0:
            axes[0, 0].plot(history['val_loss'][:current_epoch+1], color='red', label='验证损失', marker='s')
        axes[0, 0].set_title('损失曲线')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 异常检测准确率
        axes[0, 1].plot(history['anomaly_acc'][:current_epoch+1], color='green', label='训练准确率', marker='o')
        if len(history['val_anomaly_acc']) > 0:
            axes[0, 1].plot(history['val_anomaly_acc'][:current_epoch+1], color='magenta', label='验证准确率', marker='s')
        axes[0, 1].set_title('异常检测准确率')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0, 1.1])
        
        # 事件分类准确率
        axes[0, 2].plot(history['event_acc'][:current_epoch+1], color='cyan', label='训练准确率', marker='o')
        if len(history['val_event_acc']) > 0:
            axes[0, 2].plot(history['val_event_acc'][:current_epoch+1], color='yellow', label='验证准确率', marker='s')
        axes[0, 2].set_title('事件分类准确率')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Accuracy')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_ylim([0, 1.1])
        
        # 学习率变化
        if 'lr' in history:
            axes[1, 0].plot(history['lr'][:current_epoch+1], color='purple', marker='o')
            axes[1, 0].set_title('学习率变化')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 损失分解
        if 'anomaly_loss' in history and 'event_loss' in history:
            epochs_range = range(1, min(len(history['anomaly_loss']), current_epoch+1) + 1)
            width = 0.35
            axes[1, 1].bar([e - width/2 for e in epochs_range], 
                          history['anomaly_loss'][:current_epoch+1], 
                          width, label='异常检测损失', alpha=0.6, color='red')
            axes[1, 1].bar([e + width/2 for e in epochs_range], 
                          history['event_loss'][:current_epoch+1], 
                          width, label='事件分类损失', alpha=0.6, color='blue')
            axes[1, 1].set_title('损失分解')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # 统计信息
        axes[1, 2].axis('off')
        info_text = f'当前Epoch: {current_epoch+1}\n'
        
        # 修复：处理列表的情况
        if history.get("val_anomaly_acc") and len(history["val_anomaly_acc"]) > 0:
            best_val_acc = max(history["val_anomaly_acc"])
            info_text += f'最佳验证准确率: {best_val_acc:.4f}\n'
        else:
            info_text += f'最佳验证准确率: 0.0000\n'
        
        # 修复：获取最后一个学习率值
        lr_history = history.get("lr", [])
        if lr_history:
            current_lr = lr_history[-1]
            info_text += f'当前学习率: {current_lr:.6f}\n'
        else:
            info_text += f'当前学习率: 0.000000\n'
        
        # 修复：处理time_elapsed列表
        time_history = history.get("time_elapsed", [])
        if time_history:
            total_time = time_history[-1]
            info_text += f'总训练时间: {total_time:.1f}秒'
        else:
            info_text += f'总训练时间: 0.0秒'
        
        axes[1, 2].text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center')
        
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
        
    def plot_feature_analysis(self, features, labels, feature_names=None, title="特征分析"):
        """可视化特征分析结果"""
        if len(features) == 0:
            print("没有特征数据可分析")
            return
            
        features_array = np.array(features)
        labels_array = np.array(labels)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(title, fontsize=16)
        
        # 1. 特征均值对比
        unique_labels = np.unique(labels_array)
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, label in enumerate(unique_labels):
            if i >= len(colors):
                break
            mask = labels_array == label
            if np.sum(mask) > 0:
                mean_features = np.mean(features_array[mask], axis=0)
                axes[0, 0].plot(mean_features[:50], 
                              label=f'类别{label}', 
                              color=colors[i], 
                              alpha=0.7)
        
        axes[0, 0].set_title('不同类别特征均值对比（前50维）')
        axes[0, 0].set_xlabel('特征索引')
        axes[0, 0].set_ylabel('均值')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 特征方差分析
        feature_variance = np.var(features_array, axis=0)
        sorted_idx = np.argsort(feature_variance)[::-1][:20]
        
        if feature_names is not None:
            bar_labels = [feature_names[i] if i < len(feature_names) else f'F{i}' 
                         for i in sorted_idx]
        else:
            bar_labels = [f'F{i}' for i in sorted_idx]
        
        bars = axes[0, 1].bar(range(20), feature_variance[sorted_idx])
        axes[0, 1].set_title('特征方差TOP 20')
        axes[0, 1].set_xlabel('特征')
        axes[0, 1].set_ylabel('方差')
        axes[0, 1].set_xticks(range(20))
        axes[0, 1].set_xticklabels(bar_labels, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 特征相关性热图
        corr_matrix = np.corrcoef(features_array[:, :30].T)
        im = axes[0, 2].imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        axes[0, 2].set_title('特征相关性热图（前30维）')
        axes[0, 2].set_xlabel('特征索引')
        axes[0, 2].set_ylabel('特征索引')
        plt.colorbar(im, ax=axes[0, 2])
        
        # 4. PCA降维可视化
        from sklearn.decomposition import PCA
        try:
            pca = PCA(n_components=2)
            features_2d = pca.fit_transform(features_array)
            
            scatter = axes[1, 0].scatter(features_2d[:, 0], features_2d[:, 1], 
                                        c=labels_array, cmap='tab10', alpha=0.6)
            axes[1, 0].set_title(f'PCA降维可视化 (解释方差: {pca.explained_variance_ratio_.sum():.2%})')
            axes[1, 0].set_xlabel('PC1 ({:.1%})'.format(pca.explained_variance_ratio_[0]))
            axes[1, 0].set_ylabel('PC2 ({:.1%})'.format(pca.explained_variance_ratio_[1]))
            axes[1, 0].grid(True, alpha=0.3)
            
            # 添加图例
            legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                         markerfacecolor=plt.cm.tab10(i/len(unique_labels)), 
                                         markersize=10, label=f'类别{label}')
                              for i, label in enumerate(unique_labels)]
            axes[1, 0].legend(handles=legend_elements, loc='best')
        except:
            axes[1, 0].text(0.5, 0.5, 'PCA分析失败', ha='center', va='center')
            axes[1, 0].set_title('PCA降维可视化')
        
        # 5. t-SNE降维可视化（样本数较少时）
        if len(features_array) < 1000:
            try:
                from sklearn.manifold import TSNE
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features_array)-1))
                features_tsne = tsne.fit_transform(features_array[:500])  # 限制样本数
                
                axes[1, 1].scatter(features_tsne[:, 0], features_tsne[:, 1], 
                                  c=labels_array[:500], cmap='tab10', alpha=0.6)
                axes[1, 1].set_title('t-SNE降维可视化')
                axes[1, 1].set_xlabel('t-SNE 1')
                axes[1, 1].set_ylabel('t-SNE 2')
                axes[1, 1].grid(True, alpha=0.3)
            except:
                axes[1, 1].text(0.5, 0.5, 't-SNE分析失败', ha='center', va='center')
                axes[1, 1].set_title('t-SNE降维可视化')
        else:
            axes[1, 1].text(0.5, 0.5, '样本数过多，跳过t-SNE', ha='center', va='center')
            axes[1, 1].set_title('t-SNE降维可视化')
        
        # 6. 特征分布直方图
        axes[1, 2].hist(features_array.flatten(), bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 2].set_title('特征值分布直方图')
        axes[1, 2].set_xlabel('特征值')
        axes[1, 2].set_ylabel('频率')
        axes[1, 2].grid(True, alpha=0.3)
        
        # 添加统计信息
        mean_val = np.mean(features_array)
        std_val = np.std(features_array)
        axes[1, 2].text(0.05, 0.95, f'均值: {mean_val:.3f}\n标准差: {std_val:.3f}', 
                       transform=axes[1, 2].transAxes, 
                       verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'feature_analysis_{self.timestamp}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"特征分析图已保存: {save_path}")

    def plot_sample_examples(self, dataset, num_samples=5, title="样本示例"):
        """可视化数据样本示例"""
        fig, axes = plt.subplots(num_samples, 2, figsize=(12, 3*num_samples))
        fig.suptitle(title, fontsize=16)
        
        for i in range(num_samples):
            try:
                sample = dataset[i]
                
                # 显示图像
                img = sample['png_image']
                if isinstance(img, torch.Tensor):
                    # 反标准化图像
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    img_denorm = img * std + mean
                    img_denorm = torch.clamp(img_denorm, 0, 1)
                    img_np = img_denorm.permute(1, 2, 0).numpy()
                else:
                    img_np = np.array(img)
                
                axes[i, 0].imshow(img_np)
                axes[i, 0].set_title(f'样本 {i+1}: {sample.get("event_name", "Unknown")}')
                axes[i, 0].axis('off')
                
                # 显示时序特征（前50维）
                npy_features = sample['npy_data'].numpy()[:50]
                axes[i, 1].plot(npy_features, 'b-', linewidth=1)
                axes[i, 1].set_title(f'时序特征 (前50维)')
                axes[i, 1].set_xlabel('特征索引')
                axes[i, 1].set_ylabel('特征值')
                axes[i, 1].grid(True, alpha=0.3)
                
                # 添加统计信息
                mean_val = np.mean(npy_features)
                std_val = np.std(npy_features)
                axes[i, 1].text(0.02, 0.98, f'均值: {mean_val:.3f}\n标准差: {std_val:.3f}',
                               transform=axes[i, 1].transAxes,
                               verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                
            except Exception as e:
                axes[i, 0].text(0.5, 0.5, f'加载失败: {e}', ha='center', va='center')
                axes[i, 0].axis('off')
                axes[i, 1].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'sample_examples_{self.timestamp}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"样本示例图已保存: {save_path}")

    def plot_test_results(self, test_results, title="测试结果分析"):
        """可视化测试结果"""
        if not test_results:
            print("没有测试结果可可视化")
            return
            
        # 准备数据
        total_samples = len(test_results)
        anomaly_samples = sum(1 for r in test_results if r['has_anomaly'])
        normal_samples = total_samples - anomaly_samples
        
        # 事件类型统计
        event_counts = {}
        for result in test_results:
            event_type = result['event_type']
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
        
        # 置信度分布
        confidences = [r['anomaly_confidence'] for r in test_results]
        
        # 异常通道统计
        channel_counts = []
        for result in test_results:
            if result['abnormal_channels']:
                channel_counts.append(len(result['abnormal_channels']))
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'{title} (总样本数: {total_samples})', fontsize=16)
        
        # 1. 异常检测结果分布
        labels = ['正常', '异常']
        sizes = [normal_samples, anomaly_samples]
        colors = ['lightgreen', 'lightcoral']
        explode = (0, 0.1) if anomaly_samples > 0 else (0, 0)
        
        axes[0, 0].pie(sizes, explode=explode, labels=labels, colors=colors,
                      autopct='%1.1f%%', shadow=True, startangle=90)
        axes[0, 0].axis('equal')
        axes[0, 0].set_title('异常检测结果分布')
        
        # 2. 事件类型分布
        if event_counts:
            event_labels = list(event_counts.keys())
            event_sizes = list(event_counts.values())
            colors = plt.cm.Set3(np.linspace(0, 1, len(event_labels)))
            
            axes[0, 1].pie(event_sizes, labels=event_labels, colors=colors,
                          autopct='%1.1f%%', shadow=True, startangle=90)
            axes[0, 1].axis('equal')
            axes[0, 1].set_title('事件类型分布')
        
        # 3. 置信度分布直方图
        axes[0, 2].hist(confidences, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 2].axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='阈值(0.5)')
        axes[0, 2].set_title('异常置信度分布')
        axes[0, 2].set_xlabel('置信度')
        axes[0, 2].set_ylabel('样本数')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 异常通道数量分布
        if channel_counts:
            axes[1, 0].hist(channel_counts, bins=range(0, max(channel_counts)+2), 
                           alpha=0.7, color='orange', edgecolor='black')
            axes[1, 0].set_title('异常通道数量分布')
            axes[1, 0].set_xlabel('异常通道数')
            axes[1, 0].set_ylabel('样本数')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, '无异常通道', ha='center', va='center')
            axes[1, 0].set_title('异常通道数量分布')
        
        # 5. 置信度与通道数关系散点图
        if channel_counts:
            scatter_confidences = [r['anomaly_confidence'] for r in test_results 
                                  if r['abnormal_channels']]
            scatter_channels = [len(r['abnormal_channels']) for r in test_results 
                               if r['abnormal_channels']]
            
            scatter = axes[1, 1].scatter(scatter_channels, scatter_confidences, 
                                        alpha=0.6, c=scatter_channels, cmap='viridis')
            axes[1, 1].set_title('置信度与异常通道数关系')
            axes[1, 1].set_xlabel('异常通道数')
            axes[1, 1].set_ylabel('异常置信度')
            axes[1, 1].grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=axes[1, 1], label='异常通道数')
        else:
            axes[1, 1].text(0.5, 0.5, '无异常通道数据', ha='center', va='center')
            axes[1, 1].set_title('置信度与异常通道数关系')
        
        # 6. 结果统计摘要
        axes[1, 2].axis('off')
        summary_text = f'测试结果统计摘要:\n\n'
        summary_text += f'总样本数: {total_samples}\n'
        summary_text += f'异常样本数: {anomaly_samples} ({anomaly_samples/total_samples*100:.1f}%)\n'
        summary_text += f'正常样本数: {normal_samples} ({normal_samples/total_samples*100:.1f}%)\n\n'
        
        if event_counts:
            summary_text += '事件类型统计:\n'
            for event, count in event_counts.items():
                summary_text += f'  {event}: {count} ({count/total_samples*100:.1f}%)\n'
        
        if channel_counts:
            summary_text += f'\n平均异常通道数: {np.mean(channel_counts):.2f}\n'
            summary_text += f'最大异常通道数: {max(channel_counts)}\n'
        
        summary_text += f'\n平均置信度: {np.mean(confidences):.3f}\n'
        summary_text += f'置信度标准差: {np.std(confidences):.3f}'
        
        axes[1, 2].text(0.1, 0.5, summary_text, fontsize=11, 
                       verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, f'test_results_{self.timestamp}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"测试结果分析图已保存: {save_path}")

# 13. 特征分析函数
def analyze_enhanced_features(dataset,save_dir):
    """分析增强特征的分布"""
    print("=" * 60)
    print("增强特征分析")
    print("=" * 60)
    
    # 收集所有特征
    all_features = []
    all_labels = []
    
    for i in range(min(50, len(dataset))):  # 分析前50个样本
        try:
            sample = dataset[i]
            all_features.append(sample['npy_data'].numpy())
            all_labels.append(sample['event_type'])
        except:
            continue
    
    if len(all_features) == 0:
        print("无有效特征可分析")
        return None, None
    
    all_features = np.array(all_features)
    all_labels = np.array(all_labels)
    
    # 特征统计
    print(f"\n特征维度: {all_features.shape}")
    print(f"标签分布: {np.bincount(all_labels)}")
    
    # 特征均值方差
    feature_mean = np.mean(all_features, axis=0)
    feature_std = np.std(all_features, axis=0)
    
    print("\n增强特征统计:")
    print(f"  特征总维度: {len(feature_mean)}")
    print(f"  均值范围: [{np.min(feature_mean):.4f}, {np.max(feature_mean):.4f}]")
    print(f"  标准差范围: [{np.min(feature_std):.4f}, {np.max(feature_std):.4f}]")
    
    # 可视化特征分布
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 特征均值分布
    axes[0, 0].plot(feature_mean, linewidth=1)
    axes[0, 0].set_title('增强特征均值分布')
    axes[0, 0].set_xlabel('特征索引')
    axes[0, 0].set_ylabel('均值')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 特征标准差分布
    axes[0, 1].plot(feature_std, linewidth=1, color='orange')
    axes[0, 1].set_title('增强特征标准差分布')
    axes[0, 1].set_xlabel('特征索引')
    axes[0, 1].set_ylabel('标准差')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 不同类别特征对比
    unique_labels = np.unique(all_labels)
    for label in unique_labels:
        mask = all_labels == label
        if np.sum(mask) > 0:
            label_features = all_features[mask]
            label_mean = np.mean(label_features, axis=0)
            axes[1, 0].plot(label_mean[:100], label=f'类别{label}', alpha=0.7)
    
    axes[1, 0].set_title('不同类别特征均值对比（前100维）')
    axes[1, 0].set_xlabel('特征索引')
    axes[1, 0].set_ylabel('均值')
    axes[1, 0].legend([f'类别{l}' for l in unique_labels])
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 特征相关性矩阵（抽样）
    axes[1, 1].axis('off')
    axes[1, 1].text(0.1, 0.8, f'总样本数: {len(all_features)}', fontsize=12)
    axes[1, 1].text(0.1, 0.6, f'特征维度: {all_features.shape[1]}', fontsize=12)
    axes[1, 1].text(0.1, 0.4, f'特征均值: {np.mean(feature_mean):.4f}', fontsize=12)
    axes[1, 1].text(0.1, 0.2, f'特征标准差: {np.mean(feature_std):.4f}', fontsize=12)
    
    plt.tight_layout()
    
    plt.savefig(os.path.join(save_dir, 'feature_analysis.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return all_features, all_labels

'''
# 14. 主函数 - 带可视化的完整版本
def main_with_visualization():
    """增强的主函数 - 集成所有可视化功能"""
    # 配置路径
    train_dirs = [
        "data"  # 请修改为您的训练数据路径
    ]
    
    test_dir = "processing"  # 请修改为您的测试数据路径
    save_dir = "result/Multimodal"
    
    # 检查CUDA可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建结果保存目录
    os.makedirs(save_dir, exist_ok=True)
    results_dir = os.path.join(os.path.dirname(test_dir), 'detection_results')
    os.makedirs(results_dir, exist_ok=True)
    
    # 初始化可视化工具
    visualizer = VisualizationTools(os.path.join(save_dir, 'visualizations'))
    
    # 尝试加载预计算的互信息权重
    weight_path = os.path.join(save_dir, 'weights.npy')
    feature_extractor = FeatureExtractor(
        use_correlation=True,
        use_tf_features=True,
    )
    
    if os.path.exists(weight_path):
        print(f"加载预计算的增强互信息权重: {weight_path}")
        feature_extractor.mi_weights = np.load(weight_path)
        compute_weights = False
    else:
        print("未找到预计算权重，将在训练过程中计算")
        compute_weights = True
    
    try:
        # ========== 步骤1: 数据加载和可视化 ==========
        print("\n" + "="*60)
        print("步骤1: 数据加载和可视化")
        print("="*60)
        
        # 数据加载
        print("加载增强的训练数据...")
        
        # 训练集使用数据增强
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # 创建数据集
        train_dataset = MultiModalDataset(
            train_dirs, 
            save_dir,
            transform=train_transform,
            mode='train',
            feature_extractor=feature_extractor,
            compute_weights=compute_weights,
            use_augmentation=True
        )
        
        # 可视化数据分布
        if len(train_dataset) > 0:
            visualizer.plot_data_distribution(train_dataset, "训练数据集分布")
            
            # 可视化样本示例
            visualizer.plot_sample_examples(train_dataset, num_samples=min(5, len(train_dataset)), title="训练数据样本示例")
            
            # 分析特征维度
            sample = train_dataset[0]
            temporal_feature_dim = sample['npy_data'].shape[0]
            print(f"检测到的时序特征维度: {temporal_feature_dim}")
            
            # 分析特征分布
            features, labels = analyze_enhanced_features(train_dataset, save_dir)
            
            # 使用可视化工具分析特征
            if features is not None:
                visualizer.plot_feature_analysis(features, labels, title="增强特征分析")
        else:
            print("错误: 没有加载到任何训练数据")
            return
        
        # ========== 步骤2: 数据分割 ==========
        print("\n" + "="*60)
        print("步骤2: 数据分割")
        print("="*60)
        
        # 分割训练集和验证集
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
        
        print(f"\n训练数据: {len(train_dataset)} 个样本, 验证数据: {len(val_dataset)} 个样本")
        
        # ========== 步骤3: 模型初始化 ==========
        print("\n" + "="*60)
        print("步骤3: 模型初始化")
        print("="*60)
        
        # 获取事件类别数量
        num_classes = len(train_dataset.dataset.event_mapping) if hasattr(train_dataset, 'dataset') else 3
        print(f"检测到的事件类别数量: {num_classes}")
        
        # 模型初始化
        print("初始化增强的多模态模型...")
        model = MultiModalAnomalyDetector(
            temporal_feature_dim=temporal_feature_dim,
            num_classes=num_classes,
            hidden_dim=512
        )
        
        # 显示模型信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型总参数: {total_params:,}")
        print(f"可训练参数: {trainable_params:,}")
        
        # ========== 步骤4: 训练过程 ==========
        print("\n" + "="*60)
        print("步骤4: 训练过程")
        print("="*60)
        
        # 训练器初始化
        trainer = Trainer(model, train_loader, val_loader, device)
        
        # 模型训练
        print("\n开始增强训练...")
        num_epochs = 10
        
        best_val_acc = 0
        best_model_path = os.path.join(save_dir, 'best_model.pth')
        
        for epoch in range(num_epochs):
            # 训练一个epoch
            train_loss, train_anomaly_acc, train_event_acc = trainer.train_epoch(epoch)
            val_loss, val_anomaly_acc, val_event_acc = trainer.validate()
            
            print(f"\nEpoch {epoch+1}/{num_epochs}:")
            print(f"  训练 - 损失: {train_loss:.4f}, 异常检测准确率: {train_anomaly_acc:.4f}, 事件分类准确率: {train_event_acc:.4f}")
            if val_loss is not None:
                print(f"  验证 - 损失: {val_loss:.4f}, 异常检测准确率: {val_anomaly_acc:.4f}, 事件分类准确率: {val_event_acc:.4f}")
                
                # 保存最佳模型
                current_val_acc = (val_anomaly_acc + val_event_acc) / 2
                if current_val_acc > best_val_acc:
                    best_val_acc = current_val_acc
                    torch.save(model.state_dict(), best_model_path)
                    print(f"  ✓ 保存最佳模型，验证准确率: {current_val_acc:.4f}")
            
            print("-" * 50)
        
        # 最终训练历史可视化
        visualizer.plot_training_progress_live(trainer.train_history, num_epochs-1, num_epochs)
        
        # ========== 步骤5: 模型评估 ==========
        print("\n" + "="*60)
        print("步骤5: 模型评估")
        print("="*60)
        
        # 加载最佳模型
        if os.path.exists(best_model_path):
            print(f"加载最佳模型: {best_model_path}")
            model.load_state_dict(torch.load(best_model_path))
        
        # 保存最终模型
        model_save_path = os.path.join(save_dir, 'anomaly_detector.pth')
        torch.save(model.state_dict(), model_save_path)
        print(f"模型已保存到: {model_save_path}")
        
        # 模型评估
        print("\n开始模型评估...")
        evaluator = ModelEvaluator(model, device)
        metrics = evaluator.evaluate(val_loader)
        
        # 输出评估结果
        print("\n评估结果:")
        print(f"异常检测准确率: {metrics['anomaly_detection']['accuracy']:.4f}")
        print(f"事件分类准确率: {metrics['event_classification']['accuracy']:.4f}")
        
        # 可视化混淆矩阵
        result_visualizer = ResultVisualizer(save_dir)
        result_visualizer.plot_training_history(trainer.train_history, 'anomaly_detector')
        result_visualizer.plot_confusion_matrices(metrics, 'anomaly_detector')
        
        # ========== 步骤6: 测试结果可视化 ==========
        print("\n" + "="*60)
        print("步骤6: 测试结果可视化")
        print("="*60)
        
        # 测试集推理
        print("\n开始测试集推理...")
        test_processor = TestDataProcessor(test_dir, feature_extractor)
        test_samples = test_processor.process_test_files()
        
        if test_samples:
            detector = AnomalyDetector(model, feature_extractor, device)
            results = detector.detect_anomalies(test_samples)
            
            # 可视化测试结果
            visualizer.plot_test_results(results, title="测试结果综合分析")
            
            # 保存测试结果
            saver = ResultSaver(results_dir)
            saver.save_test_results(results, 'anomaly_detector')
            
            # 输出结果摘要
            print("\n" + "="*60)
            print("增强系统测试结果汇总:")
            print("="*60)
            
            anomaly_count = sum(1 for r in results if r['has_anomaly'])
            print(f"总样本数: {len(results)}")
            print(f"异常样本数: {anomaly_count} ({anomaly_count/len(results)*100:.1f}%)")
            
            # 显示前5个结果
            for i, result in enumerate(results[:5]):
                print(f"\n结果 {i+1}:")
                print(f"  文件: {os.path.basename(result['file_path'])}")
                print(f"  异常检测: {'是' if result['has_anomaly'] else '否'} (置信度: {result['anomaly_confidence']:.3f})")
                print(f"  事件类型: {result['event_type']}")
                if result['abnormal_channels']:
                    print(f"  异常通道: {[ch['channel_id'] for ch in result['abnormal_channels']]}")
            
            if len(results) > 5:
                print(f"\n... 以及 {len(results)-5} 个更多结果")
        else:
            print("未找到测试样本")
        
        # ========== 步骤7: 结果汇总和保存 ==========
        print("\n" + "="*60)
        print("步骤7: 结果汇总和保存")
        print("="*60)
        
        # 创建最终报告
        final_report_path = os.path.join(save_dir, f'final_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        with open(final_report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("多模态异常检测系统 - 最终报告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("1. 系统配置\n")
            f.write(f"   设备: {device}\n")
            f.write(f"   时序特征维度: {temporal_feature_dim}\n")
            f.write(f"   模型隐藏层维度: 512\n")
            f.write(f"   训练轮次: {num_epochs}\n\n")
            
            f.write("2. 数据统计\n")
            f.write(f"   训练样本数: {len(train_dataset)}\n")
            f.write(f"   验证样本数: {len(val_dataset)}\n")
            f.write(f"   测试样本数: {len(test_samples) if test_samples else 0}\n\n")
            
            f.write("3. 训练结果\n")
            best_train_acc = max(trainer.train_history['anomaly_acc']) if trainer.train_history['anomaly_acc'] else 0
            best_val_acc = max(trainer.train_history['val_anomaly_acc']) if trainer.train_history['val_anomaly_acc'] else 0
            f.write(f"   最佳训练准确率: {best_train_acc:.4f}\n")
            f.write(f"   最佳验证准确率: {best_val_acc:.4f}\n")
            f.write(f"   最终训练损失: {trainer.train_history['loss'][-1]:.4f}\n\n")
            
            f.write("4. 评估结果\n")
            f.write(f"   异常检测准确率: {metrics['anomaly_detection']['accuracy']:.4f}\n")
            f.write(f"   事件分类准确率: {metrics['event_classification']['accuracy']:.4f}\n\n")
            
            f.write("5. 测试结果\n")
            if 'results' in locals() and results:
                anomaly_count = sum(1 for r in results if r['has_anomaly'])
                f.write(f"   总测试样本数: {len(results)}\n")
                f.write(f"   异常样本数: {anomaly_count} ({anomaly_count/len(results)*100:.1f}%)\n")
                
                # 事件类型统计
                event_counts = {}
                for result in results:
                    event_type = result['event_type']
                    event_counts[event_type] = event_counts.get(event_type, 0) + 1
                
                f.write("   事件类型分布:\n")
                for event, count in event_counts.items():
                    f.write(f"     {event}: {count} ({count/len(results)*100:.1f}%)\n")
            else:
                f.write("   无测试结果\n\n")
            
            f.write("6. 文件保存位置\n")
            f.write(f"   模型文件: {model_save_path}\n")
            f.write(f"   最佳模型: {best_model_path}\n")
            f.write(f"   可视化结果: {os.path.abspath(visualizer.save_dir)}\n")
            f.write(f"   测试结果: {os.path.abspath(results_dir)}\n")
        
        print(f"最终报告已保存到: {final_report_path}")
        print(f"\n所有增强结果已保存到目录: {os.path.abspath(save_dir)}")
        print(f"可视化结果保存在: {os.path.abspath(visualizer.save_dir)}")
        
        # 保存特征提取器配置
        extractor_config = {
            'Fs': feature_extractor.Fs,
            'n_mfcc': feature_extractor.n_mfcc,
            'n_lpcc': feature_extractor.n_lpcc,
            'use_correlation': feature_extractor.use_correlation,
            'use_tf_features': feature_extractor.use_tf_features,
            'mi_weights': feature_extractor.mi_weights,
            'temporal_feature_dim': temporal_feature_dim
        }
        config_path = os.path.join(save_dir, 'feature_config.npy')
        np.save(config_path, extractor_config)
        print(f"增强特征提取器配置已保存到: {config_path}")
        
        # 显示完成信息
        print("\n" + "="*60)
        print("多模态异常检测系统 - 所有步骤已完成！")
        print("="*60)
        print(f"总耗时: {trainer.train_history['time_elapsed'][-1]:.1f} 秒")
        print(f"结果目录: {os.path.abspath(save_dir)}")
        
    except Exception as e:
        print(f"程序执行失败: {e}")
        import traceback
        traceback.print_exc()
'''

def main_with_visualization():
    """增强的主函数 - 包含全面评估功能"""
    # 配置路径
    train_dirs = [
        r"C:\Users\猫猫\notebook\huixian\数据\数据集--扬州--001-300"  # 请修改为您的训练数据路径
    ]
    
    test_dir = "./数据/手持风镐原始波形RD-HAM-009/RD-HAM-009/channel_1"  # 请修改为您的测试数据路径
    save_dir = "result/Multimodal"
    
    # 检查CUDA可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建评估目录
    eval_dir = os.path.join(save_dir, 'evaluation')
    os.makedirs(eval_dir, exist_ok=True)
    
    # 初始化可视化工具
    visualizer = VisualizationTools(os.path.join(save_dir, 'visualizations'))
    
    # 初始化特征提取器
    feature_extractor = FeatureExtractor(
        use_correlation=True,
        use_tf_features=True,
    )
    
    try:
        # ========== 步骤1: 数据加载 ==========
        print("\n" + "="*60)
        print("步骤1: 数据加载")
        print("="*60)
        
        # 创建数据集
        train_dataset = MultiModalDataset(
            train_dirs, 
            save_dir,
            mode='train',
            feature_extractor=feature_extractor,
            compute_weights=True,
            use_augmentation=True
        )
        
        if len(train_dataset) == 0:
            print("错误: 没有加载到任何训练数据")
            return
        
        # 获取事件类别名称
        class_names = train_dataset.event_names if hasattr(train_dataset, 'event_names') else None
        num_classes = len(train_dataset.event_mapping)
        
        print(f"检测到的事件类别数量: {num_classes}")
        print(f"事件类别名称: {class_names}")
        
        # 获取特征维度
        sample = train_dataset[0]
        temporal_feature_dim = sample['npy_data'].shape[0]
        print(f"检测到的时序特征维度: {temporal_feature_dim}")
        
        # ========== 步骤2: 数据分割 ==========
        print("\n" + "="*60)
        print("步骤2: 数据分割")
        print("="*60)
        
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
        
        print(f"训练数据: {len(train_dataset)} 个样本")
        print(f"验证数据: {len(val_dataset)} 个样本")
        
        # ========== 步骤3: 模型训练 ==========
        print("\n" + "="*60)
        print("步骤3: 模型训练")
        print("="*60)
        
        model = MultiModalAnomalyDetector(
            temporal_feature_dim=temporal_feature_dim,
            num_classes=num_classes,
            hidden_dim=512
        )
        
        trainer = Trainer(model, train_loader, val_loader, device)
        
        print("开始训练...")
        num_epochs = 10
        
        for epoch in range(num_epochs):
            train_loss, train_anomaly_acc, train_event_acc = trainer.train_epoch(epoch)
            val_loss, val_anomaly_acc, val_event_acc = trainer.validate()
            
            print(f"Epoch {epoch+1}/{num_epochs}:")
            print(f"  训练 - 损失: {train_loss:.4f}, 异常准确率: {train_anomaly_acc:.4f}, 事件准确率: {train_event_acc:.4f}")
            print(f"  验证 - 损失: {val_loss:.4f}, 异常准确率: {val_anomaly_acc:.4f}, 事件准确率: {val_event_acc:.4f}")
        
        # 保存模型
        model_save_path = os.path.join(save_dir, 'anomaly_detector.pth')
        torch.save(model.state_dict(), model_save_path)
        print(f"模型已保存到: {model_save_path}")
        
        # ========== 步骤4: 全面评估 ==========
        print("\n" + "="*60)
        print("步骤4: 全面评估")
        print("="*60)
        
        # 初始化全面评估器
        comprehensive_evaluator = ComprehensiveEvaluator(model, device, eval_dir)
        
        # 评估异常检测性能
        print("\n评估异常检测性能...")
        anomaly_metrics = comprehensive_evaluator.evaluate_comprehensive(
            val_loader, 
            task='anomaly',
            class_names=['正常', '异常']
        )
        
        if anomaly_metrics:
            comprehensive_evaluator.print_evaluation_report(anomaly_metrics, "异常检测模型")
            comprehensive_evaluator.save_evaluation_results(anomaly_metrics, 'anomaly_detection_results.json')
        
        # 评估事件分类性能
        print("\n评估事件分类性能...")
        event_metrics = comprehensive_evaluator.evaluate_comprehensive(
            val_loader, 
            task='event',
            class_names=class_names
        )
        
        if event_metrics:
            comprehensive_evaluator.print_evaluation_report(event_metrics, "事件分类模型")
            comprehensive_evaluator.save_evaluation_results(event_metrics, 'event_classification_results.json')
        
        # ========== 步骤6: 测试集推理和评估 ==========
        print("\n" + "="*60)
        print("步骤6: 测试集推理和评估")
        print("="*60)
        
        if os.path.exists(test_dir):
            test_processor = TestDataProcessor(test_dir, feature_extractor)
            test_samples = test_processor.process_test_files()
            
            if test_samples:
                # 创建测试数据集
                class TestDataset(Dataset):
                    def __init__(self, samples, transform):
                        self.samples = samples
                        self.transform = transform
                    
                    def __len__(self):
                        return len(self.samples)
                    
                    def __getitem__(self, idx):
                        sample = self.samples[idx]
                        try:
                            png_image = Image.open(sample['png_path']).convert('RGB')
                            png_image = self.transform(png_image)
                            
                            return {
                                'npy_data': torch.FloatTensor(sample['npy_data']),
                                'png_image': png_image,
                                'has_anomaly': 0,  # 占位符
                                'event_type': 0     # 占位符
                            }
                        except Exception as e:
                            print(f"加载测试样本失败: {e}")
                            return self.__getitem__((idx + 1) % len(self.samples))
                
                test_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                       std=[0.229, 0.224, 0.225])
                ])
                
                test_dataset = TestDataset(test_samples, test_transform)
                test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
                
                # 在测试集上评估
                print("\n在测试集上评估...")
                test_metrics = comprehensive_evaluator.evaluate_comprehensive(
                    test_loader, 
                    task='anomaly'
                )
                
                if test_metrics:
                    comprehensive_evaluator.print_evaluation_report(test_metrics, "测试集评估")
                    comprehensive_evaluator.save_evaluation_results(test_metrics, 'test_results.json')
                
                # 执行推理并显示结果
                detector = AnomalyDetector(model, feature_extractor, device)
                results = detector.detect_anomalies(test_samples)
                
                # 可视化测试结果
                visualizer.plot_test_results(results, title="测试结果分析")
        
        # ========== 步骤7: 生成最终报告 ==========
        print("\n" + "="*60)
        print("步骤7: 生成最终报告")
        print("="*60)
        
        final_report_path = os.path.join(save_dir, f'final_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        
        with open(final_report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("多模态异常检测系统 - 最终评估报告\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("1. 系统配置\n")
            f.write(f"   设备: {device}\n")
            f.write(f"   时序特征维度: {temporal_feature_dim}\n")
            f.write(f"   事件类别数量: {num_classes}\n")
            f.write(f"   训练轮次: {num_epochs}\n\n")
            
            f.write("2. 数据统计\n")
            f.write(f"   训练样本数: {len(train_dataset)}\n")
            f.write(f"   验证样本数: {len(val_dataset)}\n\n")
            
            f.write("3. 异常检测评估结果\n")
            if anomaly_metrics:
                f.write(f"   准确率: {anomaly_metrics['accuracy']:.4f}\n")
                f.write(f"   精确率: {anomaly_metrics['precision']:.4f}\n")
                f.write(f"   召回率: {anomaly_metrics['recall']:.4f}\n")
                f.write(f"   F1分数: {anomaly_metrics['f1_score']:.4f}\n")
                f.write(f"   mAP: {anomaly_metrics['mAP']:.4f}\n")
                f.write(f"   FPS: {anomaly_metrics['speed']['fps']:.2f}\n\n")
            
            f.write("4. 事件分类评估结果\n")
            if event_metrics:
                f.write(f"   准确率: {event_metrics['accuracy']:.4f}\n")
                f.write(f"   精确率: {event_metrics['precision']:.4f}\n")
                f.write(f"   召回率: {event_metrics['recall']:.4f}\n")
                f.write(f"   F1分数: {event_metrics['f1_score']:.4f}\n")
                f.write(f"   mAP: {event_metrics['mAP']:.4f}\n\n")
            
            f.write("\n6. 文件保存位置\n")
            f.write(f"   模型文件: {model_save_path}\n")
            f.write(f"   评估结果: {eval_dir}\n")
            f.write(f"   可视化结果: {visualizer.save_dir}\n")
        
        print(f"最终报告已保存到: {final_report_path}")
        print(f"\n所有结果已保存到目录: {os.path.abspath(save_dir)}")
        print("="*70)
        
    except Exception as e:
        print(f"程序执行失败: {e}")
        import traceback
        traceback.print_exc()

# 运行主函数
if __name__ == "__main__":
    # 运行可视化版本的主函数
    main_with_visualization()