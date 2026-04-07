import struct
import numpy as np
from datetime import datetime
from typing import Dict
import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, List

def parse_dat_sensor_data(file_path: str) -> Dict:
    """
    读取传感数据.dat文件，解析文件头参数和传感数据主体
    :param file_path: .dat文件路径（支持预触发模式的out-tri.dat）
    :return: 包含文件头信息、采集次数、传感点数、结构化数据的字典
    """
    # 存储解析结果
    result = {}
    
    try:
        with open(file_path, 'rb') as f:
            # --------------------------
            # 1. 解析文件头（256字节）
            # --------------------------
            # 读取完整文件头（256字节）
            header_bytes = f.read(256)
            if len(header_bytes) != 256:
                raise ValueError("文件头长度不足256字节，可能不是标准传感数据.dat文件")
            
            # 1.1 解析第1项：第一个脉冲的采集时间（6个float，24字节，GPS时间）
            time_params = struct.unpack('<6f', header_bytes[0:24])  # 0-23字节：年、月、日、时、分、秒
            try:
                collect_time = datetime(
                    year=int(time_params[0]),
                    month=int(time_params[1]),
                    day=int(time_params[2]),
                    hour=int(time_params[3]),
                    minute=int(time_params[4]),
                    second=int(time_params[5])
                )
                result['第一个脉冲采集时间'] = collect_time
            except ValueError as e:
                result['第一个脉冲采集时间'] = f"时间格式异常: {time_params}（错误：{e}）"
            
            # 1.2 解析第2-25项：其他float型配置参数（24个参数，96字节：24-119字节）
            # 对应文档中第2-25项：采集模式、光纤类型、光纤长度...触发间隔
            config_params = struct.unpack('<24f', header_bytes[24:120])  # 24-119字节（共96字节）
            
            # 映射采集模式（文档第2项）
            acquisition_mode_map = {1: 'CTNE（连续模式）', 2: 'PTRI（预触发模式）', 3: 'WTRI（等待触发模式）'}
            result['采集模式'] = acquisition_mode_map.get(int(config_params[0]), f"未知模式（代码：{int(config_params[0])}）")
            
            # 映射光纤类型（文档第3项）
            fibre_type_map = {1: 'SMF（单模光纤）', 2: 'MMF（多模光纤）', 3: 'MSF（微结构光纤）'}
            result['光纤类型'] = fibre_type_map.get(int(config_params[1]), f"未知类型（代码：{int(config_params[1])}）")
            
            # 其他关键参数（按文档顺序对应）
            result['光纤长度(m)'] = round(config_params[2], 2)  # 文档第4项
            result['折射率'] = round(config_params[3], 6)       # 文档第5项
            result['采样率(Hz)'] = int(config_params[4])        # 文档第6项
            result['脉冲宽度(ns)'] = round(config_params[5], 2) # 文档第7项
            result['标距'] = round(config_params[6], 2)         # 文档第8项
            result['空间分辨率(m)'] = round(config_params[7], 4)# 文档第9项
            result['开始位置(m)'] = round(config_params[8], 2)  # 文档第10项
            result['结束位置(m)'] = round(config_params[9], 2)  # 文档第11项
            result['传感点数(n)'] = int(config_params[10])      # 文档第12项（关键：用于计算采集次数）
            result['连续采集时间(s)'] = round(config_params[11], 2)# 文档第13项
            result['参数P'] = round(config_params[12], 4)       # 文档第14项
            result['时间系数'] = int(config_params[13])          # 文档第15项
            result['滑动系数'] = int(config_params[14])          # 文档第16项
            result['窗类型'] = int(config_params[15])            # 文档第17项
            result['截止阈值'] = round(config_params[16], 4)     # 文档第18项
            result['增益1'] = round(config_params[17], 2)       # 文档第19项
            result['增益2'] = round(config_params[18], 2)       # 文档第20项
            result['光功率'] = round(config_params[19], 4)       # 文档第21项
            result['扫描阈值'] = round(config_params[20], 4)     # 文档第22项
            result['触发脉宽阈值(ns)'] = round(config_params[21], 2)# 文档第23项
            result['触发采集时间(s)'] = round(config_params[22], 2)# 文档第24项
            result['触发间隔(s)'] = round(config_params[23], 2) # 文档第25项
            
            # 1.3 解析第26项：保留字（136字节，120-255字节，U8型，默认值1）
            reserve_bytes = struct.unpack('<136B', header_bytes[120:256])  # B表示U8型
            result['保留字（默认值1）'] = reserve_bytes[0] if all(b == reserve_bytes[0] for b in reserve_bytes) else "保留字存在异常值"
            
            # --------------------------
            # 2. 解析传感数据主体
            # --------------------------
            n = result['传感点数(n)']  # 传感点数
            file_total_size = f.seek(0, 2)  # 获取文件总字节数
            f.seek(256)  # 回到文件头结束位置，准备读取数据主体
            
            # 计算数据主体总字节数和采集次数m（文档公式：总字节数=(64 + m*n)*4 → 推导m=(总字节数/4 -64)/n）
            data_total_bytes = file_total_size - 256
            if data_total_bytes <= 0:
                raise ValueError("文件无传感数据主体，可能是空文件")
            if data_total_bytes % (4 * n) != 0:
                raise ValueError(f"数据主体字节数（{data_total_bytes}）不符合格式（应为4*n的整数倍），文件可能损坏")
            
            m = data_total_bytes // (4 * n)  # 采集次数
            result['采集次数(m)'] = m
            
            # 读取所有传感数据（m*n个float，每个4字节）
            data_format = f'<{m*n}f'
            sensor_data = struct.unpack(data_format, f.read(m*n*4))
            
            # 转换为二维数组：[采集次数, 传感点数]，方便后续分析（如第i次采集的第j个传感点：data[i][j]）
            result['传感数据（m×n）'] = np.array(sensor_data).reshape(m, n)
            
            # 验证文档公式：总字节数=(64 + m*n)*4（256字节=64*4，数据主体= m*n*4 → 总字节数=64*4 + m*n*4）
            calculated_total_size = (64 + m * n) * 4
            result['文件总字节数验证'] = f"实际：{file_total_size} 字节 | 理论（文档公式）：{calculated_total_size} 字节 | {'匹配' if file_total_size == calculated_total_size else '不匹配'}"
            
    except Exception as e:
        result['解析错误'] = str(e)
    
    return result

def read_sensor_file(file_path: str) -> Dict:
    """
    读取.dat传感数据文件
    :param file_path: 文件路径（支持.dat）
    :return: 含文件类型、配置参数、传感数据（m×n，m=采集次数，n=传感点数）的字典
    """
    result = {"文件类型": os.path.splitext(file_path)[1].lower()}
    try:
        print(f"正在解析文件：{file_path}")
        if result["文件类型"] == '.dat':
            # --------------------------
            # 解析.dat文件
            # --------------------------
            with open(file_path, 'rb') as f:
                # 1. 解析文件头（256字节：25个float(100字节)+136字节U8保留字）
                header = f.read(256)
                if len(header) != 256:
                    raise ValueError("dat文件头长度不符（需256字节），非文档定义格式")
                
                # 1.1 采集时间（6个float，24字节GPS时间：年/月/日/时/分/秒）
                time_params = struct.unpack('<6f', header[0:24])
                try:
                    # 时间参数有效性校验（避免非法日期）
                    year, month, day, hour, minute, second = map(int, time_params)
                    if 2000 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31:
                        result["采集时间"] = datetime(year, month, day, hour, minute, second)
                    else:
                        result["采集时间"] = f"GPS参数异常：{time_params}"
                except (ValueError, TypeError) as e:
                    result["采集时间"] = f"原始GPS参数：{time_params}（解析异常：{str(e)}）"
                
                # 1.2 核心配置参数（24个float，96字节：采集模式/光纤类型/传感点数等）
                config = struct.unpack('<24f', header[24:120])
                result["采集模式"] = {1: "CTNE(连续)", 2: "PTRI(预触发)", 3: "WTRI(等待触发)"}.get(int(config[0]), f"未知({int(config[0])})")
                result["光纤类型"] = {1: "SMF(单模)", 2: "MMF(多模)", 3: "MSF(微结构)"}.get(int(config[1]), f"未知({int(config[1])})")
                
                # 添加更多文件头信息
                result["光纤长度"] = config[2]
                result["折射率"] = config[3]
                result["采样率"] = config[4]
                result["脉冲宽度"] = config[5]
                result["Gauge长度"] = config[6]
                result["空间分辨率"] = config[7]
                result["开始位置"] = config[8]
                result["结束位置"] = config[9]
                
                # 传感点数有效性校验（避免0或负数导致后续错误）
                sensor_count = int(config[10])
                if sensor_count <= 0:
                    raise ValueError(f"传感点数异常：{sensor_count}（需为正整数）")
                result["传感点数(n)"] = sensor_count
                
                # 采集时间有效性校验
                collect_time = round(config[11], 2)
                if collect_time < 0:
                    collect_time = 0.0
                result["连续采集时间(s)"] = collect_time
                
                # 1.3 解析传感数据主体（按文档存储顺序：先每次采集的所有传感点）
                file_total_size = f.seek(0, 2)  # 获取文件总大小
                f.seek(256)  # 回到文件头之后
                data_bytes = file_total_size - 256  # 数据主体字节数
                
                # 数据长度校验（需为4×n的整数倍，4为float字节数）
                if data_bytes % (4 * result["传感点数(n)"]) != 0:
                    raise ValueError(
                        f"dat数据主体字节数不符合格式（需为4×{result['传感点数(n)']}的整数倍）"
                        f"，实际：{data_bytes}字节"
                    )
                
                m = data_bytes // (4 * result["传感点数(n)"])  # 采集次数
                if m <= 0:
                    raise ValueError(f"采集次数异常：{m}（需为正整数）")
                result["采集次数(m)"] = m
                
                # 读取并结构化数据（m行n列：每行=1次采集的所有传感点）
                data = struct.unpack(f'<{m * result["传感点数(n)"]}f', f.read())
                result["传感数据"] = np.array(data).reshape(m, result["传感点数(n)"])
                
                # 文档公式验证（总字节数=(64 + m×n)×4）
                theory_size = (64 + m * result["传感点数(n)"]) * 4
                result["格式验证"] = (
                    f"实际:{file_total_size}字节 | 理论:{theory_size}字节 | "
                    f"{'匹配' if file_total_size == theory_size else '不匹配'}"
                )
        else:
            raise ValueError(f"不支持的文件格式：{result['文件类型']}，仅支持.dat（文档5.2节）")

    except Exception as e:
        result["解析错误"] = str(e)
        print(f"文件解析失败：{str(e)}")
    return result

def split_data_by_sensor(data: np.ndarray) -> List[np.ndarray]:
    """
    按传感点数拆分数据，返回形状为(5000,)、类型为float32的一维数组
    """
    try:
        if len(data.shape) != 2:
            raise ValueError(f"数据维度异常：需为2维数组（m×n），实际：{data.shape}")
        
        n = data.shape[1]  # 传感点数
        if n <= 0:
            raise ValueError(f"传感点数异常：{n}（需为正整数）")
        
        # 关键修改：拆分为一维数组(5000,)，并确保类型为float32
        split_list = [data[:, i].astype(np.float32).flatten() for i in range(n)]  # flatten()确保一维
        print(f"数据拆分完成：共{len(split_list)}个传感点，每组数据规模：{split_list[0].shape}（float32）")
        return split_list
    
    except Exception as e:
        print(f"数据拆分失败：{str(e)}")
        raise

def save_npy_files(save_dir: str, split_data: List[np.ndarray], prefix: str = "sensor_") -> None:
    """
    保存拆分后的传感数据为.npy文件（每个传感点1个文件，同时生成合并版）
    :param save_dir: 保存目录（自动创建）
    :param split_data: 拆分后的传感数据列表
    :param prefix: 文件名前缀
    """
    try:
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. 为每个传感点保存单独的.npy文件
        for i, data in enumerate(split_data):
            # 文件名按传感点序号从1开始（符合文档习惯）
            save_path = os.path.join(save_dir, f"{prefix}{i+1}.npy")
            np.save(save_path, data)
            #print(f"生成单传感点文件：{os.path.basename(save_path)}（规模：{data.shape[0]}×{data.shape[1]}）")
        
    except Exception as e:
        print(f"npy文件保存失败：{str(e)}")
        raise

def save_png_files(save_dir: str, split_data: List[np.ndarray], prefix: str = "sensor_", figsize: tuple = (10, 4), dpi: int = 80, fmt: str = 'png' ) -> Dict[str, str]:
    """
    绘制拆分后的传感数据图像，并以**最小体积**保存到指定路径
    :param split_data: split_data_by_sensor返回的拆分数据（List[np.ndarray]）
    :param save_dir: 图像保存目录（自动创建）
    :param prefix: 图像文件名前缀
    :param figsize: 画布尺寸 (宽, 高)，尺寸越小体积越小
    :param dpi: 分辨率，80为平衡值（越低体积越小，建议≥60保证清晰）
    :param fmt: 保存格式，固定为png（体积最小、无损压缩，适配传感数据可视化）
    :return: 包含各传感点图像保存路径的字典
    """
    save_info = {}
    try:
        # 1. 校验输入数据格式（严格匹配split_data_by_sensor的输出）
        if not isinstance(split_data, list) or len(split_data) == 0:
            raise ValueError("输入数据为空，或非List类型")
        for idx, data in enumerate(split_data):
            if not isinstance(data, np.ndarray) or data.ndim != 1:
                raise ValueError(f"第{idx+1}个传感点数据异常：需为一维numpy数组")
            if data.dtype != np.float32:
                raise ValueError(f"第{idx+1}个传感点数据类型异常：需为float32，实际{data.dtype}")

        # 2. 创建保存目录（不存在则自动创建）
        os.makedirs(save_dir, exist_ok=True)

        # 3. 全局绘图配置（核心：所有配置围绕「最小体积」+「清晰可读」）
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文乱码（无中文可注释）
        plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示异常
        plt.rcParams['figure.dpi'] = dpi
        plt.rcParams['savefig.dpi'] = dpi
        # 关闭坐标轴刻度、边框（非必要元素，减少图像数据量）
        plt.rcParams['xtick.bottom'] = False
        plt.rcParams['ytick.left'] = False
        plt.rcParams['axes.spines.top'] = False
        plt.rcParams['axes.spines.right'] = False
        plt.rcParams['axes.spines.left'] = False
        plt.rcParams['axes.spines.bottom'] = False

        # 4. 遍历每个传感点数据，绘图+保存
        for sensor_idx, single_data in enumerate(split_data):
            # 创建画布（紧凑布局，无冗余空白，减少图像尺寸）
            fig, ax = plt.subplots(figsize=figsize, tight_layout=True)
            
            # 绘制传感数据曲线（核心绘图逻辑，适配一维时序数据）
            ax.plot(single_data, color='#1f77b4', linewidth=0.8)  # 细线+单色，减少体积
            
            # 设置标题（简洁标注，无冗余信息）
            ax.set_title(f"传感点{sensor_idx+1}数据曲线", fontsize=10, pad=5)
            
            # 5. 极致压缩保存（核心参数，决定最终文件体积）
            save_path = os.path.join(save_dir, f"{prefix}{sensor_idx+1}.{fmt}")
            plt.savefig(
                save_path,
                format=fmt,
                bbox_inches='tight',    # 裁剪画布边缘空白（关键！减少50%体积）
                pad_inches=0.05,        # 留白最小化
                facecolor='white',      # 白底（适配所有查看场景）
                transparent=False       # 关闭透明（png透明会轻微增大体积）
            )
            save_info[f"传感点{sensor_idx+1}"] = save_path
            plt.close(fig)  # 立即关闭画布，释放内存（批量绘图必加）

        print(f"所有传感点图像绘制完成！共{len(split_data)}张，保存路径：{save_dir}")

    except Exception as e:
        error_msg = f"传感数据绘图/保存失败：{str(e)}"
        print(error_msg)
        raise RuntimeError(error_msg) from e

    return save_info

def generate_heatmap_plot(save_dir: str, sensor_data: np.ndarray, params: Dict, filename: str = "heatmap.png") -> str:
    """
    生成热力图，展示所有通道的数据变化
    :param save_dir: 保存目录
    :param sensor_data: 传感数据矩阵 (m×n)
    :param params: 解析出的配置参数
    :param filename: 保存文件名
    :return: 保存的文件路径
    """
    try:
        # 配置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 转置数据，使时间在Y轴，传感点在X轴
        data_to_plot = sensor_data.T
        
        # 限制显示的数据点数量，避免图像过于密集
        max_points = 300
        if data_to_plot.shape[1] > max_points:
            # 时间方向降采样
            time_indices = np.linspace(0, data_to_plot.shape[1] - 1, max_points, dtype=int)
            data_to_plot = data_to_plot[:, time_indices]
        
        if data_to_plot.shape[0] > max_points:
            # 传感点方向降采样
            sensor_indices = np.linspace(0, data_to_plot.shape[0] - 1, max_points, dtype=int)
            data_to_plot = data_to_plot[sensor_indices, :]
        
        # 计算时间轴
        total_time = params["连续采集时间(s)"]
        time_points = np.linspace(0, total_time, data_to_plot.shape[1])
        
        # 计算距离轴
        start_distance = params.get("开始位置", 0)
        spatial_resolution = params.get("空间分辨率", 1.0)
        sensor_points = np.arange(data_to_plot.shape[0])
        distances = start_distance + sensor_points * spatial_resolution
        
        # 创建热力图
        im = ax.imshow(data_to_plot, aspect='auto', cmap='jet',
                      extent=[0, total_time, distances[-1], distances[0]],  # 反转Y轴使距离0在顶部
                      interpolation='nearest')
        
        # 设置坐标轴标签
        ax.set_xlabel('时间 (s)', fontsize=12, fontweight='bold')
        ax.set_ylabel('距离 (m)', fontsize=12, fontweight='bold')
        
        # 设置标题
        ax.set_title(f'传感数据热力图\n采集模式: {params["采集模式"]}, 传感点数: {params["传感点数(n)"]}', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('传感值', fontsize=12, fontweight='bold')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f"生成热力图：{os.path.basename(save_path)}")
        return save_path
        
    except Exception as e:
        print(f"热力图生成失败：{str(e)}")
        raise

def generate_png_plots(save_dir: str, split_data: List[np.ndarray], params: Dict, prefix: str = "sensor_") -> None:
    """
    生成.png可视化图表（按拆分后的传感点数据，含单传感点时序图和多传感点对比图）
    :param save_dir: 保存目录（自动创建）
    :param split_data: 拆分后的传感数据列表
    :param params: 解析出的配置参数（含采集时间、采集次数等）
    :param prefix: 文件名前缀
    """
    try:
        # 必要参数校验
        required_params = ["采集次数(m)", "连续采集时间(s)", "采集模式"]
        for param in required_params:
            if param not in params:
                raise ValueError(f"配置参数缺失：{param}")
        
        m = params["采集次数(m)"]  # 采集次数
        total_time = params["连续采集时间(s)"]  # 总采集时间
        time_axis = np.arange(m) * (total_time / m) if m > 0 else np.array([])  # 时间轴（单位：s）
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 配置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 兼容不同环境
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams['figure.dpi'] = 100  # 基础分辨率
        plt.rcParams['savefig.dpi'] = 300  # 保存图片分辨率
        
        # 生成热力图
        print("生成热力图...")
        sensor_data_matrix = np.column_stack(split_data)  # 将拆分的数据重新组合成矩阵
        generate_heatmap_plot(save_dir, sensor_data_matrix, params)
        
        # 生成竖直彩虹图系列
        print("生成彩虹图系列...")
        save_png_files(save_dir, split_data, prefix)
        
        print("PNG图表生成完成！")
        print("=" * 50)
    
    except Exception as e:
        print(f"PNG图表生成失败：{str(e)}")
        raise

# 主函数：执行完整流程
if __name__ == "__main__":
    # 1. 配置参数（请根据实际情况修改）
    DAT_DIR = r"C:\Users\猫猫\notebook\huixian\数据\waveforms"  # .dat文件所在目录
    SAVE_ROOT_DIR = r"C:\Users\猫猫\notebook\huixian\数据\waveforms-processing"  # 结果保存根目录
    
    try:
        # 检查输入目录是否存在
        if not os.path.exists(DAT_DIR):
            raise FileNotFoundError(f".dat文件目录不存在：{DAT_DIR}")
        
        # 创建根保存目录
        os.makedirs(SAVE_ROOT_DIR, exist_ok=True)
        print(f"结果保存根目录：{os.path.abspath(SAVE_ROOT_DIR)}")
        print("=" * 50)
        
        # 获取目录下所有.dat文件
        dat_files = [f for f in os.listdir(DAT_DIR) if f.lower().endswith(".dat")]
        if not dat_files:
            raise ValueError(f".dat文件目录下未找到任何.dat文件：{DAT_DIR}")
        
        print(f"找到{len(dat_files)}个.dat文件，开始批量处理...")
        print("=" * 50)
        
        # 批量处理每个.dat文件
        for idx, file_name in enumerate(dat_files, 1):
            file_path = os.path.join(DAT_DIR, file_name)
            print(f"\n【{idx}/{len(dat_files)}】处理文件：{os.path.basename(file_path)}")
            print("-" * 30)
            
            # 2. 读取并解析文件
            parsed_result = read_sensor_file(file_path)
            
            # 检查解析结果，执行后续流程
            if "解析错误" in parsed_result or "传感数据" not in parsed_result:
                print(f"文件处理跳过：{parsed_result.get('解析错误', '未知错误')}")
                print("-" * 30)
                continue
            
            # 3. 创建当前文件的结果保存目录（按文件名区分）
            file_save_dir = os.path.join(SAVE_ROOT_DIR, os.path.splitext(file_name)[0])
            npy_save_dir = os.path.join(file_save_dir, "npy_slices")  # npy文件子目录
            png_save_dir = os.path.join(file_save_dir, "png_slices")  # png文件子目录
            
            # 4. 打印解析结果摘要
            print("\n解析结果摘要：")
            print(f"  - 文件类型：{parsed_result['文件类型']}")
            print(f"  - 采集时间：{parsed_result['采集时间']}")
            print(f"  - 采集模式：{parsed_result['采集模式']}")
            print(f"  - 光纤类型：{parsed_result['光纤类型']}")
            print(f"  - 数据规模：{parsed_result['采集次数(m)']}次采集 × {parsed_result['传感点数(n)']}个传感点")
            print(f"  - 采集时长：{parsed_result['连续采集时间(s)']}秒")
            if "格式验证" in parsed_result:
                print(f"  - 格式验证：{parsed_result['格式验证']}")
            print("-" * 30)
            
            # 5. 按传感点数拆分数据
            print("\n开始拆分数据...")
            split_data = split_data_by_sensor(parsed_result["传感数据"])
            
            # 6. 生成.npy文件
            print("\n开始生成npy文件...")
            save_npy_files(npy_save_dir, split_data)
            
            # 7. 生成.png可视化图表（包含热力图和竖直彩虹图）
            print("\n开始生成PNG图表（包含热力图和竖直彩虹图）...")
            generate_png_plots(png_save_dir, split_data, parsed_result)
            
            print(f"\n【{idx}/{len(dat_files)}】文件处理完成！")
            print(f"   结果保存路径：{os.path.abspath(file_save_dir)}")
            print("=" * 50)
        
        print(f"\n所有.dat文件处理完成！共处理{len(dat_files)}个文件")
        print(f"所有结果已保存至：{os.path.abspath(SAVE_ROOT_DIR)}")
    
    except Exception as e:
        print(f"\n程序执行失败：{str(e)}")
        exit(1)
