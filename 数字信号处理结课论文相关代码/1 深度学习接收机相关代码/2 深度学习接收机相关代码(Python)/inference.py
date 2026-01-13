import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
from scipy.io import loadmat
import h5py
import os
from model import create_deepreceiver
from tqdm import tqdm
import gc

# --- 1. 推理配置类 ---
class InferenceConfig:
    # 训练好的模型路径
    model_path = r"E:\Ping\DeepReceiver\Fig3_BPSK_hamming_DLmodels\deepreceiver_epoch8.pth"
    # [关键修改] 现在只需指向那个合并后的大文件
    test_data_path = r"E:\Ping\DeepReceiver\data\fig3\Fig3_BPSK_Hamming_revise_timing_offset_Test.mat"
    result_path = "./fig3_ber_results_BPSK_hamming.txt"
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    # 测试范围 (0-8dB, 间隔0.5dB)
    ebn0_points = np.arange(0, 8.5, 0.5)
    batch_size = 256  # 推理时不涉及反向传播，显存允许的话 Batch 可以大一点
    num_bits = 32

# --- 2. 数据集加载类 (适配大文件) ---
class ComprehensiveTestDataset(Dataset):
    """
    加载包含所有 Eb/N0 测试数据的大文件
    """

    def __init__(self, mat_file_path):
        print(f"正在加载测试数据集: {mat_file_path} ...")
        if not os.path.exists(mat_file_path):
            raise FileNotFoundError(f"文件未找到: {mat_file_path}")

        try:
            # 尝试加载 v7 格式
            data = loadmat(mat_file_path)
            is_h5 = False
        except NotImplementedError:
            # 尝试加载 v7.3 格式 (h5py)
            data = h5py.File(mat_file_path, 'r')
            is_h5 = True

        # [关键] 根据 MATLAB 脚本中的变量名提取
        if not is_h5:
            raw_iq = data['all_bpsk_iq']  # (Samples, 2, 448) 或转置前形状
            raw_labels = data['all_bpsk_labels']
            raw_ebn0 = data['all_bpsk_ebn0']  # (Samples, 1) 用于筛选
        else:
            # h5py 读取时通常需要转置
            # 原始 MATLAB: (Samples, 2, 448) -> HDF5 可能变成 (448, 2, Samples) 或 (Samples, 2, 448)
            # 必须仔细检查维度
            raw_iq = data['all_bpsk_iq'][:]
            raw_labels = data['all_bpsk_labels'][:]
            raw_ebn0 = data['all_bpsk_ebn0'][:]
            data.close()
        del data

        # --- 维度自动修正 (复用训练代码的鲁棒逻辑) ---
        # 目标: IQ=(N, 2, 448), Label=(N, 32), EbN0=(N,)

        # 1. 找样本维度
        iq_sample_dim = np.argmax(raw_iq.shape)
        if iq_sample_dim != 0:
            perm = [iq_sample_dim] + [d for d in range(len(raw_iq.shape)) if d != iq_sample_dim]
            iq_data = np.transpose(raw_iq, perm)
        else:
            iq_data = raw_iq
        if iq_data is not raw_iq:
            del raw_iq

        # 2. 修正 IQ 通道顺序 (N, 2, 448)
        if iq_data.shape[1] != 2 and iq_data.shape[2] == 2:
            iq_data = np.transpose(iq_data, (0, 2, 1))

        # 3. 处理 Label
        lbl_sample_dim = np.argmax(raw_labels.shape)
        if lbl_sample_dim != 0:
            labels = np.transpose(raw_labels, (1, 0))
        else:
            labels = raw_labels

        if labels is not raw_labels:
            del raw_labels

        # 4. 处理 EbN0 标签
        ebn0_sample_dim = np.argmax(raw_ebn0.shape)
        if ebn0_sample_dim != 0:
            ebn0s = np.transpose(raw_ebn0, (1, 0))
        else:
            ebn0s = raw_ebn0

        if ebn0s is not raw_ebn0:
            del raw_ebn0

        # 展平 EbN0 数组 (N, 1) -> (N,)
        ebn0s = ebn0s.flatten()

        # 转 Tensor
        self.data = torch.from_numpy(iq_data.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.ebn0s = ebn0s  # 保持 numpy 格式方便筛选索引

        del iq_data
        del labels
        del ebn0s
        gc.collect()
        print("NumPy 内存已清理。")

        # >>>>> [新增修正] 数据归一化 (Standardization) <<<<<
        # 原因：匹配论文的高斯初始化(std=0.01)，防止梯度消失
        # 注意：对 I 和 Q 路统一计算均值和标准差，保留相位信息
        # print("正在进行原位归一化...")
        # mean = self.data.mean()
        # std = self.data.std()
        # mean = -0.0000
        # std = 0.6865
        # # # 使用 sub_() 和 div_() 进行原地修改，不申请新内存
        # self.data.sub_(mean).div_(std)
        # print(f"数据已归一化: Mean={mean:.4f}, Std={std:.4f}")
        # >>>>> [结束] <<<<<

        # >>>>> [新增] 脏数据全量筛查 <<<<<
        print("正在检查数据集中的 NaN 和 Inf...")
        if torch.isnan(self.data).any():
            # 找到坏数据的索引
            bad_indices = torch.nonzero(torch.isnan(self.data.view(self.data.size(0), -1)))[:, 0].unique()
            print(f" 严重错误: 数据集中发现 {len(bad_indices)} 个样本包含 NaN!")
            print(f"坏样本索引示例: {bad_indices[:10].tolist()}")
            # 强行修复：将 NaN 替换为 0 (或者你可以选择直接报错停止)
            self.data = torch.nan_to_num(self.data, nan=0.0)
            print("已自动将 NaN 替换为 0.0 以防止崩溃。")

        if torch.isinf(self.data).any():
            print("严重错误: 数据集中发现 Inf (无穷大)!")
            self.data = torch.nan_to_num(self.data, posinf=10.0, neginf=-10.0)
            print("已自动修复 Inf 值。")

        print("数据健康检查通过")
        # >>>>> [结束] <<<<<

        print(f"数据集加载完毕. 总样本数: {len(self.ebn0s)}")
        print(f"Eb/N0 范围: {np.min(self.ebn0s):.1f} - {np.max(self.ebn0s):.1f} dB")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def get_indices_for_ebn0(self, target_ebn0):
        """
        target_ebn0: 输入参数，一个浮点数，表示用户想要筛选的 Eb/N0 目标值（例如 3.5 dB）。
        返回特定 Eb/N0 值的所有样本索引
        """
        # 使用 numpy 的 isclose 处理浮点数比较精度问题
        # np.where 对一维数组操作时，返回的是一个包含一个数组的元组。我们不需要元组，只需要里面的那个索引数组，所以加个 [0]把它取出来
        indices = np.where(np.isclose(self.ebn0s, target_ebn0, atol=0.01))[0]
        return indices


# --- 3. 性能计算函数 ---
def calculate_errors(predictions, targets):
    """返回错误比特数和总比特数"""
    bit_errors = torch.sum(predictions != targets).item()
    total_bits = targets.numel()
    return bit_errors, total_bits


# --- 4. 主推理逻辑 ---
def main():
    config = InferenceConfig()

    # 1. 加载模型
    print(f"加载模型: {config.model_path}")
    model = create_deepreceiver(num_bits=config.num_bits, device=config.device)
    try:
        checkpoint = torch.load(config.model_path, map_location=config.device)
        # 兼容只保存了 state_dict 或保存了完整 checkpoint 的情况
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    model.eval()

    # 2. 加载全量数据集
    full_dataset = ComprehensiveTestDataset(config.test_data_path)

    # 3. 结果记录
    ber_log = []
    print("\n开始推理...")
    print(f"{'Eb/N0 (dB)':<15} | {'BER':<15} | {'Errors':<10} | {'Total Bits':<15}")
    print("-" * 65)

    # 4. 按 Eb/N0 循环推理
    for target_ebn0 in config.ebn0_points:
        # [关键] 获取当前 Eb/N0 的所有样本索引
        indices = full_dataset.get_indices_for_ebn0(target_ebn0)

        if len(indices) == 0:
            print(f"{target_ebn0:<15.1f} | No Samples Found!")
            ber_log.append((target_ebn0, float('nan')))
            continue

        # 使用 Subset 创建子数据集
        subset = Subset(full_dataset, indices)

        # 创建 DataLoader
        test_loader = DataLoader(
            subset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0  # 推理时 num_workers=0 通常更快且稳定
        )

        total_err = 0     # 初始化一个计数器，用于累加所有批次的错误比特数（即解码错误的比特）
        total_bits = 0    # 初始化一个计数器，用于累加所有批次的总测试比特数（即参与测试的总信息比特数）。

        # 推理循环
        with torch.no_grad():
            loop_with_progress = tqdm(test_loader, desc=f"正在处理 {target_ebn0:.1f}dB", unit="batch", leave=False)
            for iq_batch, label_batch in loop_with_progress:
                iq_batch = iq_batch.to(config.device)
                label_batch = label_batch.to(config.device)

                # 预测
                preds = model.predict_bits(iq_batch)

                # 统计错误
                err, bits = calculate_errors(preds, label_batch)
                total_err += err
                total_bits += bits
                # 显示当前累计错误数，以及当前的平均 BER
                loop_with_progress.set_postfix(errors=total_err, curr_ber=total_err / total_bits)

        # 计算 BER
        ber = total_err / total_bits if total_bits > 0 else 0.0

        # 打印日志
        print(f"{target_ebn0:<15.1f} | {ber:<15.6e} | {total_err:<10} | {total_bits:<15}")
        ber_log.append((target_ebn0, ber))

    # 5. 保存结果
    with open(config.result_path, 'w') as f:
        f.write("Eb/N0(dB),BER\n")
        for ebn0, ber in ber_log:
            f.write(f"{ebn0:.1f},{ber:.6e}\n")

    print(f"\n结果已保存至: {config.result_path}")


if __name__ == "__main__":
    main()