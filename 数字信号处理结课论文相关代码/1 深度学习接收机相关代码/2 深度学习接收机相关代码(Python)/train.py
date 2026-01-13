import torch
from torch.utils.data import Dataset, DataLoader
import time
from model import DeepReceiverLoss, create_deepreceiver
import h5py
import numpy as np
from scipy.io import loadmat
import os

# 实验参数配置
class Config:
    # 设备配置（根据论文，训练在Nvidia V100 GPU上进行）
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_workers = 0
    pin_memory = True

    # 训练参数（基于论文第8页的描述）
    batch_size = 256    # 论文中明确提到："mini-batch size is 256"
    lr = 0.001  # 论文中明确提到："initial learning rate is 0.001"

    # 论文中明确提到："the number of epochs is 8"
    epochs = 8
    # 论文中明确提到："After every 2 epochs, the learning rate is reduced to 1/10 of the previous learning rate"
    lr_decay_interval = 2

    # 动量因子（论文中明确提到："momentum factor is 0.9"）
    momentum = 0.9
    # 模型配置
    num_bits = 40  # 论文中BPSK+Hamming使用32比特信息流

    train_data_path = r"E:\Ping\DeepReceiver\Data_train_test\fig3\RRC滤波器并修正bit0的BER尖峰\Fig3_BPSK_Hamming_revise_timing_offeset_GuardInterval_Train.mat"
    # 模型保存
    save_dir = "./Fig3_BPSK_hamming_DLmodels/"
    save_freq = 2    # 每2个epoch保存一次，与学习率衰减间隔一致


class IQDataset(Dataset):
    def __init__(self, mat_file_path):
        """
        初始化数据集，能够自动适配 scipy (v7) 和 h5py (v7.3) 加载的 MATLAB 数据维度
        """
        if not os.path.exists(mat_file_path):
            raise FileNotFoundError(f"数据文件未找到: {mat_file_path}")

        print(f"正在加载数据集: {mat_file_path} ...")

        try:
            # 尝试使用 scipy 加载 (v7 格式)
            data = loadmat(mat_file_path)
            is_h5 = False
        except NotImplementedError:
            # 使用 h5py 加载 (v7.3 格式)
            data = h5py.File(mat_file_path, 'r')
            is_h5 = True
        except Exception as e:
            raise e

        # 提取数据
        if not is_h5:
            # scipy: 通常保持 MATLAB 顺序 (Feature, Channel, Samples) 或 (Len, Samples)
            raw_iq = data['data_bpsk_iq']
            raw_labels = data['data_bpsk_labels']
        else:
            # h5py: 通常转置为 (Samples, Channel, Feature)
            # 注意：h5py 读取的数据集需要切片[:]才能转为 numpy 数组
            raw_iq = data['data_bpsk_iq'][:]
            raw_labels = data['data_bpsk_labels'][:]
            data.close()

        # ----------------------------------------------------
        # 维度自动修正逻辑
        # 目标 PyTorch 格式:
        # IQ: (N_samples, 2, 448)  [cite: 201, 407]
        # Label: (N_samples, 32)   [cite: 123, 405]
        # ----------------------------------------------------

        # 1. 处理 IQ 数据
        # 假设样本量最大 (1,800,000)，利用这个特征找维度
        iq_shape = raw_iq.shape
        sample_dim_idx = np.argmax(iq_shape)  # 找到样本数所在的维度

        # 将样本维度移到第0维
        if sample_dim_idx != 0:
            # 创建新的维度顺序，把 sample_dim_idx 放到第一个
            perm = [sample_dim_idx] + [i for i in range(len(iq_shape)) if i != sample_dim_idx]
            iq_data = np.transpose(raw_iq, perm)
        else:
            iq_data = raw_iq

        # 此时 iq_data[0] 是样本数。确保后续维度是 (2, 448)
        # 如果是 (N, 448, 2)，需要转置为 (N, 2, 448) 以符合 PyTorch Conv1d
        if iq_data.shape[1] != 2 and iq_data.shape[2] == 2:
            iq_data = np.transpose(iq_data, (0, 2, 1))

        # 2. 处理 Label 数据
        lbl_shape = raw_labels.shape
        sample_dim_idx_lbl = np.argmax(lbl_shape)

        if sample_dim_idx_lbl != 0:
            labels = np.transpose(raw_labels, (1, 0))
        else:
            labels = raw_labels

        # ----------------------------------------------------

        # 压缩多余维度 (例如 (N, 1, 32) -> (N, 32))
        if len(labels.shape) > 2:
            labels = labels.squeeze()

        # 最终形状检查
        # [cite: 407] IQ sample length is 448
        # [cite: 201] Re(r) and Im(r) -> 2 channels
        assert iq_data.shape[1] == 2 and iq_data.shape[2] == 560, \
            f"IQ数据维度错误, 期望 (N, 2, 560), 实际 {iq_data.shape}"
        assert labels.shape[1] == 32, \
            f"Label数据维度错误, 期望 (N, 32), 实际 {labels.shape}"

        # 转换类型
        self.data = torch.from_numpy(iq_data.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))

        # >>>>> [新增修正] 数据归一化 (Standardization) <<<<<
        # 原因：匹配论文的高斯初始化(std=0.01)，防止梯度消失
        # 注意：对 I 和 Q 路统一计算均值和标准差，保留相位信息
        mean = self.data.mean()
        std = self.data.std()
        self.data = (self.data - mean) / std
        print(f"数据已归一化: Mean={mean:.4f}, Std={std:.4f}")
        # >>>>> [结束] <<<<<

        print(f"数据加载完成: {self.data.shape[0]} 样本")
        print(f"IQ Shape: {self.data.shape} | Label Shape: {self.labels.shape}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def calculate_bit_accuracy(outputs, targets):
    """
    计算比特准确率
    参数:
        outputs: 二进制分类器输出列表，每个形状为 (batch_size, 2)
        targets: 真实比特标签，形状为 (batch_size, num_bits)
    返回:
        比特准确率
    """
    correct_bits = 0
    # 对每个比特分类器计算准确率
    for i, output in enumerate(outputs):
        _, preds = torch.max(output, 1)
        correct_bits += (preds == targets[:, i]).sum().item()

    return correct_bits


def train(model, train_loader, optimizer, criterion, epoch, config):
    """
    训练一个epoch
    基于论文第7页Algorithm 1的训练过程描述
    """
    model.train()

    # 初始化统计变量
    total_loss = 0.0
    total_correct_bits = 0  # 变量名改得更明确，表示这是"个数"

    # 获取设备信息
    device_str = str(next(model.parameters()).device)

    for batch_idx, (data, targets) in enumerate(train_loader):
        data, targets = data.to(config.device), targets.to(config.device)
        current_batch_size = data.size(0)  # 获取当前batch实际大小

        # 前向传播
        outputs = model(data)

        # 计算损失
        loss = criterion(outputs, targets)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # --- 修正逻辑开始 ---

        # 1. 损失累加
        # 将 batch 平均损失还原为总损失
        total_loss += loss.item() * current_batch_size

        # 2. 准确率累加
        # nb_correct 是当前batch中预测正确的比特总数 (整数)
        nb_correct = calculate_bit_accuracy(outputs, targets)

        # 直接累加个数，不要乘任何系数！
        total_correct_bits += nb_correct

        # 3. 进度打印 (计算当前batch的临时准确率用于显示)
        if batch_idx % 100 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            # 手动计算比例用于显示
            current_batch_total_bits = current_batch_size * config.num_bits
            display_acc = nb_correct / current_batch_total_bits

            print(f"Epoch: {epoch} | Batch: {batch_idx}/{len(train_loader)} | "
                  f"Device: {device_str} | Loss: {loss.item():.4f} | "
                  f"Bit Acc: {display_acc:.2%} | LR: {current_lr:.2e}")

        # --- 修正逻辑结束 ---

    # --- 最终Epoch统计 ---

    # 总样本数
    # len(train_loader) 返回的是 Batch 的数量（例如 1,800,000 / 256 $\approx$ 7031）
    # len(train_loader.dataset) 返回的是 Sample 的数量（1,800,000）
    total_samples_count = len(train_loader.dataset)

    # 计算Epoch平均损失
    avg_loss = total_loss / total_samples_count

    # 计算Epoch平均准确率
    # 总比特数 = 总样本数 * 32
    total_bits_count = total_samples_count * config.num_bits
    avg_accuracy = total_correct_bits / total_bits_count

    return avg_loss, avg_accuracy


def main():
    """
    主训练函数
    """
    config = Config()

    # 创建模型（论文中网络参数随机初始化，使用高斯分布）
    print("初始化DeepReceiver模型...")
    model = create_deepreceiver(num_bits=config.num_bits, device=config.device)

    # 定义损失函数（论文公式15）
    criterion = DeepReceiverLoss()

    # 定义优化器（论文第8页："SGD method with momentum is used for training"）
    # 论文明确参数：momentum=0.9, learning_rate=0.001
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum
    )

    # 定义学习率调度器（论文第8页："After every 2 epochs, the learning rate is reduced to 1/10"）
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.lr_decay_interval,
        gamma=0.1  # 减少到1/10
    )

    # 加载训练数据
    print("加载训练数据...")
    # 注意：这里假设数据已经按照论文描述的方式生成和保存
    # 论文中提到训练集包含1,800,000个样本（9个Eb/N0点×200,000样本）
    train_dataset = IQDataset(config.train_data_path)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,  # 论文中batch_size=256
        shuffle=True,  # 训练时打乱数据是标准做法
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )

    print(f"开始训练，共{config.epochs}个epochs...")
    print(f"训练设备: {config.device}")
    print(f"批量大小: {config.batch_size}")
    print(f"初始学习率: {config.lr}")
    print(f"动量因子: {config.momentum}")

    # 训练循环（论文第8页描述的训练过程）
    for epoch in range(1, config.epochs + 1):
        start_time = time.time()

        # 训练一个epoch，返回值是本次一个Epoch的平均损失和平均准确率
        train_loss, train_accuracy = train(model, train_loader, optimizer, criterion, epoch, config)

        # 更新学习率（论文中每2个epoch衰减一次）
        scheduler.step()

        # 保存模型（论文中没有明确说明保存策略，这是通用的做法）
        if epoch % config.save_freq == 0:
            save_path = f"{config.save_dir}/deepreceiver_epoch{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss,
                'accuracy': train_accuracy
            }, save_path)
            print(f"保存模型到: {save_path}")

        # 打印epoch汇总信息
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch} 汇总:")
        print(f"  训练损失: {train_loss:.4f} | 训练比特准确率: {train_accuracy:.2%}")
        print(f"  耗时: {epoch_time:.2f}s | 学习率: {current_lr:.2e}")
        print("-" * 60)

    # 训练完成后保存最终模型
    # final_save_path = f"{config.save_dir}/deepreceiver_final.pth"
    # torch.save({
    #     'epoch': config.epochs,
    #     'model_state_dict': model.state_dict(),
    #     'optimizer_state_dict': optimizer.state_dict(),
    # }, final_save_path)
    # print(f"训练完成！最终模型已保存到: {final_save_path}")


if __name__ == "__main__":
    # 创建保存目录
    from pathlib import Path

    Path(Config.save_dir).mkdir(parents=True, exist_ok=True)

    # 运行训练
    main()