import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """
    1D-Conv-DenseNet的基本构建块
    包含：批归一化 -> ReLU -> 5x1卷积
    """

    def __init__(self, in_channels, growth_rate):
        super(BasicBlock, self).__init__()
        self.bn = nn.BatchNorm1d(in_channels)
        self.conv = nn.Conv1d(in_channels, growth_rate, kernel_size=5, padding=2)

    def forward(self, x):
        out = self.conv(F.relu(self.bn(x)))
        return out


class DenseBlock(nn.Module):
    """
    由多个BasicBlock组成的密集块，具有密集连接
    """
    # num_layers:该块中包含多少个 BasicBlock（卷积层）
    # in_channels:进入该 DenseBlock 时的初始通道数
    # growth_rate: (增长率 k): 每一层产生的新特征图的通道数（通常较小，如论文中的 64 或 128）。
    def __init__(self, num_layers, in_channels, growth_rate):
        super(DenseBlock, self).__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()   # 创建一个列表来存储子层

        for i in range(num_layers):
            self.layers.append(BasicBlock(in_channels + i * growth_rate, growth_rate))

    def forward(self, x):
        features = [x]

        for layer in self.layers:
            new_features = layer(torch.cat(features, 1))
            features.append(new_features)

        return torch.cat(features, 1)  # 最后返回所有特征（原始输入 + 所有中间层输出）的拼接结果


class TransitionBlock(nn.Module):
    """
    过渡块：批归一化 -> ReLU -> 卷积 -> 最大池化 (修正后的顺序)
    """

    def __init__(self, in_channels, out_channels):
        super(TransitionBlock, self).__init__()
        self.bn = nn.BatchNorm1d(in_channels)
        # 论文指定过渡块中的卷积核大小也为 5x1
        #  "a convolution layer with kernel size of 5x1"
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)
        # 论文指定池化大小为 3x1，步幅为 2
        #  "a maximum pooling layer [57] with filter size of 3x1 and step size of 2"
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.bn(x)
        x = F.relu(x)
        x= self.conv(x)  # 后卷积
        out = self.pool(x)  # 论文文字顺序：先池化
        return out

class GlobalPooling(nn.Module):
    """
    全局池化：结合全局最大池化和全局平均池化
    """

    def __init__(self):
        super(GlobalPooling, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        max_out = self.max_pool(x).squeeze(-1)
        avg_out = self.avg_pool(x).squeeze(-1)
        return torch.cat([max_out, avg_out], dim=1)

class DeepReceiver(nn.Module):
    """
    DeepReceiver: 基于1D-Conv-DenseNet的智能接收机
    """

    def __init__(self, num_bits=32):
        super(DeepReceiver, self).__init__()
        self.num_bits = num_bits

        # 初始卷积层
        """
        论文只提到“first a convolutional layer containing 64 channels is used”。它没有指定核大小、步幅或填充。
        """
        self.initial_conv = nn.Conv1d(2, 64, kernel_size=5, stride=1, padding=2)  # 输入：I和Q两个通道

        # 按照论文描述的过渡块和密集块
        self.transition1 = TransitionBlock(64, 128)
        self.dense1 = DenseBlock(num_layers=2, in_channels=128, growth_rate=128)

        # 计算dense1后的通道数：128 + 2*128 = 384
        self.transition2 = TransitionBlock(384, 64)
        self.dense2 = DenseBlock(num_layers=3, in_channels=64, growth_rate=64)

        # 计算dense2后的通道数：64 + 3*64 = 256
        self.transition3 = TransitionBlock(256, 64)
        self.dense3 = DenseBlock(num_layers=4, in_channels=64, growth_rate=64)

        # 计算dense3后的通道数：64 + 4*64 = 320
        self.transition4 = TransitionBlock(320, 64)
        self.dense4 = DenseBlock(num_layers=3, in_channels=64, growth_rate=64)

        self.final_bn = nn.BatchNorm1d(256)
        # 计算dense4后的通道数：64 + 3*64 = 256

        # 最终卷积层
        # self.final_conv = nn.Conv1d(256, 150, kernel_size=5)
        self.final_conv = nn.Conv1d(256, 150, kernel_size=5, padding=2)
        # 全局池化
        self.global_pooling = GlobalPooling()
        # 多个二进制分类器（每个比特一个）
        self.binary_classifiers = nn.ModuleList([
            nn.Linear(300,2) for _ in range(num_bits)  # 300 = 150 * 2（来自全局池化）
        ])

        # 使用高斯分布初始化所有参数（论文要求）
        self._initialize_weights()

    def _initialize_weights(self):
        """
        修正2: 严格遵循论文使用高斯分布初始化
         "All parameters ... randomly initialized with a Gaussian distribution."
        """
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                # 论文未指定std，0.01是常用值
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # def _initialize_weights(self):
    #     """
    #     [修改点 3] 使用 Kaiming Normal 初始化。
    #     这也是高斯分布，但方差是根据神经元数量计算的，能防止 Stride=1 时梯度消失/爆炸。
    #     符合论文 "randomly initialized with a Gaussian distribution" 的描述（学术界默认指这种科学的高斯初始化）。
    #     """
    #     for m in self.modules():   # .modules(): 这是 PyTorch nn.Module 提供的一个迭代器方法。它会递归地返回网络中定义的所有成员层（包括子层、子子层等）
    #         if isinstance(m, (nn.Conv1d, nn.Linear)):   # isinstance(obj, type): Python 内置函数，用于检查对象 m 是否属于某个特定的类
    #             # 整体含义：检查当前层 m 是不是 一维卷积层 (nn.Conv1d) 或者 全连接层 (nn.Linear)。这两类层是网络中主要包含可学习权重（Weight）和偏置（Bias）的地方，需要特殊的初始化
    #             # 使用 mode='fan_out' 和 nonlinearity='relu' 是 ResNet/DenseNet 的标准高斯初始化配置
    #             nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0)
    #         elif isinstance(m, nn.BatchNorm1d):
    #             nn.init.constant_(m.weight, 1)
    #             nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播
        参数:
            x: 输入IQ信号，形状为 (batch_size, 2, sequence_length)
               其中2代表I和Q通道
        返回:
            张量列表，每个形状为 (batch_size, 2)，代表
            每个比特位置为0和1的概率
        """
        # 初始卷积
        x = self.initial_conv(x)

        # 过渡块和密集块
        x = self.transition1(x)
        x = self.dense1(x)

        x = self.transition2(x)
        x = self.dense2(x)

        x = self.transition3(x)
        x = self.dense3(x)

        x = self.transition4(x)
        x = self.dense4(x)

        x = F.relu(self.final_bn(x))
        x = self.final_conv(x)

        # 全局池化获取固定大小的特征向量
        features = self.global_pooling(x)  # 形状: (batch_size, 300)

        # 多个二进制分类器
        outputs = []
        for classifier in self.binary_classifiers:
            output = classifier(features)
            outputs.append(output)

        return outputs

    def predict_bits(self, x):
        """
        从IQ信号预测二进制比特
        参数:
            x: 输入IQ信号
        返回:
            形状为 (batch_size, num_bits) 的张量，包含预测的比特（0或1）
        """
        outputs = self.forward(x)
        predictions = []

        for output in outputs:
            # 获取概率最高的类别
            _, predicted = torch.max(output, 1)
            predictions.append(predicted)

        # 沿比特维度堆叠预测结果
        return torch.stack(predictions, dim=1)


class DeepReceiverLoss(nn.Module):
    """
    DeepReceiver的自定义损失函数，严格按论文公式(15)实现
    所有二进制分类器交叉熵损失的总和，然后按batch大小归一化
    """

    def __init__(self):
        super(DeepReceiverLoss, self).__init__()
        self.cross_entropy = nn.CrossEntropyLoss(reduction='sum')  # 使用sum而不是默认的mean

    def forward(self, outputs, targets):
        """
        参数:
            outputs: 来自二进制分类器的张量列表，每个形状为 (batch_size, 2)
            targets: 形状为 (batch_size, num_bits) 的张量，包含真实比特值
        返回:
            总损失，按论文公式(15)计算
        """
        total_loss = 0.0
        batch_size = targets.size(0)
        num_bits = targets.size(1)

        # 计算所有比特的所有样本的交叉熵损失总和
        for i, output in enumerate(outputs):
            target = targets[:, i].long()
            # 使用reduction='sum'，不对batch求平均
            loss = self.cross_entropy(output, target)
            total_loss += loss

        # 严格按论文公式：总损失除以batch大小
        # 注意：这里不除以比特数，因为论文公式中求和包含了所有比特
        total_loss = total_loss / batch_size

        return total_loss

# 创建模型的工具函数
def create_deepreceiver(num_bits=32, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    创建并初始化DeepReceiver模型
    """
    model = DeepReceiver(num_bits=num_bits)
    return model.to(device)


if __name__ == "__main__":
    # 测试模型
    model = create_deepreceiver(num_bits=32, device='cpu')

    # 创建虚拟输入：batch_size=4, 2个通道（I和Q）, 序列长度=448
    dummy_input = torch.randn(4, 2, 448)

    # 前向传播
    outputs = model(dummy_input)

    print(f"二进制分类器数量: {len(outputs)}")
    print(f"每个分类器的输出形状: {outputs[0].shape}")

    # 测试预测
    bits = model.predict_bits(dummy_input)
    print(f"预测比特形状: {bits.shape}")
    print(f"样本预测: {bits[0]}")

    # 测试损失函数
    criterion = DeepReceiverLoss()
    dummy_target = torch.randint(0, 2, (4, 32))  # 随机二进制目标
    loss = criterion(outputs, dummy_target)
    print(f"损失: {loss.item():.4f}")

    # 打印模型摘要
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")