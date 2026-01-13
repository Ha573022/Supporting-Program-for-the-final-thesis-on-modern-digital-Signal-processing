clear; clc; close all;
rng(2025); % 训练集随机种子

%% 1. 全局参数配置 (针对论文 Fig. 8(a))
config.EbN0_dB_range = 0:1:8;       % 训练集信噪比范围 [cite: 415]
config.samples_per_EbN0 = 200000;   % 论文样本数 [cite: 416]

% === [核心修正 1: L值] ===
% Fig 8(a) 对应 L=8; Fig 8(b) 对应 L=32 
config.L = 8;                       % 导频长度修正为 8
config.info_bits_len = 32;          
config.hamming_len = 56;            
config.total_bits = config.L + config.hamming_len; 

% === 波形参数 ===
config.sps = 8;                     % [cite: 406]
config.rolloff = 0.5;               % [cite: 404]
config.filter_span = 10;
config.symbol_rate = 1e6;           % [cite: 560]

% 计算最终 IQ 长度 (448 + 8*8 = 512)
config.waveform_len = 448 + 8 * config.L;

% === 平均信号功率假设 ===
% BPSK(+1/-1) 能量为1, rcosdesign('sqrt') 能量归一化
% 虽然符号能量为1，但经过8倍上采样后，平均功率被稀释为 1/sps
SignalPower = 1.0 / config.sps; % 修改这里: 1.0 -> 0.125

fprintf('--- 参数配置 ---\n');
fprintf('场景: 频率平坦瑞利衰落 (复现 Fig. 8a)\n');
fprintf('导频长度 L: %d (已修正)\n', config.L);
fprintf('生成 IQ 长度: %d samples\n', config.waveform_len);

% === 组件初始化 ===
h_rc = rcosdesign(config.rolloff, config.filter_span, config.sps, 'sqrt');
G = [1 0 0 0 1 1 0; 
    0 1 0 0 1 0 1; 
    0 0 1 0 0 1 1; 
    0 0 0 1 1 1 1];
fixed_pilot_bits = randi([0 1], 1, config.L);

% === 信道初始化 (平坦衰落) ===
rayleigh_chan = comm.RayleighChannel(...
    'SampleRate', config.symbol_rate * config.sps, ... 
    'MaximumDopplerShift', 30, ...  % 
    'PathDelays', 0, ...            % 平坦衰落延迟为0
    'AveragePathGains', 0, ...      % 只有一条主径
    'NormalizePathGains', true);    % 归一化非常重要

total_samples = length(config.EbN0_dB_range) * config.samples_per_EbN0;

%% ==================== 数据生成循环 ===================
fprintf('\n正在生成 Fig.8(a) 平坦衰落训练集...\n');
data_iq = zeros(total_samples, 2, config.waveform_len, 'single');
data_labels = zeros(total_samples, config.info_bits_len, 'int32'); % 推荐用 single
data_ebn0 = zeros(total_samples, 1, 'single');

idx = 1;
hbar = waitbar(0, '生成进度...');

for ei = 1:length(config.EbN0_dB_range)
    EbN0_dB = config.EbN0_dB_range(ei);
    EbN0_lin = 10^(EbN0_dB/10);
    
    % === [核心修正 2: 噪声方差计算] ===
    % 手动计算噪声标准差，避免 awgn 函数在衰落信道下的歧义
    % 公式推导:
    % SNR_linear = (Es * Rate) / (N0 * SPS)
    % Noise_Power (sigma^2) = N0 / 2 (实部虚部各一半)
    % 简化后: noise_sigma = sqrt(1 / (2 * SNR_lin_per_sample))
    
    coding_rate = 4/7;
    % 计算每个采样点的线性信噪比
    snr_lin = EbN0_lin * coding_rate / config.sps;
    % 计算噪声标准差 (假设信号功率为1)
    noise_sigma = sqrt(SignalPower / (2 * snr_lin));
    
    for s = 1:config.samples_per_EbN0
        % 1. 信息位 & 2. 编码
        info_bits = randi([0 1], 1, config.info_bits_len);
        num_blocks = config.info_bits_len / 4;
        coded_bits = zeros(1, num_blocks * 7);
        for k = 1:num_blocks
            block = info_bits((k-1)*4+1 : k*4);
            coded_bits((k-1)*7+1 : k*7) = mod(block * G, 2);
        end
        
        % 3. 组帧
        tx_bits = [fixed_pilot_bits, coded_bits];
        
        % 4. 调制 & 5. 脉冲成形
        syms = 1 - 2 * tx_bits;
        tx_upsampled = upsample(syms, config.sps);
        tx_shaped = conv(tx_upsampled, h_rc, 'full');
        
        % 6. 通过平坦衰落信道
        reset(rayleigh_chan); % 确保独立实现
        tx_faded = rayleigh_chan(complex(tx_shaped.'));
        tx_faded = tx_faded.';
        
        % 7. 定时偏移处理
        rx_timing = apply_timing_offset_and_crop(tx_faded, config.sps, config.waveform_len);
        
        % 8. [修正] 手动加复高斯白噪声
        noise = noise_sigma * (randn(size(rx_timing)) + 1j * randn(size(rx_timing)));
        rx_final = rx_timing + noise;
        
        % 9. 保存
        data_iq(idx, 1, :) = real(rx_final);
        data_iq(idx, 2, :) = imag(rx_final);
        data_labels(idx, :) = info_bits;
        data_ebn0(idx) = EbN0_dB;
        
        idx = idx + 1;
    end
    waitbar(ei/length(config.EbN0_dB_range), hbar);
end
close(hbar);

% 保存文件
save_name = 'Fig8a_FlatFading_L8_32Bit_IQ512_HandleNoise.mat';
fprintf('保存数据到: %s ...\n', save_name);
save(save_name, 'data_iq', 'data_labels', 'data_ebn0', '-v7.3');
fprintf('完成！\n');

%% 辅助函数 (保持不变)
function out = apply_timing_offset_and_crop(in_sig, sps, target_len)
    flt_len = 10 * sps + 1; 
    delay_samples = (flt_len - 1) / 2;
    ideal_start_idx = delay_samples + 1;
    tau = rand() * 1.0; 
    base_indices = (0 : target_len - 1);
    query_indices = ideal_start_idx + base_indices + tau;
    if query_indices(end) > length(in_sig)
         error('信号长度不足');
    end
    out = interp1(1:length(in_sig), in_sig, query_indices, 'spline');
    if size(out, 1) > 1; out = out.'; end
    if any(isnan(out))
    error('插值产生 NaN，请检查滤波器跨度是否足够');
    end
end