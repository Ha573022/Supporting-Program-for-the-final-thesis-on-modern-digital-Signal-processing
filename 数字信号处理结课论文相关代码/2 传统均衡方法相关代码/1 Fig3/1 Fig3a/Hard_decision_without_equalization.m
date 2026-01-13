clear; clc; close all;
rng(2025);

%% 参数配置
config.EbN0_dB_range = 0:0.5:8;         % 测试范围
config.total_bits_per_point = 1e5;    % 仿真比特数
config.L = 8;                         % 导频长度
config.info_bits_len = 32;            
config.hamming_n = 7;
config.hamming_k = 4;
config.rate = config.hamming_k / config.hamming_n; % 码率 4/7
config.sps = 8;                       % 采样率
config.rolloff = 0.5;                 % 滚降系数
config.filter_span = 10;              % 滤波器跨度
config.symbol_rate = 1e6;             % 符号率 1Msps

% 汉明码生成矩阵
G = [1 0 0 0 1 1 0;
    0 1 0 0 1 0 1; 
    0 0 1 0 0 1 1; 
    0 0 0 1 1 1 1];
P = G(:, 5:7); H = [P' eye(3)]; 

% 滤波器设计
h_rc = rcosdesign(config.rolloff, config.filter_span, config.sps, 'sqrt');

%  生成固定的导频序列
fixed_pilot_bits = [0 1 1 0 0 0 1 0]; 
pilot_syms = 1 - 2 * fixed_pilot_bits; % BPSK 映射

% 初始化瑞利信道 (平坦衰落, fd=30Hz)
rayleigh_chan = comm.RayleighChannel(...
    'SampleRate', config.symbol_rate * config.sps, ...
    'MaximumDopplerShift', 30, ...
    'PathDelays', 0, ...
    'AveragePathGains', 0, ...
    'NormalizePathGains', true);

% 结果存储
ber_flat_hard = zeros(size(config.EbN0_dB_range));

fprintf('开始平坦衰落 Hard Decision 仿真... \n');

%% 仿真主循环
for i = 1:length(config.EbN0_dB_range)
    EbN0_dB = config.EbN0_dB_range(i);
    EbN0_lin = 10^(EbN0_dB/10);
    
    % 信号经过8倍上采样，功率被稀释为 1/sps
    SignalPower = 1.0 / config.sps; 
    
    % Eb/N0 转换到 SNR (线性)
    % SNR = (Eb * Rate) / (N0 * SPS)
    snr_lin = EbN0_lin * config.rate / config.sps;
    
    % 计算噪声标准差 sigma
    % NoisePower = N0/2 (复数噪声实部虚部各一半)
    % sigma = sqrt(SignalPower / (2 * snr_lin))
    noise_sigma = sqrt(SignalPower / (2 * snr_lin));
    
    total_error_bits = 0;
    total_simulated_bits = 0;
    
    while total_simulated_bits < config.total_bits_per_point
        % 发送端
        % 生成信息位 & 汉明编码
        msg_bits = randi([0 1], 1, config.info_bits_len);
        num_blocks = config.info_bits_len / config.hamming_k;
        coded_bits = zeros(1, num_blocks * config.hamming_n);
        for b = 1:num_blocks
            blk_msg = msg_bits((b-1)*4+1 : b*4);
            coded_bits((b-1)*7+1 : b*7) = mod(blk_msg * G, 2);
        end
        
        % 组帧: 导频 + 数据
        tx_bits = [fixed_pilot_bits, coded_bits];
        tx_syms = 1 - 2 * tx_bits;
        
        % 脉冲成形
        tx_upsampled = upsample(tx_syms, config.sps);
        tx_waveform = conv(tx_upsampled, h_rc, 'full');
        
        % 信道 (平坦瑞利 + AWGN)
        % 通过瑞利信道 (必须 reset 以模拟独立包)
        reset(rayleigh_chan);
        tx_faded = rayleigh_chan(complex(tx_waveform.'));
        tx_faded = tx_faded.';
        
        % 加噪声 (基于计算好的 sigma)
        noise = noise_sigma * (randn(size(tx_faded)) + 1j * randn(size(tx_faded)));
        rx_waveform = tx_faded + noise;
        
        % 接收端
        % 匹配滤波
        mf_output = conv(rx_waveform, h_rc, 'full');
        
        % 完美定时抽样
        % 滤波器延迟 + 瑞利信道本身无延迟
        delay = config.filter_span * config.sps; 
        sample_idx = delay + 1 : config.sps : delay + length(tx_syms)*config.sps;
        
        % 保护索引不越界
        if sample_idx(end) > length(mf_output)
             sample_idx = sample_idx(1:length(tx_syms));
        end
        rx_syms_all = mf_output(sample_idx);
        
        % 这里的 "Without Equalization" 指的是没有抗 ISI 均衡器，
        % 但必须进行相位/幅度补偿
        
        % 提取接收到的导频
        % rx_pilots = rx_syms_all(1:config.L);
        
        % LS 信道估计 (h_hat = y / x)
        % 由于是慢衰落，假设一个包内 h 几乎不变，取平均值
        % h_est = mean(rx_pilots ./ pilot_syms);
        
        % 补偿
        % 这一步消除了瑞利衰落的随机相位旋转
        % rx_payload = rx_syms_all(config.L+1 : end);
        % rx_corrected = rx_payload ./ h_est;
        rx_corrected = rx_syms_all(config.L+1 : end);
        % 判决与译码
        % 硬判决 (BPSK: 实部 > 0 为 0, < 0 为 1)
        rx_hard_bits = real(rx_corrected) < 0; % 注意：1->-1, 0->1
        
        % 汉明译码
        decoded_bits = zeros(1, config.info_bits_len);
        for b = 1:num_blocks
            r_blk = rx_hard_bits((b-1)*7+1 : b*7);
            syndrome = mod(r_blk * H', 2);   
            if any(syndrome)
                for col = 1:7
                    if isequal(syndrome', H(:, col))
                        r_blk(col) = ~r_blk(col); 
                        break; 
                    end
                end
            end
            decoded_bits((b-1)*4+1 : b*4) = r_blk(1:4);
        end
        
        % 统计错误
        total_error_bits = total_error_bits + sum(msg_bits ~= decoded_bits);
        total_simulated_bits = total_simulated_bits + config.info_bits_len;
    end
    
    ber_flat_hard(i) = total_error_bits / total_simulated_bits;
    fprintf('Eb/N0 = %.1f dB, BER = %e\n', EbN0_dB, ber_flat_hard(i));
end
save('Hard_decision_without_equalization.mat','config','ber_flat_hard');
%% 绘图
clear;clc;
load Hard_decision_without_equalization.mat
figure('Color', 'w');
semilogy(config.EbN0_dB_range, ber_flat_hard, '-v', ...
    'LineWidth', 1.5, ...
    'MarkerSize', 8, ...
    'Color',[9,115,185]/255,...
    'DisplayName', 'Hard decision without equalization');

grid on;
xlabel('Eb/N0 (dB)'); ylabel('BER');
legend('Location', 'southwest');
ylim([1e-5 1]);