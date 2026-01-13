clear; clc; close all;
rng(2025);

%% 1. 参数配置参数
config.EbN0_dB_range = 0:0.5:8;       % 测试范围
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

% 生成固定的导频序列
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
ber_equalization_A = zeros(size(config.EbN0_dB_range));
fprintf('开始Hard Decision with Equalization A (LMS 1-tap) 仿真... \n');

%% 2. 仿真主循环
for i = 1:length(config.EbN0_dB_range)
    EbN0_dB = config.EbN0_dB_range(i);
    EbN0_lin = 10^(EbN0_dB/10);
    
    % 噪声功率计算
    SignalPower = 1.0 / config.sps; 
    snr_lin = EbN0_lin * config.rate / config.sps;
    noise_sigma = sqrt(SignalPower / (2 * snr_lin));
    
    total_error_bits = 0;
    total_simulated_bits = 0;
    
    % LMS 参数配置 
    % Equalization A: Linear equalization, LMS, 1 tap, step size 0.01
    lms_step_size = 0.01; 
    
    while total_simulated_bits < config.total_bits_per_point
        % 发送端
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
        reset(rayleigh_chan); % 模拟独立包传输
        tx_faded = rayleigh_chan(complex(tx_waveform.'));
        tx_faded = tx_faded.';
        
        noise = noise_sigma * (randn(size(tx_faded)) + 1j * randn(size(tx_faded)));
        rx_waveform = tx_faded + noise;
        
        % 接收端
        % 匹配滤波
        mf_output = conv(rx_waveform, h_rc, 'full');
        
        % 完美定时抽样
        delay = config.filter_span * config.sps; 
        sample_idx = delay + 1 : config.sps : delay + length(tx_syms)*config.sps;
        if sample_idx(end) > length(mf_output)
             sample_idx = sample_idx(1:length(tx_syms));
        end
        rx_syms_all = mf_output(sample_idx);
        
        % 初始化权值 (从零开始，让 LMS 自己找最佳路径)
        w = 0; 
        
        % 原理：LS 初始化(迫零)会放大噪声，导致性能受限。
        % 标准做法是利用短导频进行多次迭代(Epochs)，让 LMS 收敛到 MMSE 解。
        
        pilot_rx = rx_syms_all(1:config.L); % 提取接收到的导频
        pilot_tx = pilot_syms;              % 已知发送导频
        
        num_epochs = 20; % 训练轮数 (20次足够收敛)
        
        for epoch = 1:num_epochs
            for p = 1:config.L
                u_p = pilot_rx(p);
                d_p = pilot_tx(p);
                
                % 1. 滤波 (注意: 你的滤波器定义是 conj(w) * u)
                y_p = conj(w) * u_p;
                
                % 2. 算误差
                e_p = d_p - y_p;
                
                % 3. 更新权值
                w = w + lms_step_size * u_p * conj(e_p);
            end
        end
        
        % 逐符号处理 (LMS 更新)
        rx_corrected_all = zeros(size(rx_syms_all));
        for k = 1:length(rx_syms_all)
            input_sample = rx_syms_all(k);
            
            % 均衡器输出: y = w^H * u
            % 对应教材公式 (4.4.6)
            soft_out = conj(w) * input_sample;
            rx_corrected_all(k) = soft_out;
            
            % 生成期望信号 d
            if k <= config.L
                % 训练模式：使用已知导频
                desired = pilot_syms(k);
            else
                % 判决引导模式 (Decision Directed)：对输出进行硬判决
                % BPSK: 实部 > 0 为 +1, < 0 为 -1
                if real(soft_out) >= 0
                    desired = 1;
                else
                    desired = -1;
                end
            end
            
            % 计算误差 e = d - y
            err = desired - soft_out;
            
            %  更新权值: w(n+1) = w(n) + mu * u(n) * e*(n)
            % 对应教材公式 (4.4.8)
            w = w + lms_step_size * input_sample * conj(err);
        end
        
        % 截取数据部分
        rx_payload = rx_corrected_all(config.L+1 : end);
        
        % 判决与译码
        % 硬判决 (BPSK: 1 -> -1, 0 -> 1)
        rx_hard_bits = real(rx_payload) < 0; 
        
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
        
        total_error_bits = total_error_bits + sum(msg_bits ~= decoded_bits);
        total_simulated_bits = total_simulated_bits + config.info_bits_len;
    end
    
    ber_equalization_A(i) = total_error_bits / total_simulated_bits;
    fprintf('Eb/N0 = %.1f dB, BER = %e\n', EbN0_dB, ber_equalization_A(i));
end
save('Hard_decision_with_equalizationA.mat','config','ber_equalization_A');

%% 3. 绘图
clear;close all;
load Hard_decision_with_equalizationA.mat
figure('Color', 'w');
semilogy(config.EbN0_dB_range, ber_equalization_A, '-s', ...
    'LineWidth', 1.5, ...
    'MarkerSize', 8, ...
    'Color', [215,83,39]/255, ... % 橙红色
    'DisplayName', 'Hard decision with equalizationA');

grid on;
xlabel('Eb/N0 (dB)'); ylabel('BER');
legend('Location', 'southwest');
ylim([1e-4 1]);