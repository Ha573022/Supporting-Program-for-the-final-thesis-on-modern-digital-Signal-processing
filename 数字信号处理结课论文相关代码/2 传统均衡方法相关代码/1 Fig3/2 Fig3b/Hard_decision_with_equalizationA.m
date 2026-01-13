clear; clc; close all;
rng(2025);

%% 参数配置
config.EbN0_dB_range = 0:0.5:8;       % 测试范围
config.total_bits_per_point = 1e5;    % 仿真比特数
config.L = 32;                        % 导频长度改为 32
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

% 生成固定的 32位 导频序列
% 保持随机种子固定，确保每次仿真使用的导频序列一致
fixed_pilot_bits = randi([0 1], 1, config.L); 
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
fprintf('开始Hard Decision with Equalization A (LMS 1-tap, L=32) 仿真... \n');

%% 仿真主循环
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
        
        % 组帧: 导频 (32 bits) + 数据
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
        
        % Equalization A (LMS 1-tap)
        
        % 初始化权值
        w = 0; 
        
        % 训练模式
        % 利用 32 个导频符号进行循环训练，使权值快速收敛
        pilot_rx = rx_syms_all(1:config.L); 
        pilot_tx = pilot_syms;              
        
        num_epochs = 20; 
        
        for epoch = 1:num_epochs
            for p = 1:config.L
                u_p = pilot_rx(p);
                d_p = pilot_tx(p);
                
                y_p = conj(w) * u_p;
                e_p = d_p - y_p;
                w = w + lms_step_size * u_p * conj(e_p);
            end
        end
        
        % 逐符号处理
        rx_corrected_all = zeros(size(rx_syms_all));
        for k = 1:length(rx_syms_all)
            input_sample = rx_syms_all(k);
            
            % 均衡输出
            soft_out = conj(w) * input_sample;
            rx_corrected_all(k) = soft_out;
            
            % 生成期望信号 d
            if k <= config.L
                desired = pilot_syms(k); % 导频部分
            else
                % 判决引导
                if real(soft_out) >= 0
                    desired = 1;
                else
                    desired = -1;
                end
            end
            
            % 计算误差并更新
            err = desired - soft_out;
            w = w + lms_step_size * input_sample * conj(err);
        end
        
        % 截取数据部分 (去掉 32 bits 导频)
        rx_payload = rx_corrected_all(config.L+1 : end);
        
        % 判决与译码
        % 硬判决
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

%% 绘图
clear; close all;
load Hard_decision_with_equalizationA.mat
figure('Color', 'w');

% 仿真结果
semilogy(config.EbN0_dB_range, ber_equalization_A, '-s', ...
    'LineWidth', 1.5, ...
    'MarkerSize', 8, ...
    'Color', [215,83,39]/255, ... 
    'DisplayName', 'Hard decision with equalizationA');

grid on;
xlabel('Eb/N0 (dB)'); ylabel('BER');
legend('Location', 'southwest');
ylim([1e-4 1]);