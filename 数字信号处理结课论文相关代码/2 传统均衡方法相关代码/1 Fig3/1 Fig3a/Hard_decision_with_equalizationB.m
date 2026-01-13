clear; clc; close all;
rng(2025);

%%  参数配置Equalization B 参数
config.EbN0_dB_range = 0:0.5:8;         % 测试范围
config.total_bits_per_point = 1e5;    % 仿真比特数 (RLS较慢，适当减少，1e5足够收敛)
config.L = 8;                         % 导频长度 L=8
config.info_bits_len = 32;            
config.hamming_n = 7;
config.hamming_k = 4;
config.rate = config.hamming_k / config.hamming_n; 
config.sps = 8;                       % 采样率
config.rolloff = 0.5;                 % 滚降系数
config.filter_span = 10;              % 滤波器跨度
config.symbol_rate = 1e6;             % 符号率

% Equalization B 参数 (RLS)
rls_taps = 8;
rls_lambda = 0.99;
rls_ref_tap = 3;                      % 参考抽头位置
delay_samples = rls_ref_tap - 1;      % 均衡器造成的系统延迟

% 汉明码生成矩阵
G = [1 0 0 0 1 1 0; 0 1 0 0 1 0 1; 0 0 1 0 0 1 1; 0 0 0 1 1 1 1];
P = G(:, 5:7); H = [P' eye(3)]; 

% 滤波器设计
h_rc = rcosdesign(config.rolloff, config.filter_span, config.sps, 'sqrt');

% 固定导频序列 (BPSK)
fixed_pilot_bits = [0 1 1 0 0 0 1 0]; % L=8
pilot_syms = 1 - 2 * fixed_pilot_bits;

% 瑞利信道 (平坦衰落)
rayleigh_chan = comm.RayleighChannel(...
    'SampleRate', config.symbol_rate * config.sps, ...
    'MaximumDopplerShift', 30, ...
    'PathDelays', 0, 'AveragePathGains', 0, 'NormalizePathGains', true);

% 结果存储
ber_equalization_B = zeros(size(config.EbN0_dB_range));
fprintf('开始Hard Decision with Equalization B (RLS 8-taps) 仿真... \n');

%% 仿真主循环
for i = 1:length(config.EbN0_dB_range)
    EbN0_dB = config.EbN0_dB_range(i);
    EbN0_lin = 10^(EbN0_dB/10);
    
    % 噪声功率
    SignalPower = 1.0 / config.sps; 
    snr_lin = EbN0_lin * config.rate / config.sps;
    noise_sigma = sqrt(SignalPower / (2 * snr_lin));
    
    total_error_bits = 0;
    total_simulated_bits = 0;
    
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
        total_syms_len = length(tx_syms);
        
        % 脉冲成形 & 信道
        tx_waveform = conv(upsample(tx_syms, config.sps), h_rc, 'full');
        reset(rayleigh_chan);
        rx_waveform = rayleigh_chan(complex(tx_waveform.')) .';
        rx_waveform = rx_waveform + noise_sigma*(randn(size(rx_waveform)) + 1j*randn(size(rx_waveform)));
        
        % 匹配滤波 & 最佳采样
        mf_output = conv(rx_waveform, h_rc, 'full');
        delay_rc = config.filter_span * config.sps;
        sample_idx = delay_rc + 1 : config.sps : delay_rc + total_syms_len*config.sps;
        if sample_idx(end) > length(mf_output), sample_idx = sample_idx(1:total_syms_len); end
        rx_syms_all = mf_output(sample_idx);

        % 初始化 RLS
        w = zeros(rls_taps, 1); 
        % w(rls_ref_tap) = 1; % 可选：初始化中心抽头为1
        P_rls = 10 * eye(rls_taps); % 逆相关矩阵初始化
        
        rx_corrected_payload = []; 
        
        % 逐符号处理
        % 注意：需要处理边界，输入向量 u 需要 rls_taps 个历史数据
        % 对数据进行 padding 以方便处理
        rx_padded = [zeros(1, rls_taps-1), rx_syms_all];
        
        for k = 1:total_syms_len
            %  构建输入向量 u (倒序，模拟移位寄存器)
            % 当 k=1 时，取 rx_padded(1...8)，即 [0...0, rx(1)]
            % 实际上通常是 u = [r(k); r(k-1)...]
            % 这里 rx_padded 索引偏移了 rls_taps-1
            idx_end = k + rls_taps - 1;
            idx_start = k;
            u_vec = rx_padded(idx_end : -1 : idx_start).'; % 列向量
            
            % 均衡器输出
            y = w' * u_vec;
            
            % 确定期望信号 d (用于更新)
            % 当前输出 y 对应的是 tx_syms(k - delay_samples)
            tx_idx_est = k - delay_samples;
            
            should_update = false;
            d = 0;
            
            if tx_idx_est >= 1 && tx_idx_est <= total_syms_len
                if tx_idx_est <= config.L
                    % 训练模式：使用已知导频
                    d = pilot_syms(tx_idx_est);
                    should_update = true;
                else
                    % 判决引导模式 (DD)：硬判决
                    if real(y) >= 0
                        d = 1;
                    else
                        d = -1;
                    end
                    should_update = true;
                end
            end
            
            % RLS 更新
            if should_update
                % 计算先验误差
                xi = d - y; 
                
                % 计算增益向量 k_gain
                % P * u
                Pu = P_rls * u_vec;
                % 分母: lambda + u' * P * u
                denom = rls_lambda + u_vec' * Pu;
                k_gain = Pu / denom;
                
                % 更新权值 w = w + k * conj(xi)
                w = w + k_gain * conj(xi);
                
                % 更新 P 矩阵
                % P = (P - k * u' * P) / lambda
                P_rls = (P_rls - k_gain * u_vec' * P_rls) / rls_lambda;
            end
            
            % 保存有效数据
            % 只需要保存 Payload 部分。
            % Payload 从 tx_syms(L+1) 开始。
            % 我们的 y 对应 tx_syms(tx_idx_est)。
            if tx_idx_est > config.L && tx_idx_est <= total_syms_len
                rx_corrected_payload = [rx_corrected_payload, y];
            end
        end
        
        % 解码
        if length(rx_corrected_payload) < length(coded_bits)
            % 如果由于延迟导致数据不足，补0 (虽不应发生)
            rx_corrected_payload = [rx_corrected_payload, zeros(1, length(coded_bits)-length(rx_corrected_payload))];
        end
        
        rx_hard_bits = real(rx_corrected_payload) < 0;
        
        % 汉明解码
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
    
    ber_equalization_B(i) = total_error_bits / total_simulated_bits;
    fprintf('Eb/N0 = %.1f dB, BER = %e\n', EbN0_dB, ber_equalization_B(i));
end

save('Hard_decision_with_equalizationB.mat', 'config', 'ber_equalization_B');

%%  绘图
clear; close all;
load Hard_decision_with_equalizationB.mat

figure('Color', 'w');
% 绘制仿真结果
semilogy(config.EbN0_dB_range, ber_equalization_B, '-x', ...
    'LineWidth', 1.5, 'MarkerSize', 8, ...
    'Color', [0.9290 0.6940 0.1250], ... % 黄色
    'DisplayName', 'Hard decision with equalizationB');

grid on;
xlabel('Eb/N0 (dB)'); ylabel('BER');
legend('Location', 'SouthWest');
ylim([1e-2 1]);