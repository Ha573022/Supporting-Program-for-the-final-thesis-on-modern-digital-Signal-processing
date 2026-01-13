clear; clc; close all;
rng(2025);

%% 参数配置 Equalization C
config.EbN0_dB_range = 0:0.5:8;         % 测试范围
config.total_bits_per_point = 1e5;    % 仿真比特数
config.L = 8;                         %  导频长度 L=8
config.info_bits_len = 32;            
config.hamming_n = 7;
config.hamming_k = 4;
config.rate = config.hamming_k / config.hamming_n; 
config.sps = 8;                       % 采样率
config.rolloff = 0.5;                 % 滚降系数
config.filter_span = 10;              % 滤波器跨度
config.symbol_rate = 1e6;             % 符号率

% Equalization C 参数 (DFE-RLS)
dfe_fff_len = 6;                      % 前馈滤波器长度
dfe_fbf_len = 2;                      % 反馈滤波器长度
rls_lambda = 0.99;                    % 遗忘因子
dfe_ref_tap = 3;                      % 前馈滤波器参考抽头
delay_samples = dfe_ref_tap - 1;      % 系统延迟
total_taps = dfe_fff_len + dfe_fbf_len; % 总抽头数

% 汉明码生成矩阵
G = [1 0 0 0 1 1 0; 0 1 0 0 1 0 1; 0 0 1 0 0 1 1; 0 0 0 1 1 1 1];
P = G(:, 5:7); H = [P' eye(3)]; 

% 滤波器设计
h_rc = rcosdesign(config.rolloff, config.filter_span, config.sps, 'sqrt');

% 固定导频序列 (BPSK)
fixed_pilot_bits = [0 1 1 0 0 0 1 0]; 
pilot_syms = 1 - 2 * fixed_pilot_bits;

% 瑞利信道 (平坦衰落)
rayleigh_chan = comm.RayleighChannel(...
    'SampleRate', config.symbol_rate * config.sps, ...
    'MaximumDopplerShift', 30, ...
    'PathDelays', 0, 'AveragePathGains', 0, 'NormalizePathGains', true);

% 结果存储
ber_equalization_C = zeros(size(config.EbN0_dB_range));
fprintf('开始Hard Decision with Equalization C (DFE-RLS 6+2 taps) 仿真... \n');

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
        
        tx_bits = [fixed_pilot_bits, coded_bits];
        tx_syms = 1 - 2 * tx_bits;
        total_syms_len = length(tx_syms);
        
        tx_waveform = conv(upsample(tx_syms, config.sps), h_rc, 'full');
        reset(rayleigh_chan);
        rx_waveform = rayleigh_chan(complex(tx_waveform.')) .';
        rx_waveform = rx_waveform + noise_sigma*(randn(size(rx_waveform)) + 1j*randn(size(rx_waveform)));
        
        mf_output = conv(rx_waveform, h_rc, 'full');
        delay_rc = config.filter_span * config.sps;
        sample_idx = delay_rc + 1 : config.sps : delay_rc + total_syms_len*config.sps;
        if sample_idx(end) > length(mf_output), sample_idx = sample_idx(1:total_syms_len); end
        rx_syms_all = mf_output(sample_idx);
        
        
        % 初始化 RLS 状态
        w = zeros(total_taps, 1);       % 权重向量
        P_rls = 10 * eye(total_taps);   % 逆协方差矩阵
        
        % 初始化缓冲区
        fff_buffer = zeros(dfe_fff_len, 1); % 前馈缓冲区 (接收信号)
        fbf_buffer = zeros(dfe_fbf_len, 1); % 反馈缓冲区 (历史判决)
        
        rx_corrected_payload = []; 
        
        for k = 1:total_syms_len
            % 更新前馈缓冲区 (移位寄存器: 新数据进队头)
            % 注意：这里用简单的移位操作模拟
            current_rx = rx_syms_all(k);
            fff_buffer = [current_rx; fff_buffer(1:end-1)];
            
            % 构造联合输入向量 u = [前馈向量; 反馈向量]
            u_vec = [fff_buffer; fbf_buffer];
            
            % 均衡器输出
            y = w' * u_vec;
            
            % 确定期望信号 d
            % 当前输出 y 估计的是 tx_syms(k - delay_samples)
            tx_idx_est = k - delay_samples;
            
            should_update = false;
            d = 0;      % 期望信号
            d_fb = 0;   % 用于反馈的信号 (通常等于 d)
            
            if tx_idx_est >= 1 && tx_idx_est <= total_syms_len
                if tx_idx_est <= config.L
                    % 训练模式
                    d = pilot_syms(tx_idx_est);
                    d_fb = d; 
                    should_update = true;
                else
                    % 判决引导模式
                    if real(y) >= 0
                        d = 1;
                    else
                        d = -1;
                    end
                    d_fb = d; % 将判决结果用于反馈
                    should_update = true;
                end
            else
                % 还没填满延迟线，不更新，不反馈有效值
                d_fb = 0; 
            end
            
            % RLS 更新 (仅当数据有效时)
            if should_update
                xi = d - y; 
                Pu = P_rls * u_vec;
                denom = rls_lambda + u_vec' * Pu;
                k_gain = Pu / denom;
                w = w + k_gain * conj(xi);
                P_rls = (P_rls - k_gain * u_vec' * P_rls) / rls_lambda;
                
                % 更新反馈缓冲区
                % 将当前的判决结果放入反馈滤波器，供 下一个 时刻使用
                fbf_buffer = [d_fb; fbf_buffer(1:end-1)];
            end
            
            % 保存有效数据
            if tx_idx_est > config.L && tx_idx_est <= total_syms_len
                rx_corrected_payload = [rx_corrected_payload, y];
            end
        end
        
        % 解码
        if length(rx_corrected_payload) < length(coded_bits)
             rx_corrected_payload = [rx_corrected_payload, zeros(1, length(coded_bits)-length(rx_corrected_payload))];
        end
        
        rx_hard_bits = real(rx_corrected_payload) < 0;
        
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
    
    ber_equalization_C(i) = total_error_bits / total_simulated_bits;
    fprintf('Eb/N0 = %.1f dB, BER = %e\n', EbN0_dB, ber_equalization_C(i));
end

save('Hard_decision_with_equalizationC.mat', 'config', 'ber_equalization_C');

%% 绘图
clear; close all;
load Hard_decision_with_equalizationC.mat

figure('Color', 'w');
% 仿真结果
semilogy(config.EbN0_dB_range, ber_equalization_C, '-d', ...
    'LineWidth', 1.5, 'MarkerSize', 8, ...
    'Color', [0.4940 0.1840 0.5560], ... % 紫色
    'DisplayName', 'Hard decision with equalizationC');

grid on;
xlabel('Eb/N0 (dB)'); ylabel('BER');
legend('Location', 'SouthWest');
ylim([1e-2 1]);