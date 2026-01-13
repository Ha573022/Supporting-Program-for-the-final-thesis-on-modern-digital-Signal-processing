clear; clc; close all;
rng(2025);

%%  参数配置
config.EbN0_dB_range = 0:0.5:8;         % 测试范围
config.total_bits_per_point = 1e5;    % 仿真比特数
config.L = 8;                         % 导频长度 L=8
config.info_bits_len = 32;            
config.hamming_n = 7;
config.hamming_k = 4;
config.rate = config.hamming_k / config.hamming_n; 
config.sps = 8;                       % 采样率
config.rolloff = 0.5;                 % 滚降系数
config.filter_span = 10;              % 滤波器跨度
config.symbol_rate = 1e6;             % 符号率 1Msps

% Equalization C 参数 (DFE-RLS)
dfe_fff_len = 6;                      % 前馈滤波器长度 (FFF)
dfe_fbf_len = 2;                      % 反馈滤波器长度 (FBF)
rls_lambda = 0.99;                    % 遗忘因子
dfe_ref_tap = 3;                      % 参考抽头
delay_samples = dfe_ref_tap - 1;      % 系统延迟
total_taps = dfe_fff_len + dfe_fbf_len;

% 汉明码生成矩阵
G = [1 0 0 0 1 1 0; 0 1 0 0 1 0 1; 0 0 1 0 0 1 1; 0 0 0 1 1 1 1];
P = G(:, 5:7); H = [P' eye(3)]; 

% 滤波器设计
h_rc = rcosdesign(config.rolloff, config.filter_span, config.sps, 'sqrt');

% 固定导频序列
fixed_pilot_bits = [0 1 1 0 0 0 1 0]; 
pilot_syms = 1 - 2 * fixed_pilot_bits;

% 初始化频率选择性瑞利信道
path_delays = [0 0.9e-6 1.5e-6]; 
avg_path_gains = [0 -3 -6]; 

rayleigh_chan_sel = comm.RayleighChannel(...
    'SampleRate', config.symbol_rate * config.sps, ...
    'MaximumDopplerShift', 30, ...
    'PathDelays', path_delays, ...
    'AveragePathGains', avg_path_gains, ...
    'NormalizePathGains', true);

% 结果存储
ber_equalization_C = zeros(size(config.EbN0_dB_range));
fprintf('开始Freq Selective: Hard Decision with Equalization C (DFE-RLS) 仿真... \n');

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
        
        % 信道 (频率选择性瑞利 + AWGN)
        reset(rayleigh_chan_sel); 
        tx_faded = rayleigh_chan_sel(complex(tx_waveform.'));
        tx_faded = tx_faded.';
        
        noise = noise_sigma * (randn(size(tx_faded)) + 1j * randn(size(tx_faded)));
        rx_waveform = tx_faded + noise;
        
        % 接收端
        mf_output = conv(rx_waveform, h_rc, 'full');
        
        % 采样
        delay_rc = config.filter_span * config.sps;
        sample_idx = delay_rc + 1 : config.sps : delay_rc + total_syms_len*config.sps;
        if sample_idx(end) > length(mf_output), sample_idx = sample_idx(1:total_syms_len); end
        rx_syms_all = mf_output(sample_idx);
        
        % Equalization C (DFE-RLS)
        
        % 初始化 RLS
        w = zeros(total_taps, 1);       
        P_rls = 10 * eye(total_taps);   
        
        % 初始化缓冲区
        fff_buffer = zeros(dfe_fff_len, 1); 
        fbf_buffer = zeros(dfe_fbf_len, 1); 
        
        rx_corrected_payload = []; 
        
        for k = 1:total_syms_len
            % 更新 FFF 缓冲区
            current_rx = rx_syms_all(k);
            fff_buffer = [current_rx; fff_buffer(1:end-1)];
            
            % 构造输入 u
            u_vec = [fff_buffer; fbf_buffer];
            
            % 输出
            y = w' * u_vec;
            
            % 期望信号
            tx_idx_est = k - delay_samples;
            
            should_update = false;
            d = 0;      
            d_fb = 0;   
            
            if tx_idx_est >= 1 && tx_idx_est <= total_syms_len
                if tx_idx_est <= config.L
                    % 训练模式
                    d = pilot_syms(tx_idx_est);
                    d_fb = d; 
                    should_update = true;
                else
                    % 判决引导
                    if real(y) >= 0
                        d = 1;
                    else
                        d = -1;
                    end
                    d_fb = d; 
                    should_update = true;
                end
            else
                d_fb = 0; 
            end
            
            % RLS 更新
            if should_update
                xi = d - y; 
                Pu = P_rls * u_vec;
                denom = rls_lambda + u_vec' * Pu;
                k_gain = Pu / denom;
                w = w + k_gain * conj(xi);
                P_rls = (P_rls - k_gain * u_vec' * P_rls) / rls_lambda;
                
                % 反馈判决结果进入 FBF
                fbf_buffer = [d_fb; fbf_buffer(1:end-1)];
            end
            
            % 保存数据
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