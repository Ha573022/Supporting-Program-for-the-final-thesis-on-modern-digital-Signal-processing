
clear;clc;
set(0,'DefaultFigureColor','w');
LineWidth=1.5;
MarkerSize=8;
close all;figure; % 创建新窗口
%% Hard decison without equalization
load Hard_decision_without_equalization.mat
semilogy(config.EbN0_dB_range, ber_flat_hard_L32, '-v', ...
    'Color',[9,115,185]/255, 'LineWidth',LineWidth, 'MarkerSize', MarkerSize,'DisplayName','Hard decision without equalization');
hold on
%% Hard decison with equalizationA
load Hard_decision_with_equalizationA.mat
semilogy(config.EbN0_dB_range, ber_equalization_A, '-', ...
    'Marker','square',...
    'Color',[215,83,39]/255, 'LineWidth',LineWidth, 'MarkerSize', MarkerSize,'DisplayName','Hard decision with equalizationA');
%% Hard decison with equalizationB
load Hard_decision_with_equalizationB.mat
semilogy(config.EbN0_dB_range, ber_equalization_B, '-x', ...
    'Color',[236,176,31]/255, 'LineWidth',LineWidth, 'MarkerSize', MarkerSize,'DisplayName','Hard decision with equalizationB');

%% Hard decison with equalizatioC
load Hard_decision_with_equalizationC.mat
semilogy(config.EbN0_dB_range, ber_equalization_C, '-', ...
    'Marker','diamond',...
    'Color',[127,47,141]/255, 'LineWidth',LineWidth, 'MarkerSize', MarkerSize,'DisplayName','Hard decision with equalizationC');

%% The proposed
path=".\Fig3b_BPSK_Hamming_FlatFading_text.txt";

[x,y]=deal_data(path);
semilogy(x, y, '-o','Color',[118,172,66]/255, 'LineWidth',LineWidth, 'MarkerSize', MarkerSize,'DisplayName','The proposed');


%% 修饰
legend('Location', 'SouthWest', 'FontSize', 12, 'FontName', 'Times New Roman');
grid on;      
box on;      

xlabel('Eb/N0 (dB)', 'FontSize', 14, 'FontName', 'Times New Roman');
ylabel('BER', 'FontSize', 14, 'FontName', 'Times New Roman');

xlim([0 8]);
ylim([1e-4 1]); 

set(gca, 'XTick', 0:1:8);             % X轴刻度步长为 1
set(gca, 'YTick', 10.^(-6:1:0));     % Y轴刻度为 10^-6 到 10^-1
set(gca,'MinorGridLineStyle','--');
function [xx,yy]=deal_data(path)
data=fileread(path);
data=splitlines(data);
data=data(2:end-1);
data=split(data,',');
xx=double(string(data(:,1)));
yy=double(string(data(:,2)));
end
