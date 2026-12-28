% MATLAB R2024b / MATLAB Online script to generate publication-quality figures
% from the Phase 0 & Phase 1 CSV results.
% Usage (from repo root):
%   matlab -batch "run('experiments/matlab/plot_all_results.m')"

clear; clc; close all;
outDir = fullfile('experiments', 'results', 'plots', 'matlab');
if ~exist(outDir, 'dir'), mkdir(outDir); end

set(0, 'DefaultAxesFontSize', 11);
set(0, 'DefaultAxesFontName', 'Arial');
set(0, 'DefaultLineLineWidth', 1.8);

%% 1. Phase 0: Rate-Distortion Curves (NMSE, SGCS, Rate vs Bit Budget)
p0File = fullfile('experiments', 'results', 'phase0_summary.csv');
if isfile(p0File)
    T0 = readtable(p0File);
    fig = figure('Position', [100 100 1350 400], 'Color', 'w');
    metrics = {'nmse_db_mean', 'sgcs_mean', 'rate_mean'};
    stds    = {'nmse_db_std',  'sgcs_std',  'rate_std'};
    ylabels = {'NMSE (dB) [lower is better]', 'SGCS [higher is better]', 'Achievable Rate (bps/Hz @ 10 dB)'};
    combos = {
        'two_sided_ai',        'umi_test',    'AI (UMi in-dist)',    '-o', [0.00 0.45 0.74];
        'two_sided_ai',        'uma_heldout', 'AI (UMa held-out)',   '-s', [0.85 0.33 0.10];
        'legacy_codebook_pmi', 'umi_test',    'Legacy Type-II (UMi)', '--^', [0.47 0.67 0.19];
        'legacy_codebook_pmi', 'uma_heldout', 'Legacy Type-II (UMa)', '--d', [0.49 0.18 0.56];
    };
    for m = 1:3
        subplot(1, 3, m); hold on; grid on; box on;
        for c = 1:size(combos, 1)
            idx = strcmp(T0.method, combos{c,1}) & strcmp(T0.split, combos{c,2});
            sub = sortrows(T0(idx, :), 'bit_budget');
            errorbar(sub.bit_budget, sub.(metrics{m}), sub.(stds{m}), combos{c,4}, ...
                'Color', combos{c,5}, 'DisplayName', combos{c,3}, 'MarkerFaceColor', combos{c,5});
        end
        if m == 3
            yline(3.4197, ':k', 'Genie UMi (3.42)', 'LineWidth', 1.4, 'LabelHorizontalAlignment', 'left');
        end
        set(gca, 'XScale', 'log', 'XTick', [16 32 64 128]);
        xlabel('Feedback Bit Budget B (bits)');
        ylabel(ylabels{m});
        if m == 1, legend('Location', 'southwest', 'FontSize', 9); end
    end
    sgtitle('Phase 0 Baseline: Two-Sided AI vs. Legacy Type-II (3GPP TR 38.901)', 'FontWeight', 'bold');
    exportgraphics(fig, fullfile(outDir, 'matlab_phase0_rd_curves.png'), 'Resolution', 200);
    close(fig);
end

%% 2. Phase 1: Fault Severity vs Achievable Rate & NMSE
p1File = fullfile('experiments', 'results', 'phase1_fault_campaign.csv');
if isfile(p1File)
    T1 = readtable(p1File);
    faults = {
        'latent_bit_error_independent', 'Independent BER';
        'latent_bit_error_burst',       'Burst BER (len=4)';
        'coarse_quantization',          'Dropped Bit Fraction';
        'stale_report_ped_1mps',        'Delay (slots @ 0.5 ms, 1 m/s)';
        'stale_report_veh_15mps',       'Delay (slots @ 0.5 ms, 15 m/s)';
        'distribution_shift_awgn',      'Input Pilot SNR (dB)';
    };
    fig = figure('Position', [80 80 1400 780], 'Color', 'w');
    budgets = [16 32 64 128];
    colors  = lines(4);
    for f = 1:size(faults, 1)
        subplot(2, 3, f); hold on; grid on; box on;
        subF = T1(strcmp(T1.fault_type, faults{f,1}), :);
        subF.sev_num = str2double(string(subF.severity));
        for bi = 1:4
            b = budgets(bi);
            ai = groupsummary(subF(strcmp(subF.method,'two_sided_ai') & subF.bit_budget==b, :), 'sev_num', 'mean', 'rate_bps_hz');
            lg = groupsummary(subF(strcmp(subF.method,'legacy_codebook_pmi') & subF.bit_budget==b, :), 'sev_num', 'mean', 'rate_bps_hz');
            ai = sortrows(ai, 'sev_num'); lg = sortrows(lg, 'sev_num');
            plot(ai.sev_num, ai.mean_rate_bps_hz, '-o', 'Color', colors(bi,:), 'DisplayName', sprintf('AI B=%d', b));
            plot(lg.sev_num, lg.mean_rate_bps_hz, '--x', 'Color', colors(bi,:), 'HandleVisibility', 'off');
        end
        xlabel(faults{f,2}); ylabel('Rate (bps/Hz)');
        title(strrep(faults{f,1}, '_', ' '));
        if f == 1, legend('Location', 'southwest', 'FontSize', 8); end
        if contains(faults{f,1}, 'awgn'), set(gca, 'XDir', 'reverse'); end
    end
    sgtitle('Phase 1 Fault Campaign: Achievable Rate vs. Fault Severity (Solid=AI, Dashed=Legacy)', 'FontWeight', 'bold');
    exportgraphics(fig, fullfile(outDir, 'matlab_phase1_rate_panel.png'), 'Resolution', 200);
    close(fig);
end

fprintf('MATLAB plots saved to %s\n', outDir);
