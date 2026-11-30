function ea_report(res)
%EA_REPORT  Print ranking, parameter table (+- sigma), per-lane mismatch, aliases, validation.

cfg = res.cfg;
bud = res.budget;
val = res.validation;
line = repmat('=', 1, 84);
fprintf('%s\n%s\n', line, cfg.name);
for i = 1:numel(res.sync)
  s = res.sync(i);
  where = sprintf('相对起点 D=%d', s.D);
  if ~isnan(s.m_abs1), where = sprintf('PRBS 起点 m=%d', s.m_abs1); end
  fprintf('同步 %-s: %s %s/%s · 递推通过率 %.4f · %s · 判决错 %d/%d · 线性解释 %.1f%%\n', ...
          pad(res.fit_names{i}, 16), cfg.pattern.type, s.mapping, s.polarity, s.rate, where, ...
          s.sym_errors, s.n_checked, 100 * res.linear_r2(i));
  if ~isempty(s.pol_note), fprintf('    注意: %s\n', s.pol_note); end
end
eq = bud.eq;
if eq.user, how = '芯片给定抽头'; else, how = 'MMSE 设计 (由估计脉冲和噪声)'; end
fprintf('均衡器: %d 抽头 FFE, %s · 预算工作点: %s\n', eq.T, how, res.fit_names{bud.op});
sl = res.mean.slope{bud.op}.info;
if strcmp(sl.mode, 'file')
  fprintf('脉冲斜率: 响应文件形状 (与数据估计脉冲的一致性 R² = %.5f, 延迟 %.3f UI)\n', sl.r2, sl.delay);
else
  fprintf(['脉冲斜率: bandlimited (只用数据). 注意: 每 UI 1 个样点时时序类参数 (mUI) 的绝对刻度\n' ...
           '          依赖这个假设, 可能偏小 ~20%%; 给 response_file 可消除 (见使用说明)\n']);
end
pj = res.mean.pj_info;
if res.mean.pj_on
  fprintf('PJ: %.6f 周期/UI = %.3f GHz (峰值/中位数 %.0f)\n', res.mean.pj_freq, res.mean.pj_freq * cfg.baud / 1e9, pj.peak_ratio);
elseif any(strcmp(cfg.fit.impairments, 'pj'))
  fprintf('PJ: 未检测到显著谱峰 (峰值/中位数 %.1f < 30), 不拟合\n', pj.peak_ratio);
end
tr_txt = '';
if val.on
  tr_txt = sprintf(' · 消融真值合计 %.2f dB', 10 * log10((5 / 9) / sum(val.truth_mse)));
end
fprintf('均衡后 SNR: 实测 %.2f dB · 预算合计 %.2f dB%s\n', bud.snr_measured_db, bud.snr_db, tr_txt);
fprintf('   实测 - 预算 = %+.2f dB (幅度压缩、削顶、未建模误差都在这里)\n', bud.snr_db - bud.snr_measured_db);
[~, order] = sort(bud.share, 'descend');
fprintf('最大误差来源: %s %.1f%%\n', bud.labels{order(1)}, bud.share(order(1)));
fprintf('联合拟合 · %d 个 (采集×相位) · 单次采集 %s 的混淆方向 %d 个\n', numel(res.sync), res.fit_names{bud.op}, res.ident.n_alias);
fprintf('计时: 读入+同步 %.2f s · 分析 %.2f s\n', res.timing.prepare_s, res.timing.analyze_s);

fprintf('%s\n', repmat('-', 1, 84));
hdr = sprintf('%2s %s%s%s', '#', pad('来源', 30), lpad('估计 %', 9), lpad('± σ', 8));
if val.on, hdr = [hdr, lpad('真值 %', 9), lpad('真值名次', 10)]; end
fprintf('%s  标记\n', hdr);
if val.on
  [~, ot] = sort(val.truth_share, 'descend');
end
for r = 1:numel(order)
  i = order(r);
  flags = '';
  if ~bud.significant(i), flags = [flags '不显著 ']; end
  if bud.flagged(i), flags = [flags '△']; end
  fprintf('%2d %s%9.2f%8.2f', r, pad(bud.labels{i}, 30), bud.share(i), bud.share_se(i));
  if val.on, fprintf('%9.2f%10d', val.truth_share(i), find(ot == i)); end
  fprintf('  %s\n', flags);
end
fprintf('   (△ = 单次采集里与别的来源混淆, 需要多次采集才可分; 不显著 = 估计 < 2σ)\n');

fprintf('%s\n', repmat('-', 1, 84));
fprintf('%s%s%s', pad('参数', 34), lpad('估计', 14), lpad('± σ', 12));
if val.on, fprintf('%s%s', lpad('真值', 12), lpad('z', 8)); end
fprintf('  单位\n');
for i = 1:numel(res.params)
  p = res.params(i);
  sv = '—'; if ~isnan(p.se), sv = sprintf(p.fmt, p.se); end
  fprintf('%s%14s%s', pad(p.label, 34), sprintf(p.fmt, p.est), lpad(sv, 12));
  if val.on
    tv = '—'; if ~isnan(p.truth), tv = sprintf(p.fmt, p.truth); end
    zv = '—'; if ~isnan(p.z), zv = sprintf('%+.2f', p.z); end
    fprintf('%s%8s', lpad(tv, 12), zv);
  end
  fprintf('  %s\n', p.unit);
end

fprintf('%s\n逐路失配 (估计 ± σ%s)\n', repmat('-', 1, 84), ternary(val.on, ' [真值]', ''));
for L = res.lanes
  if ~L.on, continue; end
  fprintf('  %s\n', L.title);
  s = '';
  for j = 1:numel(L.est)
    s = [s sprintf('   %d: %+7.3f ± %.3f', j - 1, L.est(j), L.se(j))]; %#ok<AGROW>
    if val.on, s = [s sprintf(' [%+.3f]', L.truth(j))]; end %#ok<AGROW>
    if mod(j, 4) == 0, fprintf('%s\n', s); s = ''; end
  end
  if ~isempty(s), fprintf('%s\n', s); end
end

id = res.ident;
fprintf('%s\n混淆 (单次采集 %s, 归一化 Fisher 特征值 < %.0e):\n', repmat('-', 1, 84), res.fit_names{id.op}, id.tol);
for a = id.aliases
  fprintf('  λ=%.2e  组: %s  主要载荷: %s\n', a.eig, strjoin(a.groups, ', '), strjoin(a.loadings, ', '));
end
if strcmp(res.noise.mode, 'split')
  fprintf('  噪声: 单次采集 RX/ADC 噪声估计相关系数 %+.3f, 联合 %+.3f\n', id.noise_corr_single(id.op), id.noise_corr_joint);
else
  fprintf('  噪声: 未给 rx_noise_acov, RX 与 ADC 噪声按合计报告 (拆分方法见使用说明)\n');
end
mins = cellfun(@min, id.eig_single);
fprintf('  联合 Fisher 最小特征值 %.2e; 单次: %s\n', min(id.eig_joint), ...
        strjoin(arrayfun(@(i) sprintf('%s %.1e', first_word(res.fit_names{i}), mins(i)), 1:numel(mins), 'UniformOutput', false), ', '));
if ~isempty(res.dac_search)
  for d = res.dac_search
    fprintf('  DAC 路号自动搜索: %s → dac_phase = %d\n', cfg.captures(d.capture).name, d.best);
  end
end

if val.on
  zl = [];
  for L = res.lanes
    if L.on, zl = [zl; (L.est - L.truth) ./ L.se]; end %#ok<AGROW>
  end
  zt = [res.params.z]; zt = zt(~isnan(zt));
  fprintf('%s\n验证 (仿真真值):\n', repmat('-', 1, 84));
  fprintf('  逐路 z (%d 个): rms %.2f · |z|<2 占 %.0f%% · max |z| %.2f\n', numel(zl), sqrt(mean(zl.^2)), ...
          100 * mean(abs(zl) < 2), max(abs(zl)));
  fprintf('  参数表 z (%d 个): rms %.2f · |z|<2 占 %.0f%%\n', numel(zt), sqrt(mean(zt.^2)), 100 * mean(abs(zt) < 2));
  [~, ot] = sort(val.truth_share, 'descend');
  n8 = min(8, numel(order));
  fprintf('  排名: 前 %d 顺序与消融真值相同 = %d · 第一名相同 = %d\n', n8, isequal(order(1:n8), ot(1:n8)), order(1) == ot(1));
  ea_compare_python(res);
end
fprintf('%s\n', line);
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end

function w = first_word(s)
w = strtok(s);
end

function s = lpad(s, width)
s = [repmat(' ', 1, max(0, width - ea_strwidth(s))) s];
end

function s = pad(s, width)
s = [s repmat(' ', 1, max(0, width - ea_strwidth(s)))];
end
