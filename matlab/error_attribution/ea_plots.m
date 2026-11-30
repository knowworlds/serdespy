function paths = ea_plots(res, mf, nf)
%EA_PLOTS  Ranking, per-lane mismatch, parameter table, code density, identifiability, pulses.
%   PNG files in cfg.output.dir. Uses only base graphics (MATLAB and Octave).

cfg = res.cfg;
if exist('OCTAVE_VERSION', 'builtin') && isempty(getenv('DISPLAY')) && isempty(getenv('QT_QPA_PLATFORM'))
  setenv('QT_QPA_PLATFORM', 'offscreen');
end
out = cfg.output.dir;
if isempty(out), out = '.'; end
font = cfg.output.font;
if isempty(font)
  if exist('OCTAVE_VERSION', 'builtin'), font = 'WenQuanYi Micro Hei'; else, font = get(0, 'DefaultAxesFontName'); end
end
old = {get(0, 'DefaultAxesFontName'), get(0, 'DefaultTextFontName')};
set(0, 'DefaultAxesFontName', font, 'DefaultTextFontName', font);
cleaner = onCleanup(@() set(0, 'DefaultAxesFontName', old{1}, 'DefaultTextFontName', old{2}));
C = struct('ink', [23 33 46] / 255, 'muted', [85 99 122] / 255, 'grid', [217 224 233] / 255, ...
           'purple', [109 75 196] / 255, 'plight', [203 189 240] / 255, 'green', [46 158 106] / 255, ...
           'orange', [217 130 43] / 255, 'blue', [159 183 214] / 255);
paths = struct();
paths.ranking = fullfile(out, 'attribution_ranking.png');
plot_ranking(res, C, paths.ranking);
paths.lanes = fullfile(out, 'attribution_lanes.png');
plot_lanes(res, C, paths.lanes);
paths.params = fullfile(out, 'attribution_params.png');
plot_params(res, C, paths.params);
paths.code_density = fullfile(out, 'attribution_code_density.png');
plot_density(res, mf, nf, C, paths.code_density);
paths.identifiability = fullfile(out, 'attribution_identifiability.png');
plot_ident(res, C, paths.identifiability);
paths.pulses = fullfile(out, 'attribution_pulses.png');
plot_pulses(res, mf, C, paths.pulses);
if cfg.output.verbose
  f = fieldnames(paths);
  for i = 1:numel(f), fprintf('图: %s\n', paths.(f{i})); end
end
end

function fig = newfig(w, h)
fig = figure('visible', 'off', 'color', 'w', 'units', 'pixels', 'position', [0 0 w h], ...
             'paperpositionmode', 'auto');
end

function save_png(fig, path)
print(fig, '-dpng', '-r110', path);
close(fig);
end

function style(ax, C)
set(ax, 'box', 'off', 'xcolor', C.muted, 'ycolor', C.muted, 'fontsize', 9, 'tickdir', 'out');
end

function plot_ranking(res, C, path)
bud = res.budget;
val = res.validation;
[~, order] = sort(bud.share, 'descend');
order = order(1:min(8, end));
n = numel(order);
fig = newfig(900, 520);
ax = axes('position', [0.30 0.12 0.62 0.74]);
hold(ax, 'on');
xmax = max(bud.share(order) + bud.share_se(order));
if val.on, xmax = max(xmax, max(val.truth_share(order))); end
for r = 1:n
  i = order(r);
  y = n - r + 1;
  col = C.purple; if ~bud.significant(i), col = C.plight; end
  patch(ax, [0 bud.share(i) bud.share(i) 0], y + [-0.31 -0.31 0.31 0.31], col, 'edgecolor', 'none');
  if bud.share_se(i) > 0
    line(ax, bud.share(i) + [-1 1] * bud.share_se(i), [y y], 'color', C.ink, 'linewidth', 0.9);
  end
  xt = bud.share(i) + bud.share_se(i);
  if val.on && ~isnan(val.truth_share(i))
    line(ax, [1 1] * val.truth_share(i), y + [-0.38 0.38], 'color', 'k', 'linewidth', 2);
    xt = max(xt, val.truth_share(i));
  end
  tri = ''; if bud.flagged(i), tri = ' △'; end
  text(xt + 0.01 * xmax, y, sprintf('%.1f%s', bud.share(i), tri), 'fontsize', 9, 'color', C.ink, ...
       'verticalalignment', 'middle', 'parent', ax);
end
set(ax, 'ytick', 1:n, 'yticklabel', bud.labels(order(end:-1:1)), 'ylim', [0.4 n + 0.6], 'xlim', [0 xmax * 1.15]);
xlabel(ax, '占总误差 %');
style(ax, C);
leg = '紫 = 由 ADC 码估计 ± σ · 浅色 = 不显著 · △ = 单次采集有混淆';
if val.on, leg = [leg ' · 黑竖线 = 仿真消融真值']; end
annotation(fig, 'textbox', [0.02 0.90 0.96 0.09], 'string', {'误差来源排名 (前 8)', leg}, ...
           'edgecolor', 'none', 'fontsize', 10, 'color', C.ink);
save_png(fig, path);
end

function plot_lanes(res, C, path)
fig = newfig(1150, 600);
L = res.lanes;
for s = 1:numel(L)
  ax = subplot(2, 3, s);
  hold(ax, 'on');
  Ls = L(s);
  col = C.green; if strncmp(Ls.key, 'dac', 3), col = C.orange; end
  x = 0:numel(Ls.est) - 1;
  if Ls.on
    bar(ax, x, Ls.est, 0.62, 'facecolor', col, 'edgecolor', 'none');
    for j = 1:numel(x)
      line(ax, [x(j) x(j)], Ls.est(j) + [-1 1] * Ls.se(j), 'color', C.ink, 'linewidth', 0.9);
      if ~isnan(Ls.truth(j))
        line(ax, x(j) + [-0.36 0.36], [1 1] * Ls.truth(j), 'color', 'k', 'linewidth', 2);
      end
    end
  else
    text(0.5, 0.5, '未拟合', 'units', 'normalized', 'horizontalalignment', 'center', 'parent', ax);
  end
  line(ax, [-0.6 numel(x) - 0.4], [0 0], 'color', C.grid);
  set(ax, 'xtick', x, 'xlim', [-0.6 numel(x) - 0.4]);
  title(ax, Ls.title, 'fontsize', 10, 'color', C.ink);
  style(ax, C);
end
txt = sprintf(['交织失配 (逐路) · 绿 = ADC (采样序号 n mod %d) · 橙 = DAC (符号序号 m mod %d, 经信道记忆才能与 ADC 区分) · ' ...
               '误差棒 = σ'], res.cfg.adc.interleave, res.cfg.dac.interleave);
if res.validation.on, txt = [txt ' · 黑线 = 仿真真值']; end
annotation(fig, 'textbox', [0.01 0.955 0.98 0.045], 'string', txt, 'edgecolor', 'none', 'fontsize', 9, 'color', C.ink);
save_png(fig, path);
end

function plot_params(res, C, path)
rows = res.params;
val = res.validation.on;
n = numel(rows);
fig = newfig(1000, 40 + 26 * (n + 2));
ax = axes('position', [0 0 1 1], 'visible', 'off', 'xlim', [0 1], 'ylim', [0 n + 2]);
hold(ax, 'on');
cols = [0.01 0.08 0.40 0.66 0.80 0.92];
hdr = {'', '参数', '估计 ± σ', '真值', '单位', 'z'};
if ~val, hdr{4} = ''; hdr{6} = ''; end
for j = 1:numel(hdr)
  text(cols(j), n + 1, hdr{j}, 'fontsize', 9, 'color', C.muted, 'parent', ax);
end
text(0.01, n + 1.75, '参数估计', 'fontsize', 12, 'color', C.ink, 'parent', ax);
for i = 1:n
  p = rows(i);
  y = n + 1 - i;
  sv = '—'; if ~isnan(p.se), sv = sprintf(p.fmt, p.se); end
  cells = {p.section, p.label, [sprintf(p.fmt, p.est) ' ± ' sv], '', p.unit, ''};
  if val
    if ~isnan(p.truth), cells{4} = sprintf(p.fmt, p.truth); else, cells{4} = '—'; end
    if ~isnan(p.z)
      cells{6} = sprintf('%+.2f', p.z);
      bg = [229 244 236] / 255; if abs(p.z) >= 2, bg = [253 226 225] / 255; end
      patch(ax, [0.905 0.99 0.99 0.905], y + [-0.42 -0.42 0.42 0.42], bg, 'edgecolor', 'none');
    end
  end
  line(ax, [0 1], [y y] - 0.5, 'color', C.grid);
  for j = 1:numel(cells)
    text(cols(j), y, cells{j}, 'fontsize', 9, 'color', C.ink, 'parent', ax);
  end
end
save_png(fig, path);
end

function plot_density(res, mf, nf, C, path)
cfg = res.cfg;
io = res.budget.op;
f = mf.fits(io);
lsb = cfg.lsb;
codes = round(f.x / lsb);
edges = (cfg.code_min:cfg.code_max)';
meas = accumarray(codes - cfg.code_min + 1, 1, [numel(edges), 1]);
s1 = mf.slope{io}.s1;
gn = f.aux.gn;
z0 = (f.aux.Dm.^2) * (s1.^2);
if strcmp(nf.mode, 'split')
  v = nf.s_rx * f.cap.rx_noise_acov(1) * gn.^2 + nf.s_adc + nf.s_rj * gn.^2 .* z0;
else
  v = nf.acov(1, io) + nf.s_rj * gn.^2 .* z0;
end
xh = f.x - f.r;
reps = 16;
model = zeros(numel(edges), 1);
state = randn('state'); randn('state', 5);
for k = 1:reps
  sim = round((xh + randn(size(xh)) .* sqrt(max(v, 0))) / lsb);
  sim = min(max(sim, cfg.code_min), cfg.code_max);
  model = model + accumarray(sim - cfg.code_min + 1, 1, [numel(edges), 1]);
end
randn('state', state);
model = model / reps;
fig = newfig(950, 520);
ax = axes('position', [0.08 0.40 0.88 0.50]);
hold(ax, 'on');
bar(ax, edges, meas, 1, 'facecolor', C.blue, 'edgecolor', 'none');
plot(ax, edges, model, 'color', C.purple, 'linewidth', 1.2);
lo = max(cfg.code_min, min(codes) - 5); hi = min(cfg.code_max, max(codes) + 5);
set(ax, 'xlim', [lo hi], 'xticklabel', {});
ylabel(ax, '计数');
legend(ax, {sprintf('实测 ADC 码 (%s)', f.name), '模型: 拟合均值 + 估计噪声'}, 'location', 'northeast');
legend(ax, 'boxoff');
title(ax, '码密度', 'fontsize', 12, 'color', C.ink);
style(ax, C);
ax2 = axes('position', [0.08 0.10 0.88 0.24]);
hold(ax2, 'on');
zr = (meas - model) ./ sqrt(max(model, 1));
bar(ax2, edges, zr, 1, 'facecolor', C.muted, 'edgecolor', 'none');
line(ax2, [lo hi], [2 2], 'color', C.grid); line(ax2, [lo hi], [-2 -2], 'color', C.grid);
set(ax2, 'xlim', [lo hi]);
ylabel(ax2, '残差 / √N'); xlabel(ax2, 'ADC 码');
style(ax2, C);
save_png(fig, path);
end

function plot_ident(res, C, path)
id = res.ident;
fig = newfig(900, 460);
ax = axes('position', [0.10 0.13 0.86 0.75]);
cols = [43 108 176; 46 158 106; 217 130 43; 184 50 128; 120 120 120; 60 60 200] / 255;
hold(ax, 'on');
names = {};
hl = zeros(numel(id.eig_single) + 1, 1);
for i = 1:numel(id.eig_single)
  w = max(id.eig_single{i}, 1e-12);
  hl(i) = semilogy(ax, 0:numel(w) - 1, w, '-o', 'markersize', 2, 'linewidth', 1, 'color', cols(mod(i - 1, 6) + 1, :));
  names{end + 1} = ['单次采集 ' res.fit_names{i}]; %#ok<AGROW>
end
wj = max(id.eig_joint, 1e-12);
hl(end) = semilogy(ax, 0:numel(wj) - 1, wj, 'k.-', 'markersize', 4, 'linewidth', 1.2);
names{end + 1} = sprintf('联合 %d 个', numel(id.eig_single));
line(ax, [0 numel(wj)], [1 1] * id.tol, 'color', [197 48 48] / 255, 'linestyle', '--');
set(ax, 'yscale', 'log');
ylim(ax, [1e-12 10]);
xlabel(ax, '特征值序号 (升序)'); ylabel(ax, '归一化 Fisher 信息特征值');
legend(hl, names, 'location', 'southeast'); legend(ax, 'boxoff');
title(ax, sprintf('可辨识性: 单次采集有 %d 个混淆 (虚线 = 阈值 %.0e), 联合最小 %.1e', id.n_alias, id.tol, min(id.eig_joint)), ...
      'fontsize', 11, 'color', C.ink);
style(ax, C);
save_png(fig, path);
end

function plot_pulses(res, mf, C, path)
fig = newfig(950, 460);
ax = axes('position', [0.08 0.13 0.88 0.75]);
hold(ax, 'on');
cols = [43 108 176; 46 158 106; 217 130 43; 184 50 128; 120 120 120; 60 60 200] / 255;
k = res.mean.kvec;
lay = mf.lay;
hl = zeros(numel(mf.fits), 1);
for i = 1:numel(mf.fits)
  h = mf.local{i}(1:lay.K);
  ix = lay.Ns + (i - 1) * lay.Kl + lay.lh;
  se = sqrt(max(diag(mf.cov(ix, ix)), 0));
  c = cols(mod(i - 1, 6) + 1, :);
  hl(i) = plot(ax, k, h, '.-', 'color', c, 'markersize', 6);
  for j = 1:numel(k)
    line(ax, [k(j) k(j)], h(j) + [-2 2] * se(j), 'color', c);
  end
end
line(ax, [k(1) k(end)], [0 0], 'color', C.grid);
legend(hl, res.fit_names, 'location', 'northeast'); legend(ax, 'boxoff');
xlabel(ax, '游标 k (UI, 0 = 主游标)'); ylabel(ax, '脉冲响应 h(k) (FS / DAC 电平)');
title(ax, '由 ADC 码 + 已知 PRBS 估计的脉冲响应 (误差棒 ±2σ)', 'fontsize', 11, 'color', C.ink);
style(ax, C);
save_png(fig, path);
end
