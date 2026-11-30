function [lanes, rows] = ea_tables(mf, nf, cfg, truth)
%EA_TABLES  Per-lane mismatch (estimate, se, optional truth) and the parameter table.
%   rms rows: sqrt(mean(est^2) - tr(Cov)/W) (noise bias removed), se by the delta method.

if nargin < 4, truth = []; end
lay = mf.lay;
W = cfg.adc.interleave; Wt = cfg.dac.interleave;
BW = ea_contrast_basis(W, cfg.adc.lane_classes); BT = ea_contrast_basis(Wt);
th = mf.theta_shared;
C = mf.cov;
L = cfg.lsb;
spec = {
  'adc_off',  lay.sO, BW, 1 / L, 'LSB', 'adc_off_lsb',  'adc_offset', 'ADC 偏移 (LSB)'
  'adc_gain', lay.sG, BW, 100,   '%',   'adc_gain_pct', 'adc_gain',   'ADC 增益 (%)'
  'adc_skew', lay.sD, BW, 1e3,   'mUI', 'adc_skew_mui', 'adc_skew',   'ADC 时序 (mUI)'
  'dac_off',  lay.so, BT, 100,   '%',   'dac_off_pct',  'dac_offset', 'DAC 偏移 (%)'
  'dac_gain', lay.sg, BT, 100,   '%',   'dac_gain_pct', 'dac_gain',   'DAC 增益 (%)'
  'dac_skew', lay.st, BT, 1e3,   'mUI', 'dac_skew_mui', 'dac_skew',   'DAC 时序 (mUI)'};
lanes = struct('key', {}, 'title', {}, 'est', {}, 'se', {}, 'cov', {}, 'truth', {}, 'unit', {}, 'on', {});
for s = 1:size(spec, 1)
  [key, ix, B, scale, unit, tf, imp, title] = spec{s, :};
  on = any(strcmp(cfg.fit.impairments, imp)) && ~isempty(ix);
  est = B * th(ix) * scale;
  cv = B * C(ix, ix) * B' * scale^2;
  tr = nan(size(est));
  if ~isempty(truth) && isfield(truth, tf), tr = truth.(tf)(:); tr = B * (B' * tr); end
  lanes(end + 1) = struct('key', key, 'title', title, 'est', est, 'se', sqrt(max(diag(cv), 0)), ...
                          'cov', cv, 'truth', tr, 'unit', unit, 'on', on);
end

rows = struct('key', {}, 'section', {}, 'label', {}, 'est', {}, 'se', {}, 'truth', {}, 'z', {}, 'unit', {}, 'fmt', {});
tv = @(f) tval(truth, f);
se_all = sqrt(max(diag(C), 0));
if any(strcmp(cfg.fit.impairments, 'thd'))
  rows = add(rows, 'a2', 'TX', 'TX DAC 二阶 a2', th(lay.a2), se_all(lay.a2), tv('a2'), '', '%.4f');
  rows = add(rows, 'a3', 'TX', 'a3 三阶压缩', th(lay.a3), se_all(lay.a3), tv('a3'), '', '%.4f');
end
for pair = {{'dac_gain', 'DAC 各路增益误差 rms'}, {'dac_skew', 'DAC 边沿时序偏差 rms'}, {'dac_off', 'DAC 各路偏移 rms'}}
  Ln = lanes(strcmp({lanes.key}, pair{1}{1}));
  if ~Ln.on, continue; end
  [r, s] = rms_se(Ln.est, Ln.cov);
  fmt = '%.2f'; if strcmp(Ln.unit, '%'), fmt = '%.4f'; end
  rows = add(rows, [pair{1}{1} '_rms'], 'TX', pair{1}{2}, r, s, sqrt(mean(Ln.truth.^2)), Ln.unit, fmt);
end
if any(strcmp(cfg.fit.impairments, 'rj'))
  rj = sqrt(max(nf.s_rj, 0));
  rows = add(rows, 'rj', '时钟', 'TX 边沿随机抖动', rj * 1e3, sqrt(nf.cov(nf.i_rj, nf.i_rj)) / (2 * max(rj, eps)) * 1e3, ...
             tv('rj_mui'), 'mUI rms', '%.3f');
end
if mf.pj_on
  amps = []; vars = [];
  for i = 1:numel(mf.fits)
    g = mf.lay.Ns + (i - 1) * lay.Kl + lay.lpj;
    t2 = mf.local{i}(lay.lpj);
    a = norm(t2);
    u = t2 / a;
    amps(end + 1) = a; vars(end + 1) = u' * C(g, g) * u;
  end
  wts = 1 ./ vars;
  rows = add(rows, 'pj_amp', '时钟', '周期抖动 PJ 幅度', sum(wts .* amps) / sum(wts) * 1e3, 1e3 / sqrt(sum(wts)), ...
             tv('pj_mui'), 'mUI', '%.3f');
  rows = add(rows, 'pj_freq', '时钟', 'PJ 频率 (扫描峰值)', mf.pj_freq, NaN, tv('pj_freq'), 'cyc/UI', '%.5f');
end
if strcmp(nf.mode, 'split')
  rx = sqrt(max(nf.s_rx, 0));
  rows = add(rows, 'rx_noise', 'RX', 'RX 输入噪声', rx * 1e3, sqrt(nf.cov(1, 1)) / (2 * max(rx, eps)) * 1e3, ...
             tv('rx_noise_mv'), 'mV rms', '%.3f');
  ad = sqrt(max(nf.s_adc, 0));
  rows = add(rows, 'adc_noise', 'ADC', 'ADC 热噪声', ad / L, sqrt(nf.cov(2, 2)) / (2 * max(ad, eps)) / L, ...
             tv('adc_noise_lsb'), 'LSB rms', '%.3f');
else
  io = find(arrayfun(@(f) f.capture == cfg.budget.op_capture && f.phase == 0, mf.fits), 1);
  a0 = nf.acov(1, io); i0 = nf.i_acov(1, io);
  sg = sqrt(max(a0, 0));
  rows = add(rows, 'rand_noise', 'RX+ADC', 'RX+ADC 随机噪声 (ADC 处, 未拆分)', sg / L, sqrt(nf.cov(i0, i0)) / (2 * max(sg, eps)) / L, ...
             NaN, 'LSB rms', '%.3f');
  rho = nf.acov(2, io) / a0;
  rows = add(rows, 'rand_rho1', 'RX+ADC', '  相邻样点相关系数 ρ1', rho, NaN, NaN, '', '%.3f');
end
for pair = {{'adc_off', 'ADC 各路偏移 rms'}, {'adc_gain', 'ADC 各路增益 rms'}, {'adc_skew', 'ADC 各路时序 rms'}}
  Ln = lanes(strcmp({lanes.key}, pair{1}{1}));
  if ~Ln.on, continue; end
  [r, s] = rms_se(Ln.est, Ln.cov);
  rows = add(rows, [pair{1}{1} '_rms'], 'ADC', pair{1}{2}, r, s, sqrt(mean(Ln.truth.^2)), Ln.unit, '%.3f');
end
end

function rows = add(rows, key, sec, label, est, se, tr, unit, fmt)
z = (est - tr) / se;
rows(end + 1) = struct('key', key, 'section', sec, 'label', label, 'est', est, 'se', se, 'truth', tr, 'z', z, ...
                       'unit', unit, 'fmt', fmt);
end

function v = tval(truth, f)
v = NaN;
if ~isempty(truth) && isfield(truth, f), v = double(truth.(f)); end
end

function [r, s] = rms_se(est, cv)
w = numel(est);
m2 = mean(est.^2) - trace(cv) / w;
r = sqrt(max(m2, 0));
g = est / (w * max(r, 1e-12));
s = sqrt(g' * cv * g);
end
