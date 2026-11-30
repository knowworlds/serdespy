function bud = ea_budget(mf, nf, cfg)
%EA_BUDGET  Each source as its mean-square slicer error after the receiver FFE (/ f0^2).
%   Deterministic groups: theta' G theta - tr(G Sigma), with the group's waveform projected off
%   the gain / DC / phase directions the receiver adapts away. Noise: estimated variance times
%   the FFE noise gain. Residual ISI: fitted pulse through the FFE. Shares add up to 1/SNR.

LABELS = struct('rx_noise', 'RX 输入噪声 (VGA 之前)', 'dac_lane', 'TX DAC 交织失配', ...
  'thd', 'TX DAC 非线性 (THD)', 'rj', 'TX 边沿随机抖动', 'isi', '残余 ISI (均衡器长度受限)', ...
  'adc_lane', 'ADC 交织失配', 'adc_noise', 'ADC 热噪声', 'pj', '周期抖动 PJ (CDR 后残余)', ...
  'quant', 'ADC 量化噪声', 'rand_noise', 'RX+ADC 随机噪声 (未拆分)');
lay = mf.lay;
io = find(arrayfun(@(f) f.capture == cfg.budget.op_capture && f.phase == 0, mf.fits), 1);
f = mf.fits(io);
loc = mf.local{io};
K = lay.K; Ns = lay.Ns;
h = loc(1:K);
gn = f.aux.gn;
q = cfg.lsb^2 / 12;
s1 = mf.slope{io}.s1;
split = strcmp(nf.mode, 'split');

z0 = mean((f.aux.Dm.^2) * (s1.^2));
if split
  ac = f.cap.rx_noise_acov(:);
  Rn = nf.s_rx * mean(gn.^2) * ac;
  Rn(1) = Rn(1) + nf.s_adc + q + nf.s_rj * z0;
else
  Rn = nf.acov(:, io);
  Rn(1) = Rn(1) + q + nf.s_rj * z0;
end
eq = ea_ffe(h, f.kvec(1), f.cap.tx_ffe, f.cap.rx_ffe, cfg.rx.ffe_taps, cfg.rx.ffe_main, Rn);
w = eq.w; T = eq.T; f0 = eq.f0;
slicer = @(E) slice_err(E, w, T, f0);

nuis = [gn .* f.aux.y, ones(f.N, 1), gn .* f.aux.yq];
proj = @(E) E - nuis * (nuis \ E);
keys = {}; est = []; se = [];
th = mf.theta_shared;
groups = {'dac_lane', 'thd', 'adc_lane', 'pj'};
for gI = 1:numel(groups)
  g = groups{gI};
  if strcmp(g, 'pj')
    if ~mf.pj_on, continue; end
    cols = Ns + lay.lpj;
    gidx = Ns + (io - 1) * lay.Kl + lay.lpj;
    tg = loc(lay.lpj);
  else
    cols = find(strcmp(lay.group, g) & mf.smask);
    if isempty(cols), continue; end
    gidx = cols;
    tg = th(cols);
  end
  M = slicer(proj(f.J(:, cols)));
  G = (M' * M) / size(M, 1);
  S = mf.cov(gidx, gidx);
  c = tg' * G * tg - trace(G * S);
  v = 4 * tg' * G * S * G * tg + 2 * trace(G * S * G * S);
  keys{end + 1} = g; est(end + 1) = max(c, 0); se(end + 1) = sqrt(max(v, 0));
end

k_adc = (w' * w) / f0^2;
G1 = (f.aux.Dm .* s1') .* gn;
nz = f.N - T + 1;
acc = zeros(nz, K + T);
for t = 1:T
  rows = (T - t + 1):(T - t + nz);
  acc(:, t:t + K - 1) = acc(:, t:t + K - 1) + w(t) * G1(rows, :);
end
k_rj = mean(sum(acc.^2, 2)) / f0^2;
if split
  ac = zeros(T, 1);
  m = min(T, numel(f.cap.rx_noise_acov));
  ac(1:m) = f.cap.rx_noise_acov(1:m);
  k_rx = mean(gn.^2) * (w' * toeplitz(ac) * w) / f0^2;
  keys{end + 1} = 'rx_noise'; est(end + 1) = max(k_rx * nf.s_rx, 0); se(end + 1) = k_rx * sqrt(nf.cov(1, 1));
  keys{end + 1} = 'adc_noise'; est(end + 1) = max(k_adc * nf.s_adc, 0); se(end + 1) = k_adc * sqrt(nf.cov(2, 2));
  gains = struct('k_rx', k_rx, 'k_adc', k_adc, 'k_rj', k_rj);
else
  L = nf.lags;
  gl = zeros(L + 1, 1);
  for l = 0:min(L, T - 1)
    gl(l + 1) = (1 + (l > 0)) * (w(1:T - l)' * w(1 + l:T)) / f0^2;
  end
  ix = nf.i_acov(:, io);
  keys{end + 1} = 'rand_noise'; est(end + 1) = max(gl' * nf.acov(:, io), 0);
  se(end + 1) = sqrt(max(gl' * nf.cov(ix, ix) * gl, 0));
  gains = struct('k_noise', gl, 'k_adc', k_adc, 'k_rj', k_rj);
end
if any(strcmp(cfg.fit.impairments, 'rj'))
  keys{end + 1} = 'rj'; est(end + 1) = max(k_rj * nf.s_rj, 0); se(end + 1) = k_rj * sqrt(nf.cov(nf.i_rj, nf.i_rj));
end
keys{end + 1} = 'quant'; est(end + 1) = k_adc * q; se(end + 1) = 0;

tgt = f.IDX(1:nz, f.kvec == 0) - eq.dstar;
a = f.lev(tgt);
% The pulse is estimated, so its noise inflates the ISI; remove tr(G Sigma_h) as for the other groups.
Mh = slicer(f.u(f.IDX));
eh = Mh * h - a;
hix = Ns + (io - 1) * lay.Kl + lay.lh;
Sh = mf.cov(hix, hix);
Gh = (Mh' * Mh) / nz;
gh = Mh' * eh / nz;
keys{end + 1} = 'isi';
est(end + 1) = max(mean(eh.^2) - trace(Gh * Sh), 0);
se(end + 1) = sqrt(max(4 * gh' * Sh * gh + 2 * trace(Gh * Sh * Gh * Sh), 0));

zm = slicer(f.x);
Am = [a, ones(nz, 1)];
cf = Am \ zm;
measured = mean((zm - Am * cf).^2) / cf(1)^2;

bud = struct();
bud.keys = keys;
bud.labels = cellfun(@(k) LABELS.(k), keys, 'UniformOutput', false);
bud.est = est(:); bud.se = se(:);
bud.measured_mse = measured;
bud.eq = eq;
bud.gains = gains;
bud.op = io;
bud.share = 100 * bud.est / sum(bud.est);
bud.share_se = 100 * bud.se / sum(bud.est);
bud.snr_db = 10 * log10((5 / 9) / sum(bud.est));
bud.snr_measured_db = 10 * log10((5 / 9) / measured);
bud.significant = bud.est > 2 * bud.se | bud.se == 0;
end

function Z = slice_err(E, w, T, f0)
Z = filter(w, 1, E);
Z = Z(T:end, :) / f0;
end
