function resp = ea_response_from_sweep(cfg, out_file)
%EA_RESPONSE_FROM_SWEEP  Build a response_file from captures taken at known CDR / PI phase offsets.
%   cfg is a normal config whose captures are the sweep points of ONE analog setting, plus
%   cfg.sweep.phase_ui(c) = sampling phase offset of capture c in UI (e.g. (0:15)/16, from the PI step).
%   Each capture gives the baud-spaced pulse P(k + phase); interleaving them gives P(t) on a fine
%   grid, and S(t) = sum_i P(t - i). The result fixes the slope shape (response.slope = 'file').
%
%   resp = ea_response_from_sweep(cfg, 'response_A.mat')

cfg = ea_check_config(cfg);
if ~isfield(cfg, 'sweep') || ~isfield(cfg.sweep, 'phase_ui') || numel(cfg.sweep.phase_ui) ~= numel(cfg.captures)
  error('ea:config', 'cfg.sweep.phase_ui 需要给出每次扫描采集的相位偏移 (UI), 个数与 captures 相同');
end
if cfg.samples_per_ui ~= 1
  error('ea:config', '相位扫描只支持 samples_per_ui = 1');
end
ph = cfg.sweep.phase_ui(:);
fits = ea_prepare(cfg);
K = fits(1).K; kvec = fits(1).kvec;
H = zeros(K, numel(fits));
for i = 1:numel(fits)
  f = fits(i);
  V = f.u(f.IDX);
  c = [V, ones(f.N, 1)] \ f.x;
  H(:, i) = c(1:K);
end
[ph, order] = sort(mod(ph, 1));
H = H(:, order);
% Each capture picks its own main cursor; undo integer-UI jumps by continuity in phase.
shift = zeros(numel(ph), 1);
for i = 2:numel(ph)
  best = Inf;
  for s = -2:2
    e = sum((circshift(H(:, i), s) - H(:, i - 1)).^2);
    if e < best, best = e; shift(i) = s; end
  end
  H(:, i) = circshift(H(:, i), shift(i));
end
t = kvec' + ph;                     % P sampled at t(j, k) = k + phase_j
t = t(:); p = H';
p = p(:);
[t, o] = sort(t); p = p(o);
n1 = 256;
dt = 1 / n1;
tg = (t(1):dt:t(end))';
pg = interp1(t, p, tg, 'spline');
% Each sweep pulse carries LS noise; differentiating and summing ~60 UI of it swamps S'(k).
% The analog pulse has little energy above f_max (cycles/UI), so low-pass P(t) there.
fmax = 1.5;
if isfield(cfg.sweep, 'f_max_ui') && ~isempty(cfg.sweep.f_max_ui), fmax = cfg.sweep.f_max_ui; end
if isfinite(fmax)
  ng = numel(pg); nf = 2^nextpow2(2 * ng);
  f = abs([0:nf / 2, -nf / 2 + 1:-1]') / (nf * dt);
  gain = double(f <= 0.8 * fmax);
  roll = f > 0.8 * fmax & f < fmax;
  gain(roll) = 0.5 + 0.5 * cos(pi * (f(roll) - 0.8 * fmax) / (0.2 * fmax));
  pf = real(ifft(fft([pg; zeros(nf - ng, 1)]) .* gain));
  pg = pf(1:ng);
end
% Spline end slopes are noisy and S'(t) sums every earlier UI, so taper both ends of P to zero.
ramp = 0.5 - 0.5 * cos(pi * (0:n1 - 1)' / n1);
pg(1:n1) = pg(1:n1) .* ramp;
pg(end - n1 + 1:end) = pg(end - n1 + 1:end) .* flipud(ramp);
s = zeros(size(pg));
for i = 1:numel(pg)
  j = i:-n1:1;
  s(i) = sum(pg(j));
end
ds = gradient(s, dt);
resp = struct('t', tg, 's', s, 'ds', ds, 'phase_ui', ph, 'pulses', H);
if nargin > 1 && ~isempty(out_file)
  t = tg; %#ok<NASGU>
  save(out_file, 't', 's', 'ds', '-v7');
  fprintf('写出 %s (%d 个相位, 网格 %.4f UI)\n', out_file, numel(ph), dt);
end
end
