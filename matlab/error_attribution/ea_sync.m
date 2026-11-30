function s = ea_sync(x, cfg, cap, margin)
%EA_SYNC  Recover the transmitted PRBS symbols from ADC samples alone.
%   1. Decision-directed LS equalizer (starts from a single tap, or from cap.rx_ffe).
%   2. Bit-demap the decisions under each hypothesis (Gray/natural x normal/inverted x
%      polynomial/reciprocal) and score the PRBS recurrence; the right one passes ~100 %.
%   3. Take a clean run of bits, regenerate the whole sequence with the recurrence
%      (forward and backward), so later steps never depend on slicer decisions.
%   4. Align samples to symbols: the lag with the largest |cross-correlation| is the main cursor.
%   `margin` symbols are regenerated beyond both ends for the pulse window.

LEV = [-1 -1/3 1/3 1];
N = numel(x);
xs = x(:) - mean(x);
e0 = cfg.pattern.poly;
if isempty(e0), e0 = ea_prbs('poly', cfg.pattern.type); end
n_ord = max(e0);
polys = {e0};
if isempty(cfg.pattern.poly), polys{2} = ea_prbs('reciprocal', e0); end
maps = {'gray', 'natural'};
if ~strcmp(cfg.pattern.mapping, 'auto'), maps = {cfg.pattern.mapping}; end
pols = {'normal', 'inverted'};
if ~strcmp(cfg.pattern.polarity, 'auto'), pols = {cfg.pattern.polarity}; end

if ~isempty(cap.rx_ffe)
  T = numel(cap.rx_ffe);
  [~, c0] = max(abs(cap.rx_ffe));
  inits = {cap.rx_ffe(:)};
else
  T = 15; c0 = 8;
  inits = {};
  for split = [0 0.5 -0.5 0.25 -0.25]
    w = zeros(T, 1);
    w(c0) = 1 - abs(split);
    w(c0 + sign(split) + (split == 0)) = w(c0 + sign(split) + (split == 0)) + abs(split);
    inits{end + 1} = w; %#ok<AGROW>
  end
end
X = zeros(N, T);
for t = 1:T
  sh = t - c0;
  if sh >= 0
    X(1:N - sh, t) = xs(1 + sh:N);
  else
    X(1 - sh:N, t) = xs(1:N + sh);
  end
end

best = struct('rate', -1);
history = zeros(0, 1);
for ii = 1:numel(inits)
  w = inits{ii};
  for it = 1:15
    z = X * w;
    z = z * sqrt(5 / 9) / std(z);
    dec = slice4(z);
    [rate, hyp] = score(dec, maps, pols, polys);
    history(end + 1, 1) = rate; %#ok<AGROW>
    if rate > best.rate
      best = hyp; best.rate = rate; best.dec = dec;
    end
    if rate > 0.995 && it > 1, break; end
    w = X \ LEV(dec + 1)';
  end
  if best.rate > 0.995, break; end
end
if best.rate < 0.7
  error('ea:sync', ['%s: PRBS 同步失败 (最好的假设 %s/%s 递推通过率 %.3f, 正确应接近 1, 错误约 0.5).\n' ...
         '  可能原因: pattern.type 不对 / samples_per_ui 不对 / 眼图太闭 (可在 captures.rx_ffe 给出芯片 FFE 抽头作起点)'], ...
        cap.name, best.mapping, best.polarity, best.rate);
end
dec = best.dec;
if strcmp(best.polarity, 'inverted'), dec = 3 - dec; end
bits = ea_prbs('tobits', dec, best.mapping);
ok = ea_prbs('recur_ok', bits, best.poly);
need = max(96, 3 * n_ord);
run = 0; i0 = [];
for i = 1:numel(ok)
  if ok(i), run = run + 1; else, run = 0; end
  if run >= need
    i0 = i - need + 1;  % ok(i0) checks bit i0 + n
    break;
  end
end
if isempty(i0)
  error('ea:sync', '%s: 找不到连续 %d 个无误的比特, 误码太多', cap.name, need);
end
jlo = 1 - margin; jhi = N + margin;
g = ea_prbs('extend', bits, best.poly, i0, 2 * jlo - 1, 2 * jhi);
sym = ea_prbs('symbols', g, best.mapping);   % sym(r) is decision index j = jlo + r - 1
inside = (1:N) - jlo + 1;
sym_err = sum(sym(inside) ~= dec);

pol_note = '';
if numel(pols) == 2
  % Natural mapping with an even number of taps: the complemented sequence obeys the same recurrence.
  r_alt = score(best.dec, {best.mapping}, {other(best.polarity)}, {best.poly});
  if r_alt > 0.99
    pol_note = '极性无法由码型判定 (natural 映射), 假设不反相; 如已知请设 pattern.polarity';
  end
end

lev = LEV(sym + 1)';
u = ea_txffe(lev, cap.tx_ffe);
lag = -(T + 8):(T + 8);
cc = zeros(size(lag));
for i = 1:numel(lag)
  r = inside - lag(i);
  cc(i) = xs' * u(r);
end
[~, i] = max(abs(cc));
D = lag(i);
s = struct();
s.mapping = best.mapping;
s.polarity = best.polarity;
s.poly = best.poly;
s.pass = best.all;
s.rate = best.rate;
s.eq_iterations = numel(history);
s.sym = sym(:);
s.jlo = jlo;
s.D = D;                % sample n's main symbol is decision index n - D
s.sym_errors = sym_err;
s.n_checked = N;
s.pol_note = pol_note;
s.m_abs1 = NaN;
if strcmp(cfg.dac_lane_ref, 'prbs')
  s.m_abs1 = absolute_index(g, jlo, 1 - D, best.poly, cfg.pattern.seed, cap.name);
end
end

function dec = slice4(z)
dec = (z > -2 / 3) + (z > 0) + (z > 2 / 3);
dec = dec(:)';
end

function [rate, hyp] = score(dec, maps, pols, polys)
rate = -1; hyp = struct(); all = struct('name', {}, 'rate', {});
for a = 1:numel(maps)
  for b = 1:numel(pols)
    d = dec;
    if strcmp(pols{b}, 'inverted'), d = 3 - dec; end
    bits = ea_prbs('tobits', d, maps{a});
    for p = 1:numel(polys)
      r = mean(ea_prbs('recur_ok', bits, polys{p}));
      all(end + 1) = struct('name', sprintf('%s/%s/%s', maps{a}, pols{b}, mat2str(polys{p})), 'rate', r);
      if r > rate
        rate = r;
        hyp = struct('mapping', maps{a}, 'polarity', pols{b}, 'poly', polys{p});
      end
    end
  end
end
hyp.all = all;
end

function o = other(p)
if strcmp(p, 'normal'), o = 'inverted'; else, o = 'normal'; end
end

function m = absolute_index(g, jlo, j1, e, seed, name)
% Bits of decision symbol j are g(2(j - jlo) + 1 : 2(j - jlo) + 2).
n = max(e);
P = 2^n - 1;
ref = ea_prbs('bits', e, seed, P + n);
w = 2.^(n - 1:-1:0)';
key = zeros(P, 1);
for t = 1:n
  key = key + ref(t:t + P - 1)' * w(t);
end
pos = zeros(2^n, 1);
pos(key + 1) = 1:P;
b0 = 2 * (j1 - jlo) + 1;
v = g(b0:b0 + n - 1) * w;
t = pos(v + 1);
if t == 0
  error('ea:sync', '%s: 在 seed 生成的 PRBS 里找不到该序列 (seed 或多项式不对)', name);
end
m = mod((t - 1) * (P + 1) / 2, P);
end
