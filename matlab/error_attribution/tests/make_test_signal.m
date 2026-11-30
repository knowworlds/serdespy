function codes = make_test_signal(o)
%MAKE_TEST_SIGNAL  Small self-contained PAM4 link for the tests (no Python needed).
%   o.pattern ('PRBS13Q'), o.mapping ('gray'), o.polarity ('normal'), o.nsym (20000),
%   o.spu (1), o.bits (8), o.W (8), o.noise (0.01 FS), o.seed (hex2dec('1D3')), o.tx_ffe ([-0.1 0.75 -0.15])
d = struct('pattern', 'PRBS13Q', 'mapping', 'gray', 'polarity', 'normal', 'nsym', 20000, ...
           'spu', 1, 'bits', 8, 'W', 8, 'noise', 0.01, 'seed', hex2dec('1D3'), 'tx_ffe', [-0.1 0.75 -0.15]);
f = fieldnames(d);
for i = 1:numel(f)
  if ~isfield(o, f{i}), o.(f{i}) = d.(f{i}); end
end
e = ea_prbs('poly', o.pattern);
b = ea_prbs('bits', e, o.seed, 2 * o.nsym);
s = ea_prbs('symbols', b, o.mapping);
if strcmp(o.polarity, 'inverted'), s = 3 - s; end
lev = [-1 -1/3 1/3 1];
u = ea_txffe(lev(s + 1)', o.tx_ffe);
% Raised-cosine-ish pulse with a reflection, sampled at spu phases per UI.
tp = @(t) exp(-((t - 2) / 0.9).^2) + 0.04 * exp(-((t - 14) / 1.5).^2);
k = (0:24)';
x = zeros(o.nsym * o.spu, 1);
for p = 1:o.spu
  h = 0.6 * tp(k + (p - 1) / o.spu);
  y = filter(h, 1, u);
  x(p:o.spu:end) = y;
end
randn('state', 7); %#ok<RAND>
lsb = 2 / 2^o.bits;
off = 0.004 * randn(o.W, 1);
lane = mod((0:numel(x) - 1)', o.W) + 1;
x = x + off(lane) + o.noise * randn(size(x));
codes = round(x / lsb);
codes = min(max(codes, -2^(o.bits - 1)), 2^(o.bits - 1) - 1);
end
