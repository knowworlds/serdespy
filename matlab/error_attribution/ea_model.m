function [xh, J, aux] = ea_model(f, P, cfg)
%EA_MODEL  Mean ADC input of one fit and (optionally) its Jacobian.
%
%   u(m)   TX FFE output of the known PRBS levels
%   v(m)   = (1 + g_L(m)) (u + a2 u^2 - a3 u^3) + o_L(m)          DAC, lane L(m)
%   y(n)   = sum_k h(k) v(m_n - k)                                  fitted pulse (response to v)
%          + tau_n sum_k q(k) v(m_n - k)                            ADC skew + PJ, q = P'
%          - sum_k s1(k) d(m_n - k) tau_L(m_n - k)                  DAC edge skew, d = v(m) - v(m-1), s1 = S'
%   x(n)   = (1 + G_A(n)) y(n) + O_A(n) + beta
%   tau_n  = delta_A(n) + pjc sin(2 pi f n) + pjs cos(2 pi f n)
%
%   Columns of J: shared [O G delta (W-1 each) o g tau (Wt-1 each) a2 a3], then local [h(K) beta pjc pjs].

W = cfg.adc.interleave; Wt = cfg.dac.interleave;
BW = ea_contrast_basis(W, cfg.adc.lane_classes); BT = ea_contrast_basis(Wt);
dl = f.dl;
gL = P.g(dl); oL = P.o(dl); tL = P.tau(dl);
u = f.u;
nl = u + P.a2 * u.^2 - P.a3 * u.^3;
v = (1 + gL) .* nl + oL;
d = v - [v(1); v(1:end - 1)];
IDX = f.IDX;
V = v(IDX);
Dm = d(IDX);
A = f.adcL;
y0 = V * P.h;
yq = V * P.q;
TL = tL(IDX);
edge = -(Dm .* TL) * P.s1;
ph = 2 * pi * P.pjf * f.nui;
sn = sin(ph); cs = cos(ph);
tau_n = P.dlt(A) + P.pjc * sn + P.pjs * cs;
y = y0 + tau_n .* yq + edge;
gn = 1 + P.G(A);
xh = gn .* y + P.O(A) + P.beta;
aux = struct('gn', gn, 'y', y, 'yq', yq, 'Dm', Dm, 'v', v, 'd', d);
if nargout < 2
  return;
end
N = f.N;
IA = zeros(N, W);
IA(sub2ind([N, W], (1:N)', A)) = 1;
DL = dl(IDX);
cO = IA * BW;
cG = (IA .* y) * BW;
cD = (IA .* (gn .* yq)) * BW;
co = zeros(N, Wt); cg = zeros(N, Wt); ct = zeros(N, Wt);
NL = nl(IDX);
for j = 1:Wt
  M = double(DL == j);
  co(:, j) = gn .* (M * P.h);
  cg(:, j) = gn .* ((M .* NL) * P.h);
  ct(:, j) = -gn .* ((M .* Dm) * P.s1);
end
co = co * BT; cg = cg * BT; ct = ct * BT;
g1 = 1 + gL;
u2 = g1 .* u.^2;
u3 = g1 .* u.^3;
ca2 = gn .* (u2(IDX) * P.h);
ca3 = -gn .* (u3(IDX) * P.h);
ch = gn .* V;
cpj = gn .* yq;
J = [cO, cG, cD, co, cg, ct, ca2, ca3, ch, ones(N, 1), cpj .* sn, cpj .* cs];
end
