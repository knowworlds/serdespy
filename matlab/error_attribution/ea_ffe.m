function eq = ea_ffe(h, kmin, c_tx, w_user, ntaps, main, Rn)
%EA_FFE  Receiver FFE for the budget: the chip's own taps if given, else an MMSE design.
%   z(j) = sum_t w(t) x(j + T - t) / f0 = sum_d f(d) a(m_j - d) / f0, m_j = main symbol of sample j.
%   The slicer target is a(m_j - dstar).
%   h: pulse (response to the DAC level) at k = kmin..; c_tx: TX FFE taps; Rn: noise acov at lags 0, 1, ...

EA = 5 / 9;
c_tx = c_tx(:);
[~, cm] = max(abs(c_tx));
hs = conv(h(:), c_tx);
ks = kmin + (1 - cm) + (0:numel(hs) - 1)';
if isempty(w_user)
  T = ntaps;
else
  T = numel(w_user);
end
d = ((1 - T) + ks(1):ks(end))';
Hc = zeros(numel(d), T);
for t = 1:T
  k = d + T - t;
  ok = k >= ks(1) & k <= ks(end);
  Hc(ok, t) = hs(k(ok) - ks(1) + 1);
end
if isempty(w_user)
  dstar = main - T;
  R = zeros(T);
  rn = zeros(T, 1);
  m = min(T, numel(Rn));
  rn(1:m) = Rn(1:m);
  R = toeplitz(rn);
  e = double(d == dstar);
  w = (EA * (Hc' * Hc) + R) \ (EA * Hc' * e);
  f = Hc * w;
else
  w = w_user(:);
  f = Hc * w;
  [~, i] = max(abs(f));
  dstar = d(i);
end
f0 = f(d == dstar);
eq = struct('w', w, 'f0', f0, 'dstar', dstar, 'f', f, 'd', d, 'T', T, 'hs', hs, 'ks', ks, ...
            'user', ~isempty(w_user));
end
