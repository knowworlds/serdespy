function nf = ea_fit_noise(mf, cfg)
%EA_FIT_NOISE  Method of moments on residual products r(n) r(n+l), block-HAC covariance.
%   split  (rx_noise_acov given for every capture):
%     E[r_n r_n+l] = s_rx gg R_c(l) + (s_adc + LSB^2/12) d_l + s_rj gg z_l(n)
%   lumped (no RX noise shape known): one free autocovariance per capture and lag, plus RJ:
%     E[r_n r_n+l] = R_c(l) + LSB^2/12 d_l + s_rj gg z_l(n)
%   z_l(n) = sum_k d(m_n - k)^2 S'(k) S'(k + l): RJ only appears on edges, so it separates by data.

fits = mf.fits;
nfit = numel(fits);
q = cfg.lsb^2 / 12;
blk = cfg.fit.block;
split = strcmp(cfg.noise_mode, 'split');
if split
  L = cfg.fit.noise_lags;
  ncol = 3;
else
  L = cfg.rx.ffe_taps - 1;
  for i = 1:nfit
    if ~isempty(fits(i).cap.rx_ffe), L = max(L, numel(fits(i).cap.rx_ffe) - 1); end
  end
  ncol = nfit * (L + 1) + 1;
end
Xs = {}; ys = {}; bs = {};
designs = cell(nfit, 1);
base = 0;
rj_on = any(strcmp(cfg.fit.impairments, 'rj'));
for i = 1:nfit
  f = fits(i);
  r = f.r; gn = f.aux.gn; Dm = f.aux.Dm; s1 = mf.slope{i}.s1;
  N = numel(r); K = f.K;
  blkid = floor((0:N - 1)' / blk) + base;
  Xi = {};
  for l = 0:L
    n = N - l;
    prod = r(1:n) .* r(1 + l:N);
    gg = gn(1:n) .* gn(1 + l:N);
    z = (Dm(1:n, 1:K - l).^2) * (s1(1:K - l) .* s1(1 + l:K));
    X = zeros(n, ncol);
    if split
      acov = f.cap.rx_noise_acov(:);
      R = 0; if l + 1 <= numel(acov), R = acov(l + 1); end
      X(:, 1) = gg * R;
      X(:, 2) = (l == 0);
      X(:, 3) = gg .* z;
    else
      X(:, (i - 1) * (L + 1) + l + 1) = 1;
      X(:, end) = gg .* z;
    end
    if ~rj_on, X(:, end) = 0; end
    t = prod;
    if l == 0, t = t - q; end
    Xs{end + 1} = X; ys{end + 1} = t; bs{end + 1} = blkid(1:n);
    Xi{end + 1} = X;
  end
  designs{i} = vertcat(Xi{:});
  base = blkid(end) + 1;
end
X = vertcat(Xs{:}); y = vertcat(ys{:}); b = vertcat(bs{:});
use = any(X ~= 0, 1)';
Xu = X(:, use);
sc = 1 ./ sqrt(sum(Xu.^2, 1))';
Xn = Xu .* sc';
A = Xn' * Xn;
th_n = A \ (Xn' * y);
res = y - Xn * th_n;
nb = max(b) + 1;
S = zeros(nb, size(Xn, 2));
for j = 1:size(Xn, 2)
  S(:, j) = accumarray(b + 1, Xn(:, j) .* res, [nb, 1]);
end
Ai = inv(A);
cov_n = Ai * (S' * S) * Ai;
theta = zeros(ncol, 1); theta(use) = th_n .* sc;
cov = zeros(ncol); cov(use, use) = cov_n .* (sc * sc');

nf = struct('mode', cfg.noise_mode, 'theta', theta, 'cov', cov, 'lags', L);
nf.designs = designs;
if split
  nf.s_rx = theta(1); nf.s_adc = theta(2); nf.s_rj = theta(3);
  nf.i_rx = 1; nf.i_adc = 2; nf.i_rj = 3;
else
  nf.s_rj = theta(end); nf.i_rj = ncol;
  nf.acov = reshape(theta(1:end - 1), L + 1, nfit);       % lags x fits, excludes quantization
  nf.i_acov = reshape(1:ncol - 1, L + 1, nfit);
end
end
