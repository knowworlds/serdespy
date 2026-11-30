function mf = ea_fit_mean(fits, cfg)
%EA_FIT_MEAN  Joint Gauss-Newton least squares over all captures.
%   Shared (same chip): ADC/DAC lane contrasts, a2, a3. Per capture: pulse h, DC, PJ quadratures.
%   PJ frequency: scanned on the slope-demodulated residual after two iterations.
%   Covariance: block (HAC) sandwich A^-1 (sum_b s_b s_b') A^-1, s_b = J_b' r_b.

W = cfg.adc.interleave; Wt = cfg.dac.interleave;
K = fits(1).K;
lay = ea_layout(W, Wt, K, cfg.adc.lane_classes);
Ns = lay.Ns; Kl = lay.Kl; nf = numel(fits);
imp = cfg.fit.impairments;
smask = false(Ns, 1);
on = @(name) any(strcmp(imp, name));
if on('adc_offset'), smask(lay.sO) = true; end
if on('adc_gain'), smask(lay.sG) = true; end
if on('adc_skew'), smask(lay.sD) = true; end
if on('dac_offset'), smask(lay.so) = true; end
if on('dac_gain'), smask(lay.sg) = true; end
if on('dac_skew'), smask(lay.st) = true; end
if on('thd'), smask([lay.a2, lay.a3]) = true; end
pj_wanted = on('pj');

for i = 1:nf
  fits(i).dl = mod(fits(i).jref + fits(i).dac_phase, Wt) + 1;
end
th = zeros(Ns, 1);
loc = cell(nf, 1);
for i = 1:nf
  f = fits(i);
  V = f.u(f.IDX);
  c = [V, ones(f.N, 1)] \ f.x;
  loc{i} = [c; 0; 0];
  fits(i).linear_r2 = 1 - var(f.x - [V, ones(f.N, 1)] * c) / var(f.x);
end
pjf = 0; pj_on = false; pj_info = struct('peak_ratio', NaN, 'freq', NaN, 'detected', false);
if isnumeric(cfg.fit.pj_freq) && pj_wanted
  pjf = cfg.fit.pj_freq; pj_on = true;
  pj_info.freq = pjf; pj_info.detected = true;
end
slope = cell(nf, 1);
iters = cfg.fit.iterations;
for it = 1:iters + 1
  use_pj = pj_on && it >= 3;
  for i = 1:nf
    mode = cfg.response.slope;
    if isempty(fits(i).resp), mode = 'bandlimited'; end
    [q, s1, sinfo] = ea_slope(loc{i}(1:K), fits(i).kvec, mode, fits(i).resp);
    slope{i} = struct('q', q, 's1', s1, 'info', sinfo);
    if it >= 3 && ~isempty(fits(i).resp)
      fits(i).resp.tau = sinfo.delay;   % the delay is settled once the pulse has converged
    end
  end
  for i = 1:nf
    P = params(th, loc{i}, slope{i}, pjf, lay, W, Wt);
    [xh, J, aux] = ea_model(fits(i), P, cfg);
    fits(i).J = J; fits(i).r = fits(i).x - xh; fits(i).aux = aux; fits(i).P = P;
  end
  if it == 3 && pj_wanted && ischar(cfg.fit.pj_freq)
    [pjf, pj_info] = scan_pj(fits, W, Wt);
    pj_on = pj_info.detected;
    use_pj = pj_on;
    if pj_on
      for i = 1:nf
        P = params(th, loc{i}, slope{i}, pjf, lay, W, Wt);
        [xh, J, aux] = ea_model(fits(i), P, cfg);
        fits(i).J = J; fits(i).r = fits(i).x - xh; fits(i).aux = aux; fits(i).P = P;
      end
    end
  end
  keep = global_keep(smask, nf, lay, use_pj);
  [A, b] = assemble(fits, lay, nf);
  Ak = A(keep, keep);
  sc = 1 ./ sqrt(diag(Ak));
  sc(~isfinite(sc)) = 0;
  if it == iters + 1, break; end
  step = zeros(size(A, 1), 1);
  step(keep) = sc .* (pinv_sym(Ak .* (sc * sc')) * (b(keep) .* sc));
  th = th + step(1:Ns);
  for i = 1:nf
    loc{i} = loc{i} + step(Ns + (i - 1) * Kl + (1:Kl));
  end
end
Ainv = (sc * sc') .* pinv_sym(Ak .* (sc * sc'));
S = scores(fits, lay, nf, keep, cfg.fit.block);
cov = Ainv * (S' * S) * Ainv;
full_cov = zeros(numel(keep));
full_cov(keep, keep) = cov;

mf = struct();
mf.fits = fits;
mf.lay = lay;
mf.theta_shared = th;
mf.local = loc;
mf.slope = slope;
mf.keep = keep;
mf.smask = smask;
mf.cov = full_cov;
mf.fisher = Ak;
mf.pj_freq = pjf;
mf.pj_on = pj_on;
mf.pj_info = pj_info;
mf.sse = sum(arrayfun(@(f) sum(f.r.^2), fits));
end

function P = params(th, loc, sl, pjf, lay, W, Wt)
BW = ea_contrast_basis(W, lay.g); BT = ea_contrast_basis(Wt);
P.O = BW * th(lay.sO); P.G = BW * th(lay.sG); P.dlt = BW * th(lay.sD);
P.o = BT * th(lay.so); P.g = BT * th(lay.sg); P.tau = BT * th(lay.st);
if W == 1, P.O = 0; P.G = 0; P.dlt = 0; end
if Wt == 1, P.o = 0; P.g = 0; P.tau = 0; end
P.a2 = th(lay.a2); P.a3 = th(lay.a3);
K = lay.K;
P.h = loc(1:K); P.beta = loc(K + 1); P.pjc = loc(K + 2); P.pjs = loc(K + 3);
P.pjf = pjf;
P.q = sl.q; P.s1 = sl.s1;
end

function Mi = pinv_sym(M)
% Single-capture aliases make M exactly singular; drop those directions (ea_identifiability reports them).
M = (M + M') / 2;
[U, E] = eig(M);
e = diag(E);
ok = e > 1e-10 * max(e);
Mi = U(:, ok) * diag(1 ./ e(ok)) * U(:, ok)';
end

function keep = global_keep(smask, nf, lay, use_pj)
lk = true(lay.Kl, 1);
if ~use_pj, lk(end - 1:end) = false; end
keep = [smask; repmat(lk, nf, 1)];
end

function [A, b] = assemble(fits, lay, nf)
n = lay.Ns + nf * lay.Kl;
A = zeros(n); b = zeros(n, 1);
for i = 1:nf
  sel = [1:lay.Ns, lay.Ns + (i - 1) * lay.Kl + (1:lay.Kl)];
  J = fits(i).J;
  A(sel, sel) = A(sel, sel) + J' * J;
  b(sel) = b(sel) + J' * fits(i).r;
end
end

function S = scores(fits, lay, nf, keep, blk)
n = lay.Ns + nf * lay.Kl;
rows = {};
for i = 1:nf
  sel = [1:lay.Ns, lay.Ns + (i - 1) * lay.Kl + (1:lay.Kl)];
  J = fits(i).J; r = fits(i).r;
  N = numel(r);
  nb = ceil(N / blk);
  Si = zeros(nb, n);
  for bI = 1:nb
    rr = (bI - 1) * blk + 1:min(bI * blk, N);
    Si(bI, sel) = (J(rr, :)' * r(rr))';
  end
  rows{end + 1} = Si(:, keep);
end
S = vertcat(rows{:});
end

function [f0, info] = scan_pj(fits, W, Wt)
nfft = 2^17;
pw = zeros(nfft / 2 + 1, 1);
for i = 1:numel(fits)
  f = fits(i);
  qd = f.r .* f.aux.gn .* f.aux.yq;
  sp = abs(fft(qd - mean(qd), nfft)).^2;
  pw = pw + sp(1:nfft / 2 + 1);
end
fr = (0:nfft / 2)' / nfft;
ok = fr > 0.002 & fr < 0.498;
for L = unique([W, Wt])
  for k = 1:L - 1
    ok = ok & abs(fr - k / L) > 0.004;
  end
end
pv = pw; pv(~ok) = 0;
[pk, i] = max(pv);
ratio = pk / median(pw(ok));
a = log(pw(i - 1) + 1e-300); b0 = log(pw(i) + 1e-300); c = log(pw(i + 1) + 1e-300);
delta = 0.5 * (a - c) / (a - 2 * b0 + c);
f0 = fr(i) + delta / nfft;
info = struct('peak_ratio', ratio, 'freq', f0, 'detected', ratio > 30);
if ~info.detected, f0 = 0; end
end
