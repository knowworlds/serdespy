function id = ea_identifiability(mf, nf, cfg, tol)
%EA_IDENTIFIABILITY  Normalized Fisher information of each capture alone vs all captures jointly.
%   Eigenvalues below `tol` are aliases: parameter combinations that leave that capture's codes
%   (almost) unchanged. The RX/ADC noise pair counts as an alias when their correlation exceeds 0.9.

if nargin < 4, tol = 1e-3; end
lay = mf.lay;
Ns = lay.Ns; K = lay.K;
lnames = [arrayfun(@(k) sprintf('h[%d]', k), mf.fits(1).kvec, 'UniformOutput', false); {'beta'; 'pj_c'; 'pj_s'}];
lgroup = [repmat({'pulse'}, K, 1); {'dc'; 'pj'; 'pj'}];
names = [lay.name; lnames];
groups = [lay.group; lgroup];
lk = true(lay.Kl, 1);
if ~mf.pj_on, lk(end - 1:end) = false; end
keep = [mf.smask; lk];
io = find(arrayfun(@(f) f.capture == cfg.budget.op_capture && f.phase == 0, mf.fits), 1);
nfit = numel(mf.fits);
id = struct();
id.eig_single = cell(nfit, 1);
id.aliases = struct('eig', {}, 'groups', {}, 'loadings', {});
for i = 1:nfit
  J = mf.fits(i).J(:, keep);
  An = normalize(J' * J);
  [Vv, Dd] = eig((An + An') / 2);
  ev = diag(Dd);
  id.eig_single{i} = sort(ev);
  if i == io
    nm = names(keep); gr = groups(keep);
    for j = find(ev < tol)'
      load = Vv(:, j).^2;
      [ls, ord] = sort(load, 'descend');
      top = ord(ls > 0.05);
      g = unique(gr(top));
      g = g(~strcmp(g, 'pulse') & ~strcmp(g, 'dc'));
      lds = arrayfun(@(t) sprintf('%s %.2f', nm{t}, load(t)), top(1:min(4, end)), 'UniformOutput', false);
      id.aliases(end + 1) = struct('eig', ev(j), 'groups', {g'}, 'loadings', {lds'});
    end
  end
end
ej = eig(normalize(mf.fisher));
id.eig_joint = sort(real(ej));
id.noise_corr_single = nan(nfit, 1);
id.noise_corr_joint = NaN;
if strcmp(nf.mode, 'split')
  for i = 1:nfit
    X = nf.designs{i};
    X = X(:, any(X ~= 0, 1));
    Xs = X ./ sqrt(sum(X.^2, 1));
    C = inv(Xs' * Xs);
    id.noise_corr_single(i) = C(1, 2) / sqrt(C(1, 1) * C(2, 2));
  end
  C = nf.cov;
  id.noise_corr_joint = C(1, 2) / sqrt(C(1, 1) * C(2, 2));
end
id.n_alias = numel(id.aliases) + (abs(id.noise_corr_single(io)) > 0.9);
id.op = io;
id.tol = tol;
end

function An = normalize(A)
d = sqrt(diag(A));
d(d == 0) = 1;
An = A ./ (d * d');
end
