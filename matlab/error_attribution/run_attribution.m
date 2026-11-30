function res = run_attribution(cfg)
%RUN_ATTRIBUTION  SerDes error attribution from ADC codes of one or more PRBS captures.
%   res = run_attribution(cfg)     cfg from config_template.m (edit a copy) or a struct like it
%
%   Steps: load + check -> PRBS sync (codes only) -> joint Gauss-Newton fit of the pulse of every
%   capture and the shared impairments -> noise moments -> HAC error bars -> post-FFE budget.
%   Prints the ranking, the parameter table with +- sigma and per-lane mismatch; saves plots and
%   results.mat to cfg.output.dir. With cfg.validation.file (simulation only) it also prints
%   z = (estimate - truth) / sigma and the Python estimates of the same captures.

here = fileparts(mfilename('fullpath'));
addpath(here);
t_all = tic;
cfg = ea_check_config(cfg);
fits = ea_prepare(cfg);
t_prep = toc(t_all);
dac_search = [];
if any(isnan([cfg.captures.dac_phase]))
  [fits, dac_search] = search_dac_phase(fits, cfg);
end
mf = ea_fit_mean(fits, cfg);
nf = ea_fit_noise(mf, cfg);
bud = ea_budget(mf, nf, cfg);
id = ea_identifiability(mf, nf, cfg);
flagged = {};
for a = 1:numel(id.aliases)
  flagged = [flagged, id.aliases(a).groups]; %#ok<AGROW>
end
if strcmp(nf.mode, 'split') && abs(id.noise_corr_single(id.op)) > 0.9
  flagged = [flagged, {'rx_noise', 'adc_noise'}];
end
bud.flagged = cellfun(@(k) any(strcmp(flagged, k)), bud.keys(:));

val = struct('on', false);
truth = [];
if ~isempty(cfg.validation.file)
  v = load(cfg.validation.file);
  val.on = true;
  truth = v.truth;
  val.truth = truth;
  val.python = v.python;
  ab = v.ablation_mse;
  tm = zeros(numel(bud.keys), 1);
  for i = 1:numel(bud.keys)
    k = bud.keys{i};
    if strcmp(k, 'rand_noise')
      tm(i) = ab.rx_noise + ab.adc_noise;
    elseif isfield(ab, k)
      tm(i) = ab.(k);
    else
      tm(i) = NaN;
    end
  end
  val.truth_mse = tm;
  val.truth_share = 100 * tm / sum(tm(~isnan(tm)));
end
[lanes, rows] = ea_tables(mf, nf, cfg, truth);
t_fit = toc(t_all) - t_prep;

res = struct();
res.cfg = cfg;
res.sync = [mf.fits.sync];
res.fit_names = {mf.fits.name};
res.linear_r2 = [mf.fits.linear_r2];
res.mean = strip(mf);
res.noise = rmfield(nf, 'designs');
res.budget = bud;
res.ident = id;
res.lanes = lanes;
res.params = rows;
res.validation = val;
res.dac_search = dac_search;
res.timing = struct('prepare_s', t_prep, 'analyze_s', t_fit);
if ~isempty(cfg.output.dir) && ~exist(cfg.output.dir, 'dir')
  mkdir(cfg.output.dir);
end
if cfg.output.verbose
  ea_report(res);
end
if cfg.output.plots
  res.plots = ea_plots(res, mf, nf);
end
if ~isempty(cfg.output.dir)
  save(fullfile(cfg.output.dir, 'results.mat'), 'res', '-v7');
  if cfg.output.verbose
    fprintf('结果: %s\n', fullfile(cfg.output.dir, 'results.mat'));
  end
end
end

function s = strip(mf)
s = struct('theta_shared', mf.theta_shared, 'cov', mf.cov, 'keep', mf.keep, 'smask', mf.smask, ...
           'pj_freq', mf.pj_freq, 'pj_on', mf.pj_on, 'pj_info', mf.pj_info, 'sse', mf.sse, 'lay', mf.lay);
s.local = mf.local;
s.pulse = cellfun(@(l) l(1:mf.lay.K), mf.local, 'UniformOutput', false);
s.kvec = mf.fits(1).kvec;
s.slope = mf.slope;
end

function [fits, out] = search_dac_phase(fits, cfg)
% DAC lane alignment of each capture relative to capture 1, by least squares over the Wt hypotheses.
Wt = cfg.dac.interleave;
c2 = cfg;
c2.fit.iterations = 3;
c2.fit.impairments = setdiff(cfg.fit.impairments, {'pj'}, 'stable');
c2.output.verbose = false;
ref = [fits.capture] == 1;
out = struct('capture', {}, 'sse', {}, 'best', {});
for c = unique([fits.capture])
  sel = [fits.capture] == c;
  if ~isnan(fits(find(sel, 1)).dac_phase), continue; end
  sse = zeros(Wt, 1);
  for r = 0:Wt - 1
    sub = fits(ref | sel);
    for i = find([sub.capture] == c), sub(i).dac_phase = r; end
    m = ea_fit_mean(sub, c2);
    sse(r + 1) = m.sse;
  end
  [~, b] = min(sse);
  for i = find(sel), fits(i).dac_phase = b - 1; end
  out(end + 1) = struct('capture', c, 'sse', sse, 'best', b - 1);
  if cfg.output.verbose
    fprintf('DAC 路号自动搜索 (%s): dac_phase = %d, SSE 相对最小值 %s\n', cfg.captures(c).name, b - 1, ...
            mat2str(round((sse' / min(sse) - 1) * 1e5) / 1e5));
  end
end
end
