function cmp = ea_compare_python(res)
%EA_COMPARE_PYTHON  Side by side with the Python estimator run on the same captures (validation.mat).

py = res.validation.python;
bud = res.budget;
pk = cellstr(py.keys);
fprintf('  与 Python 估计对照 (同一批 ADC 码):\n');
fprintf('    %s%s%s%s%s\n', padw('来源', 30), lpad('MATLAB %', 10), lpad('Python %', 10), lpad('差', 9), lpad('消融真值 %', 12));
cmp.share = zeros(0, 3);
cmp.keys = {};
for i = 1:numel(bud.keys)
  k = bud.keys{i};
  if strcmp(k, 'rand_noise')
    j = find(strcmp(pk, 'rx_noise') | strcmp(pk, 'adc_noise'));
  else
    j = find(strcmp(pk, k));
  end
  if isempty(j), continue; end
  pv = sum(py.est_pct(j)); tv = sum(py.truth_pct(j));
  fprintf('    %s%10.2f%10.2f%+9.2f%12.2f\n', padw(bud.labels{i}, 30), bud.share(i), pv, bud.share(i) - pv, tv);
  cmp.share(end + 1, :) = [bud.share(i), pv, tv];
  cmp.keys{end + 1} = k;
end
fprintf('    %s%10.2f%10.2f%+9.2f%12.2f\n', padw('均衡后 SNR 预算合计 (dB)', 30), bud.snr_db, ...
        py.snr_budget_db, bud.snr_db - py.snr_budget_db, py.snr_truth_db);
fprintf('    %s%10.2f%10.2f%+9.2f\n', padw('均衡后 SNR 实测 (dB)', 30), bud.snr_measured_db, py.snr_measured_db, ...
        bud.snr_measured_db - py.snr_measured_db);
pkeys = cellstr(py.param_keys);
fprintf('    %s%s%s%s%s%s\n', padw('参数', 30), lpad('MATLAB', 10), lpad('± σ', 9), lpad('Python', 10), ...
        lpad('± σ', 9), lpad('真值', 10));
cmp.params = struct('key', {}, 'label', {}, 'matlab', {}, 'matlab_se', {}, 'python', {}, 'python_se', {}, 'truth', {});
for i = 1:numel(res.params)
  p = res.params(i);
  j = find(strcmp(pkeys, p.key));
  if isempty(j), continue; end
  fmt = p.fmt;
  fprintf('    %s%10s%9s%10s%9s%10s  %s\n', padw(p.label, 30), sprintf(fmt, p.est), num(fmt, p.se), ...
          sprintf(fmt, py.param_est(j)), num(fmt, py.param_se(j)), sprintf(fmt, py.param_truth(j)), p.unit);
  cmp.params(end + 1) = struct('key', p.key, 'label', p.label, 'matlab', p.est, 'matlab_se', p.se, ...
                               'python', py.param_est(j), 'python_se', py.param_se(j), 'truth', py.param_truth(j));
end
end

function s = num(fmt, v)
if isnan(v), s = '—'; else, s = sprintf(fmt, v); end
end

function s = padw(s, width)
s = [s repmat(' ', 1, max(0, width - ea_strwidth(s)))];
end

function s = lpad(s, width)
s = [repmat(' ', 1, max(0, width - ea_strwidth(s))) s];
end
