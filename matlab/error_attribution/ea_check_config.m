function cfg = ea_check_config(cfg)
%EA_CHECK_CONFIG  Fill defaults from config_template and reject inconsistent settings early.

if ~isstruct(cfg)
  error('ea:config', 'cfg 必须是 struct (见 config_template.m)');
end
def = config_template();
cfg = merge(def, cfg, {'captures'});
if ~isfield(cfg, 'captures') || isempty(cfg.captures)
  error('ea:config', 'cfg.captures 为空: 至少需要 1 次采集 (推荐 4 次, 见使用说明)');
end

need_int(cfg.adc.bits, 'adc.bits', 2, 24);
need_int(cfg.adc.interleave, 'adc.interleave', 1, 256);
need_int(cfg.dac.interleave, 'dac.interleave', 1, 256);
need_int(cfg.samples_per_ui, 'samples_per_ui', 1, 64);
if ~isnumeric(cfg.adc.full_scale) || ~(cfg.adc.full_scale > 0)
  error('ea:config', 'adc.full_scale 必须是正数');
end
cfg.adc.lane_classes = gcd(cfg.adc.interleave, cfg.samples_per_ui);
cfg.lsb = cfg.adc.full_scale / 2^cfg.adc.bits;
cfg.code_min = -2^(cfg.adc.bits - 1);
cfg.code_max = 2^(cfg.adc.bits - 1) - 1;

cfg.pattern.type = upper(cfg.pattern.type);
ea_prbs('poly', cfg.pattern.type);  % errors on unknown pattern
one_of(cfg.pattern.mapping, 'pattern.mapping', {'auto', 'gray', 'natural'});
one_of(cfg.pattern.polarity, 'pattern.polarity', {'auto', 'normal', 'inverted'});
one_of(cfg.dac_lane_ref, 'dac_lane_ref', {'capture', 'prbs'});
if strcmp(cfg.dac_lane_ref, 'prbs')
  if isempty(cfg.pattern.seed)
    error('ea:config', 'dac_lane_ref = ''prbs'' 需要 pattern.seed (LFSR 初始状态)');
  end
  if ea_prbs('order', cfg.pattern.type) > 23
    error('ea:config', '%s 周期太长, 无法求绝对序号: 请用 dac_lane_ref = ''capture''', cfg.pattern.type);
  end
end
one_of(cfg.response.slope, 'response.slope', {'bandlimited', 'file'});
need_int(cfg.response.pre, 'response.pre', 1, 200);
need_int(cfg.response.post, 'response.post', 2, 2000);

known = {'adc_offset', 'adc_gain', 'adc_skew', 'dac_offset', 'dac_gain', 'dac_skew', 'thd', 'pj', 'rj'};
if ischar(cfg.fit.impairments), cfg.fit.impairments = {cfg.fit.impairments}; end
for i = 1:numel(cfg.fit.impairments)
  if ~any(strcmp(cfg.fit.impairments{i}, known))
    error('ea:config', 'fit.impairments 里有未知项 ''%s''. 可选: %s', cfg.fit.impairments{i}, strjoin(known, ', '));
  end
end
if cfg.dac.interleave == 1
  cfg.fit.impairments = setdiff(cfg.fit.impairments, {'dac_offset', 'dac_gain', 'dac_skew'}, 'stable');
end
if cfg.adc.interleave == 1
  cfg.fit.impairments = setdiff(cfg.fit.impairments, {'adc_offset', 'adc_gain', 'adc_skew'}, 'stable');
end

capdef = def.captures(1);
fn = fieldnames(capdef);
caps = cfg.captures;
nc = numel(caps);
out = capdef;
for c = 1:nc
  cc = caps(c);
  for i = 1:numel(fn)
    f = fn{i};
    if ~isfield(cc, f) || isempty(cc.(f))
      switch f
        case 'name', cc.(f) = sprintf('采集 %d', c);
        case 'change', cc.(f) = '';
        case 'tx_ffe', cc.(f) = 1;
        case {'adc_phase', 'dac_phase'}, cc.(f) = 0;
        otherwise, cc.(f) = [];
      end
    end
  end
  if ~isfield(cc, 'file') || isempty(cc.file) || ~ischar(cc.file)
    error('ea:config', 'captures(%d).file 未填写', c);
  end
  if ~exist(cc.file, 'file')
    error('ea:config', 'captures(%d) (%s): 找不到文件 %s', c, cc.name, cc.file);
  end
  if ~isnumeric(cc.tx_ffe) || isempty(cc.tx_ffe)
    error('ea:config', 'captures(%d).tx_ffe 必须是数值向量, 关掉 FFE 填 1', c);
  end
  need_int(cc.adc_phase, sprintf('captures(%d).adc_phase', c), 0, cfg.adc.interleave - 1);
  if ~isnan(cc.dac_phase)
    need_int(cc.dac_phase, sprintf('captures(%d).dac_phase', c), -1e9, 1e9);
  elseif c == 1
    error('ea:config', 'captures(1).dac_phase 不能是 NaN: 第 1 次采集是自动搜索的参考');
  end
  if strcmp(cfg.response.slope, 'file')
    if isempty(cc.response_file)
      warning('ea:config', 'captures(%d) (%s) 没有 response_file, 这次采集的脉冲斜率退回 bandlimited', c, cc.name);
    elseif ~exist(cc.response_file, 'file')
      error('ea:config', 'captures(%d).response_file 不存在: %s', c, cc.response_file);
    end
  end
  if ~isempty(cc.rx_noise_acov) && (~isnumeric(cc.rx_noise_acov) || cc.rx_noise_acov(1) <= 0)
    error('ea:config', 'captures(%d).rx_noise_acov 必须是数值向量, 第一个元素 (滞后 0) > 0', c);
  end
  for i = 1:numel(fn)
    out(c).(fn{i}) = cc.(fn{i});
  end
  if isfield(caps(c), 'fileopts') && isstruct(caps(c).fileopts)
    out(c).fileopts = caps(c).fileopts;
  end
end
cfg.captures = out;
has_acov = arrayfun(@(c) ~isempty(c.rx_noise_acov), cfg.captures);
if any(has_acov) && ~all(has_acov)
  warning('ea:config', '只有部分采集给了 rx_noise_acov; RX/ADC 噪声不拆分, 按合计噪声报告');
end
cfg.noise_mode = 'lumped';
if all(has_acov), cfg.noise_mode = 'split'; end
op = cfg.budget.op_capture;
need_int(op, 'budget.op_capture', 1, nc);
if ~isempty(cfg.validation.file) && ~exist(cfg.validation.file, 'file')
  error('ea:config', '找不到 validation.file: %s', cfg.validation.file);
end
end

function a = merge(a, b, skip)
fb = fieldnames(b);
for i = 1:numel(fb)
  f = fb{i};
  if any(strcmp(f, skip))
    a.(f) = b.(f);
  elseif isfield(a, f) && isstruct(a.(f)) && isstruct(b.(f)) && numel(b.(f)) == 1
    a.(f) = merge(a.(f), b.(f), {});
  else
    a.(f) = b.(f);
  end
end
end

function need_int(v, name, lo, hi)
if ~isnumeric(v) || ~isscalar(v) || v ~= round(v) || v < lo || v > hi
  error('ea:config', '%s 必须是 %d..%d 之间的整数 (当前: %s)', name, lo, hi, mat2str(v));
end
end

function one_of(v, name, opts)
if ~ischar(v) || ~any(strcmpi(v, opts))
  error('ea:config', '%s 必须是 %s 之一', name, strjoin(opts, ' / '));
end
end
