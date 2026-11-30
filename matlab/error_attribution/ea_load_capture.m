function [codes, info] = ea_load_capture(cfg, c)
%EA_LOAD_CAPTURE  Read the ADC codes of capture c as signed integers (0 = mid-scale), checked against cfg.
%   Formats: .bin (raw int8/uint8/int16/uint16/int32/uint32, two's complement or offset binary,
%   LSB- or MSB-justified), .mat (one numeric variable), .csv/.txt (one column, header lines skipped).

cap = cfg.captures(c);
opt = cfg.file;
if isfield(cap, 'fileopts') && isstruct(cap.fileopts)
  f = fieldnames(cap.fileopts);
  for i = 1:numel(f), opt.(f{i}) = cap.fileopts.(f{i}); end
end
path = cap.file;
fmt = lower(opt.format);
[~, ~, ext] = fileparts(path);
if strcmp(fmt, 'auto')
  switch lower(ext)
    case {'.bin', '.raw', '.dat'}, fmt = 'bin';
    case '.mat', fmt = 'mat';
    case {'.csv', '.txt'}, fmt = 'csv';
    otherwise
      error('ea:load', '%s: 无法从扩展名 ''%s'' 判断格式, 请设置 cfg.file.format', path, ext);
  end
end
bits = cfg.adc.bits;
where = sprintf('采集 %d (%s), 文件 %s', c, cap.name, path);

switch fmt
  case 'bin'
    raw = read_bin(path, opt, where);
    wordbits = 8 * bytes_of(opt.dtype);
    if bits > wordbits
      error('ea:load', '%s: adc.bits = %d 大于数据类型 %s 的位数', where, bits, opt.dtype);
    end
    if strcmpi(opt.justify, 'msb') && wordbits > bits
      raw = floor(raw / 2^(wordbits - bits));
    end
  case 'mat'
    raw = read_mat(path, opt, where);
  case 'csv'
    raw = read_csv(path, opt, where);
  otherwise
    error('ea:load', '%s: 未知格式 %s (bin / mat / csv)', where, fmt);
end
raw = double(raw(:));
if any(~isfinite(raw))
  error('ea:load', '%s: 数据里有 NaN/Inf', where);
end
if any(raw ~= round(raw))
  error('ea:load', ['%s: 数据不是整数码. 如果文件里是电压, 请先换算成码 ' ...
                   '(code = round(V / LSB)), 或检查 dtype/列号'], where);
end

coding = lower(opt.coding);
if strcmp(coding, 'offset')
  codes = raw - 2^(bits - 1);
elseif strcmp(coding, 'twos')
  codes = raw;
  if any(strcmpi(opt.dtype, {'uint8', 'uint16', 'uint32'})) && strcmp(fmt, 'bin')
    % Unsigned words holding two's complement codes: sign-extend from `bits`.
    codes = mod(raw, 2^bits);
    codes(codes >= 2^(bits - 1)) = codes(codes >= 2^(bits - 1)) - 2^bits;
  end
else
  error('ea:load', 'file.coding 必须是 twos 或 offset');
end

lo = cfg.code_min; hi = cfg.code_max;
% Wrong twos/offset choice inside the word flips the sign bit: the signal then sits at both rails.
half = 2^(bits - 1);
flipped = mod(mod(codes, 2^bits) + half, 2^bits);
flipped(flipped >= half) = flipped(flipped >= half) - 2^bits;
if mean(abs(codes) > 0.75 * half) > 0.3 && mean(abs(flipped) > 0.75 * half) < 0.05
  if strcmp(coding, 'twos'), alt = 'offset'; else, alt = 'twos'; end
  error('ea:load', ['%s: 大部分样点挤在满量程两端, 把符号位翻转后才落在中间: ' ...
                    '编码选错了, 试试 file.coding = ''%s''.'], where, alt);
end
if min(codes) < lo || max(codes) > hi
  hint = '';
  if strcmp(coding, 'twos') && min(raw) >= 0 && max(raw) <= 2^bits - 1 && mean(raw) > 2^(bits - 2)
    hint = ' 数据全为非负且均值接近中点, 可能是偏移二进制: 试试 file.coding = ''offset''.';
  elseif max(abs(codes)) > 2^bits
    hint = sprintf([' 码的范围像是 %d 位以上: 检查 adc.bits, 或码是否放在字的高位 ' ...
                    '(file.justify = ''msb'').'], ceil(log2(max(abs(codes)) + 1)) + 1);
  end
  error('ea:load', '%s: 码超出 %d 位范围 [%d, %d] (实际 [%d, %d]).%s', ...
        where, bits, lo, hi, min(codes), max(codes), hint);
end

n = numel(codes);
W = cfg.adc.interleave;
spu = cfg.samples_per_ui;
min_n = 64 * W * spu + 256 * spu;
if n < min_n
  error('ea:load', '%s: 只有 %d 个样点, 至少需要 %d (建议 >= 16384 / UI)', where, n, min_n);
end
if strcmpi(opt.layout, 'lane_major')
  if mod(n, W) ~= 0
    error('ea:load', '%s: layout = lane_major 但样点数 %d 不是 W = %d 的整数倍', where, n, W);
  end
  codes = reshape(reshape(codes, n / W, W).', [], 1);
elseif ~strcmpi(opt.layout, 'interleaved')
  error('ea:load', 'file.layout 必须是 interleaved 或 lane_major');
end
if mod(n, spu) ~= 0
  codes = codes(1:spu * floor(n / spu));
end

span = max(codes) - min(codes);
if span < 8
  error('ea:load', '%s: 码几乎不变 (范围 %d LSB): 是否采到了信号? 检查 TX 是否在发 PRBS', where, span);
end
clipped = sum(codes == lo | codes == hi);
info = struct('file', path, 'format', fmt, 'n', numel(codes), 'clipped', clipped, ...
              'clip_frac', clipped / numel(codes), 'min', min(codes), 'max', max(codes));
if info.clip_frac > 1e-3
  warning('ea:load', '%s: %.2f%% 的样点在满量程 (削顶). 削顶不在模型里, 会使估计偏差; 建议降低 VGA 增益', ...
          where, 100 * info.clip_frac);
end
if abs(mean(codes)) > 0.25 * 2^(bits - 1)
  warning('ea:load', '%s: 码的均值 %.1f LSB 离中点很远: 检查 file.coding (twos/offset)', where, mean(codes));
end
end

function raw = read_bin(path, opt, where)
fid = fopen(path, 'r', endian_flag(opt.endian));
if fid < 0, error('ea:load', '%s: 打不开文件', where); end
cleaner = onCleanup(@() fclose(fid));
if opt.header_bytes > 0
  fseek(fid, opt.header_bytes, 'bof');
end
raw = fread(fid, Inf, ['*' lower(opt.dtype)]);
info = dir(path);
payload = info.bytes - opt.header_bytes;
if mod(payload, bytes_of(opt.dtype)) ~= 0
  warning('ea:load', '%s: 文件长度 %d 字节不是 %s 的整数倍, 末尾 %d 字节被丢弃: 检查 dtype/header_bytes', ...
          where, payload, opt.dtype, mod(payload, bytes_of(opt.dtype)));
end
end

function f = endian_flag(e)
if strcmpi(e, 'big'), f = 'ieee-be'; else, f = 'ieee-le'; end
end

function b = bytes_of(dtype)
switch lower(dtype)
  case {'int8', 'uint8'}, b = 1;
  case {'int16', 'uint16'}, b = 2;
  case {'int32', 'uint32'}, b = 4;
  otherwise, error('ea:load', 'file.dtype 不支持: %s', dtype);
end
end

function raw = read_mat(path, opt, where)
s = load(path);
names = fieldnames(s);
if ~isempty(opt.variable)
  if ~isfield(s, opt.variable)
    error('ea:load', '%s: 没有变量 ''%s'' (文件里有: %s)', where, opt.variable, strjoin(names', ', '));
  end
  raw = s.(opt.variable);
else
  best = 0; raw = [];
  for i = 1:numel(names)
    v = s.(names{i});
    if isnumeric(v) && numel(v) > best
      best = numel(v); raw = v;
    end
  end
  if isempty(raw)
    error('ea:load', '%s: 文件里没有数值变量', where);
  end
end
if ~isvector(raw)
  error('ea:load', '%s: 变量是 %s 矩阵, 需要向量 (多次采集请分成多个文件)', where, mat2str(size(raw)));
end
end

function raw = read_csv(path, opt, where)
fid = fopen(path, 'r');
if fid < 0, error('ea:load', '%s: 打不开文件', where); end
txt = fread(fid, Inf, '*char')';
fclose(fid);
lines = regexp(txt, '\r?\n', 'split');
col = opt.column;
raw = zeros(numel(lines), 1);
k = 0;
for i = 1:numel(lines)
  ln = strtrim(lines{i});
  if isempty(ln), continue; end
  parts = regexp(ln, '[,;\t ]+', 'split');
  if numel(parts) < col
    error('ea:load', '%s 第 %d 行只有 %d 列, 需要第 %d 列', where, i, numel(parts), col);
  end
  v = str2double(parts{col});
  if isnan(v)
    if k == 0, continue; end
    error('ea:load', '%s 第 %d 行不是数字: %s', where, i, ln);
  end
  k = k + 1;
  raw(k) = v;
end
raw = raw(1:k);
end
