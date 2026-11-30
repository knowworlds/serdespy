function run_tests()
%RUN_TESTS  Self-contained checks of the loader, PRBS sync and the samples_per_ui > 1 path.
%   cd matlab/error_attribution/tests; run_tests
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));
addpath(here);
tmp = tempname();
mkdir(tmp);
cleaner = onCleanup(@() rmdir_quiet(tmp));
npass = 0; nfail = 0;
tests = {@t_loader_formats, @t_loader_errors, @t_sync_prbs13_inverted, @t_sync_prbs31_natural, ...
         @t_run_spu2};
for i = 1:numel(tests)
  name = func2str(tests{i});
  try
    tests{i}(tmp);
    fprintf('PASS  %s\n', name);
    npass = npass + 1;
  catch err
    fprintf('FAIL  %s: %s\n', name, err.message);
    nfail = nfail + 1;
  end
end
fprintf('%d passed, %d failed\n', npass, nfail);
if nfail > 0, error('ea:test', '%d test(s) failed', nfail); end
end

function cfg = base_cfg(file)
cfg = config_template();
cfg.captures = cfg.captures(1);
cfg.captures(1).file = file;
cfg.output.plots = false;
cfg.output.verbose = false;
end

function t_loader_formats(tmp)
codes = make_test_signal(struct('nsym', 4096));
cfg = base_cfg('');
cfg = ea_check_config_noexist(cfg);
W = cfg.adc.interleave;
cases = {};
f = fullfile(tmp, 'twos.bin'); write_bin(f, codes, 'int16', 'ieee-le');
cases{end + 1} = {f, struct('dtype', 'int16', 'coding', 'twos')};
f = fullfile(tmp, 'offset.bin'); write_bin(f, codes + 128, 'uint16', 'ieee-be');
cases{end + 1} = {f, struct('dtype', 'uint16', 'coding', 'offset', 'endian', 'big')};
f = fullfile(tmp, 'msb.bin'); write_bin(f, codes * 256, 'int16', 'ieee-le');
cases{end + 1} = {f, struct('dtype', 'int16', 'justify', 'msb')};
f = fullfile(tmp, 'hdr.bin'); fid = fopen(f, 'w'); fwrite(fid, zeros(1, 32), 'uint8');
fwrite(fid, codes, 'int8'); fclose(fid);
cases{end + 1} = {f, struct('dtype', 'int8', 'header_bytes', 32)};
f = fullfile(tmp, 'codes.csv'); fid = fopen(f, 'w'); fprintf(fid, 'time,code\n');
fprintf(fid, '%d,%d\n', [(1:numel(codes)); codes']); fclose(fid);
cases{end + 1} = {f, struct('column', 2)};
f = fullfile(tmp, 'codes.mat'); adc = int16(codes); junk = 1; save('-v7', f, 'adc', 'junk'); %#ok<NASGU>
cases{end + 1} = {f, struct('variable', '')};
f = fullfile(tmp, 'lanes.bin'); write_bin(f, reshape(reshape(codes, W, []).', [], 1), 'int16', 'ieee-le');
cases{end + 1} = {f, struct('dtype', 'int16', 'layout', 'lane_major')};
for i = 1:numel(cases)
  c = cfg;
  c.captures(1).file = cases{i}{1};
  o = cases{i}{2};
  fn = fieldnames(o);
  for j = 1:numel(fn), c.file.(fn{j}) = o.(fn{j}); end
  got = ea_load_capture(c, 1);
  assert(isequal(got(:), codes(:)), sprintf('%s: codes differ', cases{i}{1}));
end
end

function t_loader_errors(tmp)
codes = make_test_signal(struct('nsym', 4096));
cfg = ea_check_config_noexist(base_cfg(''));
f = fullfile(tmp, 'off.bin'); write_bin(f, codes + 128, 'uint16', 'ieee-le');
cfg.captures(1).file = f; cfg.file.dtype = 'uint16'; cfg.file.coding = 'twos';
expect_error(@() ea_load_capture(cfg, 1), 'offset');
f = fullfile(tmp, 'wide.bin'); write_bin(f, codes * 256, 'int16', 'ieee-le');
cfg.captures(1).file = f; cfg.file.dtype = 'int16';
expect_error(@() ea_load_capture(cfg, 1), 'msb');
f = fullfile(tmp, 'short.bin'); write_bin(f, codes(1:300), 'int16', 'ieee-le');
cfg.captures(1).file = f;
expect_error(@() ea_load_capture(cfg, 1), '16384');
f = fullfile(tmp, 'v.mat'); adc = codes; save('-v7', f, 'adc'); %#ok<NASGU>
cfg.captures(1).file = f; cfg.file.variable = 'samples';
expect_error(@() ea_load_capture(cfg, 1), 'adc');
c2 = base_cfg(fullfile(tmp, 'does_not_exist.bin'));
expect_error(@() ea_check_config(c2), 'does_not_exist');
c3 = base_cfg(f); c3.adc.interleave = 0;
expect_error(@() ea_check_config(c3), 'interleave');
end

function t_sync_prbs13_inverted(~)
codes = make_test_signal(struct('polarity', 'inverted', 'nsym', 16384));
cfg = ea_check_config_noexist(base_cfg(''));
s = ea_sync(codes, cfg, cfg.captures(1), 40);
assert(strcmp(s.mapping, 'gray') && strcmp(s.polarity, 'inverted'), 'wrong hypothesis');
assert(s.rate > 0.99, sprintf('recurrence pass rate %.3f', s.rate));
end

function t_sync_prbs31_natural(~)
codes = make_test_signal(struct('pattern', 'PRBS31Q', 'mapping', 'natural', 'nsym', 16384, ...
                                'seed', 12345));
cfg = base_cfg('');
cfg.pattern.type = 'PRBS31Q';
cfg = ea_check_config_noexist(cfg);
s = ea_sync(codes, cfg, cfg.captures(1), 40);
assert(strcmp(s.mapping, 'natural'), 'wrong mapping');
assert(s.rate > 0.99 && s.sym_errors < 20, sprintf('rate %.3f, %d symbol errors', s.rate, s.sym_errors));
end

function t_run_spu2(tmp)
codes = make_test_signal(struct('spu', 2, 'nsym', 16384));
f = fullfile(tmp, 'spu2.bin'); write_bin(f, codes, 'int16', 'ieee-le');
cfg = base_cfg(f);
cfg.samples_per_ui = 2;
cfg.fit.impairments = {'adc_offset', 'adc_gain', 'adc_skew', 'dac_offset', 'dac_gain', 'rj'};
cfg.response.post = 24;
cfg.output.dir = fullfile(tmp, 'out');
res = run_attribution(cfg);
assert(isfield(res, 'budget') && all(isfinite(res.budget.share)), 'budget not finite');
assert(numel(res.fit_names) == 2, sprintf('expected 2 phase sub-captures, got %d', numel(res.fit_names)));
end

function cfg = ea_check_config_noexist(cfg)
% Config checks without needing the capture file on disk.
f = [tempname() '.bin'];
fid = fopen(f, 'w'); fwrite(fid, zeros(1, 2), 'int16'); fclose(fid);
file0 = cfg.captures(1).file;
cfg.captures(1).file = f;
cfg = ea_check_config(cfg);
cfg.captures(1).file = file0;
delete(f);
end

function write_bin(f, v, dtype, endian)
fid = fopen(f, 'w', endian);
fwrite(fid, v, dtype);
fclose(fid);
end

function expect_error(fn, needle)
try
  fn();
catch err
  assert(~isempty(strfind(err.message, needle)), ...
         sprintf('error message lacks ''%s'': %s', needle, err.message));
  return;
end
error('ea:test', 'expected an error mentioning ''%s''', needle);
end

function rmdir_quiet(d)
if exist(d, 'dir')
  if exist('OCTAVE_VERSION', 'builtin'), confirm_recursive_rmdir(false); end
  rmdir(d, 's');
end
end
