function res = run_synthetic(mode)
%RUN_SYNTHETIC  End-to-end check on captures exported from the Python simulator.
%   run_synthetic('validation')  slope shape from the design response, chip FFE and RX noise
%                                autocovariance given: must reproduce the Python estimates
%   run_synthetic('data_only')   only the ADC codes (what real data usually gives):
%                                bandlimited slope, lumped noise, MMSE FFE, auto DAC phase
%   run_synthetic('sweep')       like data_only, but the slope shape of setting A/B/D comes from a
%                                16-point PI phase sweep (ea_response_from_sweep); C keeps its design file
%   Data is exported once to examples/synthetic/ (needs python3 with numpy/scipy).
if nargin < 1, mode = 'validation'; end
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(root);
syn = fullfile(here, 'synthetic');
repo = fileparts(fileparts(root));
exporter = fullfile(repo, 'src', '112g_pam4', 'attribution', 'export_captures.py');
nsweep = 0;
if strcmp(mode, 'sweep'), nsweep = 16; end
if ~exist(fullfile(syn, 'synthetic_config.m'), 'file') || ...
   (nsweep > 0 && ~exist(fullfile(syn, 'sweep', 'sweep_config.m'), 'file'))
  cmd = sprintf('python3 "%s" --out "%s" --sweep %d', exporter, syn, nsweep);
  fprintf('导出仿真采集: %s\n', cmd);
  [st, out] = system(cmd);
  if st ~= 0, error('ea:example', '导出失败:\n%s', out); end
end
addpath(syn);
cfg = synthetic_config();
cfg.output.dir = fullfile(here, ['out_' mode]);
switch mode
  case 'validation'
  case {'data_only', 'sweep'}
    cfg.dac_lane_ref = 'capture';
    cfg.response.slope = 'bandlimited';
    for c = 1:numel(cfg.captures)
      cfg.captures(c).rx_ffe = [];
      cfg.captures(c).rx_noise_acov = [];
      cfg.captures(c).response_file = '';
      if c > 1, cfg.captures(c).dac_phase = NaN; end
    end
    if strcmp(mode, 'sweep')
      addpath(fullfile(syn, 'sweep'));
      rf = fullfile(syn, 'response_sweep_A.mat');
      ea_response_from_sweep(sweep_config(), rf);
      cfg.response.slope = 'file';
      for c = [1 2 4]
        cfg.captures(c).response_file = rf;
      end
      cfg.captures(3).response_file = fullfile(syn, 'response_C.mat');
    end
  otherwise
    error('ea:example', 'mode 必须是 validation / data_only / sweep');
end
res = run_attribution(cfg);
end
