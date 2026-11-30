function fits = ea_prepare(cfg)
%EA_PREPARE  Load every capture, split by sampling phase, sync to the PRBS, build index arrays.
%   One element of `fits` per (capture, phase). Sample n of a fit sees symbols m(n) - k,
%   k = -pre..post, with the main cursor at k = 0.

LEV = [-1 -1/3 1/3 1];
W = cfg.adc.interleave;
spu = cfg.samples_per_ui;
pre = cfg.response.pre; post = cfg.response.post;
kvec = (-pre:post)';
K = numel(kvec);
fits = struct([]);
for c = 1:numel(cfg.captures)
  cap = cfg.captures(c);
  [codes, info] = ea_load_capture(cfg, c);
  ref_sym = []; ref_jrel0 = 0;
  for p = 0:spu - 1
    sel = (p + 1:spu:numel(codes))';
    x = codes(sel) * cfg.lsb;
    N = numel(x);
    margin = pre + post + 48 + numel(cap.tx_ffe);
    sy = ea_sync(x, cfg, cap, margin);
    % Symbol array index of sample n's main symbol: (n - D) - jlo + 1.
    main_r = ((1:N)' - sy.D) - sy.jlo + 1;
    IDX = main_r - kvec';
    if min(IDX(:)) < 2 || max(IDX(:)) > numel(sy.sym)
      error('ea:prepare', '%s: 符号窗口越界 (D = %d), 请减小 response.pre/post', cap.name, sy.D);
    end
    lev = LEV(sy.sym + 1)';
    jrel = (sy.jlo:sy.jlo + numel(sy.sym) - 1)' - (1 - sy.D);
    if p == 0
      ref_sym = sy.sym; ref_jrel0 = jrel(1);
    else
      jrel = jrel + phase_offset(ref_sym, ref_jrel0, sy.sym, jrel(1), cap.name);
    end
    if strcmp(cfg.dac_lane_ref, 'prbs')
      jref = sy.m_abs1 + jrel;
    else
      jref = jrel;
    end
    f = struct();
    f.name = cap.name;
    if spu > 1, f.name = sprintf('%s φ%d', cap.name, p); end
    f.capture = c;
    f.phase = p;
    f.cap = cap;
    f.info = info;
    f.sync = sy;
    f.x = x;
    f.N = N;
    f.adcL = mod((sel - 1) + cap.adc_phase, W) + 1;
    f.nui = (0:N - 1)';
    f.kvec = kvec;
    f.K = K;
    f.IDX = IDX;
    f.lev = lev;
    f.u = ea_txffe(lev, cap.tx_ffe);
    f.jref = jref;
    f.dac_phase = cap.dac_phase;
    f.dl = [];
    f.resp = [];
    if strcmp(cfg.response.slope, 'file') && ~isempty(cap.response_file)
      f.resp = load_response(cap.response_file, cap.name);
    end
    if isempty(fits), fits = f; else, fits(end + 1) = f; end
  end
end
end

function off = phase_offset(ref, ref_j0, sym, j0, name)
% jrel of sub-stream symbol r is jrel(r) + off, such that both streams index the same transmitted symbol.
best = -1; off = 0;
L = min(numel(ref), numel(sym)) - 60;
for o = -40:40
  % sym(r) corresponds to ref(r + d) with d = (j0 + o) - ref_j0.
  d = (j0 + o) - ref_j0;
  r = (41:L)';
  rr = r + d;
  okr = rr >= 1 & rr <= numel(ref);
  m = mean(sym(r(okr)) == ref(rr(okr)));
  if m > best, best = m; off = o; end
end
if best < 0.99
  error('ea:prepare', '%s: 各采样相位的符号序列对不齐 (匹配 %.3f)', name, best);
end
end

function r = load_response(path, name)
s = load(path);
if ~isfield(s, 't') || ~isfield(s, 's')
  error('ea:config', '%s: response_file %s 需要变量 t (UI) 和 s (阶跃响应)', name, path);
end
r.t = s.t(:);
r.s = s.s(:);
if isfield(s, 'ds')
  r.ds = s.ds(:);
else
  r.ds = gradient(r.s, r.t);
end
dt = diff(r.t);
if any(dt <= 0) || max(abs(dt - dt(1))) > 1e-9 * max(1, abs(dt(1)))
  error('ea:config', '%s: response_file 的 t 必须等间隔递增', name);
end
end
