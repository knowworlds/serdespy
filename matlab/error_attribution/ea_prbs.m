function out = ea_prbs(cmd, varargin)
%EA_PRBS  PRBS helpers. Bits obey b(i) = XOR_e b(i - e) over the polynomial exponents e.
%   e = ea_prbs('poly', 'PRBS13Q')             exponents, e.g. [13 12 2 1]
%   n = ea_prbs('order', 'PRBS31Q')
%   b = ea_prbs('bits', e, seed, nbits)        LFSR output from state `seed` (bit j = b(-1-j))
%   s = ea_prbs('symbols', b, mapping)         bit pairs (MSB first) -> symbols 0..3
%   b = ea_prbs('tobits', s, mapping)
%   ok = ea_prbs('recur_ok', b, e)             ok(i) for bits i = n+1..end
%   e2 = ea_prbs('reciprocal', e)
%   g = ea_prbs('extend', b, e, i0, lo, hi)    regenerate bits lo..hi from the clean run b(i0 : i0+n-1)

switch cmd
  case 'poly'
    out = poly_of(varargin{1});
  case 'order'
    out = max(poly_of(varargin{1}));
  case 'bits'
    [e, seed, nb] = varargin{:};
    n = max(e);
    pre = bitget(uint64(seed), 1:n);
    g = zeros(1, n + nb);
    g(1:n) = double(fliplr(pre));  % g(n) = b(-1) = seed bit 0
    for i = n + 1:n + nb
      g(i) = mod(sum(g(i - e)), 2);
    end
    out = g(n + 1:end);
  case 'symbols'
    [b, mapping] = varargin{:};
    b = reshape(b(1:2 * floor(numel(b) / 2)), 2, []);
    v = 2 * b(1, :) + b(2, :);
    if strcmp(mapping, 'gray')
      lut = [0 1 3 2];          % 00->0 01->1 10->3 11->2
    else
      lut = [0 1 2 3];
    end
    out = lut(v + 1);
  case 'tobits'
    [s, mapping] = varargin{:};
    if strcmp(mapping, 'gray')
      msb = [0 0 1 1]; lsb = [0 1 1 0];
    else
      msb = [0 0 1 1]; lsb = [0 1 0 1];
    end
    s = s(:)';
    out = reshape([msb(s + 1); lsb(s + 1)], 1, []);
  case 'recur_ok'
    [b, e] = varargin{:};
    n = max(e);
    b = b(:)';
    acc = zeros(1, numel(b) - n);
    for k = 1:numel(e)
      acc = acc + b(n + 1 - e(k):end - e(k));
    end
    out = b(n + 1:end) == mod(acc, 2);
  case 'reciprocal'
    e = varargin{1};
    n = max(e);
    out = sort([n, n - e(e ~= n)], 'descend');
  case 'extend'
    [b, e, i0, lo, hi] = varargin{:};
    n = max(e);
    off = 1 - lo;
    g = nan(1, hi - lo + 1);
    g(i0 + off:i0 + n - 1 + off) = b(i0:i0 + n - 1);
    for i = i0 + n:hi
      g(i + off) = mod(sum(g(i - e + off)), 2);
    end
    lowe = e(e ~= n);
    for i = i0 + n - 1:-1:lo + n
      g(i - n + off) = mod(g(i + off) + sum(g(i - lowe + off)), 2);
    end
    out = g;
  otherwise
    error('ea:prbs', 'unknown command %s', cmd);
end
end

function e = poly_of(name)
switch upper(name)
  case 'PRBS7Q', e = [7 6];
  case 'PRBS9Q', e = [9 5];
  case 'PRBS11Q', e = [11 9];
  case 'PRBS13Q', e = [13 12 2 1];
  case 'PRBS15Q', e = [15 14];
  case 'PRBS23Q', e = [23 18];
  case 'PRBS31Q', e = [31 28];
  otherwise
    error('ea:config', 'pattern.type ''%s'' 不支持 (PRBS7Q/9Q/11Q/13Q/15Q/23Q/31Q)', name);
end
end
