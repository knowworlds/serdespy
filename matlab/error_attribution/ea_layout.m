function lay = ea_layout(W, Wt, K, g)
%EA_LAYOUT  Index bookkeeping of the parameter vector (see ea_model for the column order).
%   g = number of ADC lane classes (gcd(W, samples_per_ui)), see ea_contrast_basis.
if nargin < 4, g = 1; end
a = W - g; b = Wt - 1;
lay.W = W; lay.g = g; lay.Wt = Wt; lay.K = K;
lay.sO = (1:a)'; lay.sG = a + (1:a)'; lay.sD = 2 * a + (1:a)';
lay.so = 3 * a + (1:b)'; lay.sg = 3 * a + b + (1:b)'; lay.st = 3 * a + 2 * b + (1:b)';
lay.a2 = 3 * a + 3 * b + 1; lay.a3 = lay.a2 + 1;
lay.Ns = lay.a3;
lay.Kl = K + 3;           % h(K), beta, pjc, pjs
lay.lh = (1:K)'; lay.lbeta = K + 1; lay.lpj = [K + 2; K + 3];
lay.group = cell(lay.Ns, 1);
lay.name = cell(lay.Ns, 1);
spec = {'adc_off', lay.sO, 'adc_lane'; 'adc_gain', lay.sG, 'adc_lane'; 'adc_skew', lay.sD, 'adc_lane'; ...
        'dac_off', lay.so, 'dac_lane'; 'dac_gain', lay.sg, 'dac_lane'; 'dac_skew', lay.st, 'dac_lane'};
for s = 1:size(spec, 1)
  ix = spec{s, 2};
  for j = 1:numel(ix)
    lay.group{ix(j)} = spec{s, 3};
    lay.name{ix(j)} = sprintf('%s[%d]', spec{s, 1}, j);
  end
end
lay.group{lay.a2} = 'thd'; lay.name{lay.a2} = 'a2';
lay.group{lay.a3} = 'thd'; lay.name{lay.a3} = 'a3';
end
