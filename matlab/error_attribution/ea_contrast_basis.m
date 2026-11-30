function B = ea_contrast_basis(w, g)
%EA_CONTRAST_BASIS  Orthonormal W x (W-g) basis of lane vectors with zero mean in each class mod g.
%   The lane mean of an offset/gain/skew is the same as the DC/AGC/CDR phase and is not a mismatch.
%   With samples_per_ui > 1 each phase sub-stream only sees lanes of one class mod g = gcd(W, spu),
%   so the class means alias with that stream's own beta / pulse and are dropped too.
if nargin < 2 || isempty(g), g = 1; end
B = zeros(w, max(w - g, 0));
col = 0;
for c = 1:g
  ix = c:g:w;
  for j = 1:numel(ix) - 1
    col = col + 1;
    B(ix(1:j), col) = 1;
    B(ix(j + 1), col) = -j;
    B(:, col) = B(:, col) / norm(B(:, col));
  end
end
end
