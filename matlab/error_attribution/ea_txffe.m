function u = ea_txffe(lev, c)
%EA_TXFFE  u(m) = sum_i c(i) a(m - (i - main)), main = largest |c|. Zero outside the array.
lev = lev(:);
c = c(:)';
[~, cm] = max(abs(c));
u = zeros(size(lev));
L = numel(lev);
for i = 1:numel(c)
  sh = i - cm;
  if sh >= 0
    u(1 + sh:L) = u(1 + sh:L) + c(i) * lev(1:L - sh);
  else
    u(1:L + sh) = u(1:L + sh) + c(i) * lev(1 - sh:L);
  end
end
end
