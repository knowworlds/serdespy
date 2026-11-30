function [q, s1, info] = ea_slope(h, kvec, mode, resp)
%EA_SLOPE  Pulse slope q(k) = P'(k) and step slope s1(k) = S'(k) at the baud points of the fitted pulse h.
%   With one sample per UI only P(k) is observed, so the slope needs a shape assumption:
%   'bandlimited' : Fourier-interpolate h (assumes little pulse energy above baud/2)
%   'file'        : shape of a design/measured step response, aligned to h by delay and gain
%   Timing parameters (skew, PJ, RJ in mUI) scale with this slope; the error budget does not.

h = h(:);
K = numel(h);
info = struct('mode', mode, 'delay', NaN, 'gain', NaN, 'r2', NaN);
switch mode
  case 'bandlimited'
    nf = 2^nextpow2(8 * K);
    hp = zeros(nf, 1);
    hp(1:K) = h;
    f = [0:nf / 2 - 1, 0, -nf / 2 + 1:-1]' / nf;
    q = real(ifft(fft(hp) .* (2i * pi * f)));
    q = q(1:K);
    s1 = cumsum(q);
  case 'file'
    t = resp.t; ds = resp.ds;
    pg = resp.s - interp1(t, resp.s, t - 1, 'linear', 0);
    P = @(tt) interp1(t, pg, tt, 'linear', 0);
    if isfield(resp, 'tau') && ~isempty(resp.tau)
      tau = resp.tau;
    else
      % Coarse delay search, then golden-section refinement.
      [~, ipk] = max(abs(pg));
      cand = t(ipk) + (-3:1/32:3);
      err = zeros(size(cand));
      for i = 1:numel(cand)
        err(i) = misfit(h, P(kvec + cand(i)));
      end
      [~, i] = min(err);
      a = cand(max(i - 1, 1)); b = cand(min(i + 1, numel(cand)));
      g = (sqrt(5) - 1) / 2;
      for it = 1:30
        c1 = b - g * (b - a); c2 = a + g * (b - a);
        if misfit(h, P(kvec + c1)) < misfit(h, P(kvec + c2)), b = c2; else, a = c1; end
      end
      tau = (a + b) / 2;
    end
    p = P(kvec + tau);
    alpha = (p' * h) / (p' * p);
    s1 = alpha * interp1(t, ds, kvec + tau, 'linear', 0);
    s1m = alpha * interp1(t, ds, kvec - 1 + tau, 'linear', 0);
    q = s1 - s1m;
    info.delay = tau;
    info.gain = alpha;
    info.r2 = 1 - sum((h - alpha * p).^2) / sum(h.^2);
  otherwise
    error('ea:config', 'response.slope 未知: %s', mode);
end
end

function e = misfit(h, p)
a = (p' * h) / max(p' * p, eps);
e = sum((h - a * p).^2);
end
