function w = ea_strwidth(s)
%EA_STRWIDTH  Terminal display width: CJK counts 2. Octave chars are UTF-8 bytes, MATLAB chars are UTF-16.
d = double(s);
if exist('OCTAVE_VERSION', 'builtin')
  w = sum(d < 128) + sum(d >= 192 & d < 224) + 2 * sum(d >= 224);
else
  w = sum(d < 11904) + 2 * sum(d >= 11904);
end
end
