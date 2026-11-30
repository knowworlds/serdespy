function cfg = config_template()
%CONFIG_TEMPLATE  Everything the user supplies, in one struct. Copy this file, edit, then
%   results = run_attribution(my_config());
%
% Fields marked [必填] must be set for real data; the rest have defaults (ea_check_config fills them).
% Units: codes are integers; ADC full scale is the peak-to-peak input range mapped to 2^bits codes.

cfg = struct();
cfg.name = '我的 112G 采集';

% ---------------- ADC / DAC / 时钟 ----------------
cfg.adc.bits = 8;                 % [必填] ADC 位数
cfg.adc.full_scale = 2;           % 码 → 电压的满量程 (峰峰值, 任意单位). 2 表示 ±1 FS, LSB = 2/2^bits
cfg.adc.interleave = 8;           % [必填] ADC 交织路数 W (采样序号 n mod W)
cfg.dac.interleave = 4;           % [必填] TX DAC 交织/串行化路数 Wt (符号序号 m mod Wt). 没有交织填 1
cfg.baud = 56e9;                  % 符号率 (Bd), 只用于打印 PJ 频率和时间换算
cfg.samples_per_ui = 1;           % 每 UI 采样数 (整数). >1 时按相位拆成子采集联合拟合

% ---------------- 码型 ----------------
cfg.pattern.type = 'PRBS13Q';     % 'PRBS7Q' 'PRBS9Q' 'PRBS11Q' 'PRBS13Q' 'PRBS15Q' 'PRBS23Q' 'PRBS31Q'
cfg.pattern.mapping = 'auto';     % 'gray' | 'natural' | 'auto' (由 PRBS 递推通过率判定)
cfg.pattern.polarity = 'auto';    % 'normal' | 'inverted' | 'auto'
cfg.pattern.seed = [];            % 只在 dac_lane_ref = 'prbs' 时需要: LFSR 初始状态 (例如 hex2dec('1D3'))
cfg.pattern.poly = [];            % 可选: 自定义多项式指数, 例如 [13 12 2 1]. 空 = 标准多项式, 自动试反向多项式

% DAC 路号怎么定义:
%   'capture' : L = (j + dac_phase) mod Wt, j = 每次采集第 1 个样点对应符号的相对序号 (实测数据推荐)
%   'prbs'    : L = (PRBS 绝对序号 + dac_phase) mod Wt (需要 seed, 且周期 <= 2^23)
cfg.dac_lane_ref = 'capture';

% ---------------- 文件格式 (所有采集共用, 也可在 captures(c) 里单独覆盖) ----------------
cfg.file.format = 'auto';         % 'auto' (按扩展名) | 'bin' | 'mat' | 'csv'
cfg.file.dtype = 'int16';         % .bin: 'int8' 'uint8' 'int16' 'uint16' 'int32' 'uint32'
cfg.file.coding = 'twos';         % 'twos' (有符号补码, 0 = 中点) | 'offset' (偏移二进制, 2^(bits-1) = 中点)
cfg.file.endian = 'little';       % 'little' | 'big'
cfg.file.justify = 'lsb';         % 'lsb' | 'msb' (码放在字的高位时选 msb, 会右移 wordbits-bits 位)
cfg.file.header_bytes = 0;        % .bin 文件头字节数
cfg.file.variable = '';           % .mat: 变量名 (空 = 取文件里唯一/最大的数值变量)
cfg.file.column = 1;              % .csv: 第几列 (表头行自动跳过)
cfg.file.layout = 'interleaved';  % 'interleaved' (按时间顺序) | 'lane_major' (先第 0 路全部样点, 再第 1 路 ...)

% ---------------- 每次采集 (几次采集, 每次改了什么) ----------------
% 推荐 4 次 (见使用说明): A 基准 / B DAC 交织相位 +1 / C CTLE 改一档 / D TX FFE 关
cfg.captures = struct('name', {}, 'file', {}, 'change', {}, 'tx_ffe', {}, 'adc_phase', {}, ...
                      'dac_phase', {}, 'rx_ffe', {}, 'rx_noise_acov', {}, 'response_file', {});
cfg.captures(1).name = 'A 基准';
cfg.captures(1).file = 'capture_A.bin';        % [必填]
cfg.captures(1).change = '基准';               % 说明文字
cfg.captures(1).tx_ffe = [-0.10 0.75 -0.15];   % TX FFE 抽头 [前标 主 后标...], 关掉填 1
cfg.captures(1).adc_phase = 0;                 % 第 1 个样点属于 ADC 第几路 (0 起)
cfg.captures(1).dac_phase = 0;                 % DAC 路号偏移; NaN = 自动搜索 (相对第 1 次采集)
cfg.captures(1).rx_ffe = [];                   % 可选: 芯片 DSP 实际 FFE 抽头 (用于均衡后预算); 空 = 按估计脉冲设计 MMSE FFE
cfg.captures(1).rx_noise_acov = [];            % 可选: RX 输入噪声在 ADC 处的自协方差 (滞后 0,1,2..; FS^2/V^2). 给了才能拆分 RX/ADC 噪声
cfg.captures(1).response_file = '';            % 可选: 设计模型的阶跃响应 .mat (t, s[, ds]), response.slope = 'file' 时用

cfg.captures(2) = cfg.captures(1);
cfg.captures(2).name = 'B 交织相位 +1';
cfg.captures(2).file = 'capture_B.bin';
cfg.captures(2).change = 'DAC 路与 ADC 路的对齐转 1 路';
cfg.captures(2).dac_phase = 1;

cfg.captures(3) = cfg.captures(1);
cfg.captures(3).name = 'C CTLE -12 dB';
cfg.captures(3).file = 'capture_C.bin';
cfg.captures(3).change = 'CTLE 直流增益 -17 → -12 dB';
cfg.captures(3).dac_phase = 2;

cfg.captures(4) = cfg.captures(1);
cfg.captures(4).name = 'D TX FFE 关';
cfg.captures(4).file = 'capture_D.bin';
cfg.captures(4).change = 'TX FFE 关';
cfg.captures(4).tx_ffe = 1;
cfg.captures(4).dac_phase = 3;

% ---------------- 拟合哪些误差 ----------------
cfg.fit.impairments = {'adc_offset', 'adc_gain', 'adc_skew', 'dac_offset', 'dac_gain', 'dac_skew', ...
                       'thd', 'pj', 'rj'};
cfg.fit.pj_freq = 'auto';         % 'auto' (扫描, 无显著峰则关闭) | 数值 (周期/UI)
cfg.fit.iterations = 6;           % Gauss-Newton 迭代次数
cfg.fit.block = 256;              % HAC 分块长度 (样点)
cfg.fit.noise_lags = 3;           % 噪声二阶矩用到的滞后数 (拆分模式)

% ---------------- 信道/脉冲响应 (从数据估计) ----------------
cfg.response.pre = 8;             % 主游标之前的抽头数
cfg.response.post = 58;           % 主游标之后的抽头数 (应覆盖反射)
cfg.response.slope = 'bandlimited';  % 脉冲斜率 P'(t) 从哪里来: 'bandlimited' (只用数据) | 'file' (用 response_file 的形状)
% response_file 没有设计模型时, 可以用 CDR/PI 相位扫描测出来 (每个模拟设置一次, 见使用说明):
%   sw = cfg; sw.captures = <同一设置在 16 个 PI 相位下的采集>; sw.sweep.phase_ui = (0:15)/16;
%   ea_response_from_sweep(sw, 'response_A.mat');   % sw.sweep.f_max_ui = 1.5 (低通, 周期/UI)

% ---------------- 接收端 DSP (均衡后预算) ----------------
cfg.rx.ffe_taps = 12;             % 没给 rx_ffe 时设计的 FFE 长度
cfg.rx.ffe_main = 4;              % 主抽头位置 (1 起)
cfg.budget.op_capture = 1;        % 在哪次采集的工作点上算误差预算

% ---------------- 输出 ----------------
cfg.output.dir = 'attribution_out';
cfg.output.plots = true;
cfg.output.verbose = true;
cfg.output.font = '';            % 图中中文字体; 空 = 自动 (Octave 用 WenQuanYi Micro Hei)

% ---------------- 仿真验证 (实测数据留空) ----------------
cfg.validation.file = '';         % export_captures.py 写出的 validation.mat; 给了就打印 z 值和 Python 对照
end
