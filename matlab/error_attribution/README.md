# 112G PAM4 误差归因 (MATLAB / Octave)

只用 ADC 码 (加上已知的 PRBS 码型) 估计各误差来源对均衡后 SNR 的贡献、每个参数的 ±σ 和每一路的失配。
算法与 `src/112g_pam4/attribution/` 的 Python 版相同，信道脉冲从数据里拟合，不需要仿真器。
纯 MATLAB，不用任何工具箱；Octave 7 以上也能跑。

```matlab
addpath('matlab/error_attribution');
cfg = config_template();          % 复制成 my_config.m 后改成自己的采集
res = run_attribution(cfg);       % 打印排名/参数表/逐路失配, 图和 results.mat 写到 cfg.output.dir
```

| 文件 | 作用 |
|---|---|
| `config_template.m` | 用户要填的全部内容 (格式、位数、交织数、码型、每次采集改了什么、拟合哪些误差) |
| `run_attribution.m` | 入口 |
| `ea_response_from_sweep.m` | 用 CDR/PI 相位扫描测出阶跃响应形状 (`response.slope = 'file'` 用) |
| `ea_load_capture.m` | 读 .bin (int8..int32, 补码/偏移码, LSB/MSB 对齐, 文件头) / .mat / .csv |
| `ea_sync.m` | PRBS 同步: 判决反馈均衡 + 递推检验 8 种假设 + 用递推重建整条序列 |
| `ea_fit_mean.m` `ea_model.m` | 多次采集联合 Gauss-Newton 拟合 + 分块 HAC 误差棒 |
| `ea_fit_noise.m` `ea_budget.m` | 噪声二阶矩、均衡后 SNR 预算 |
| `ea_identifiability.m` | 单次采集的混淆方向 (Fisher 特征分解) |
| `tests/run_tests.m` | 读入格式、报错信息、PRBS13Q/PRBS31Q 同步、samples_per_ui = 2 |
| `examples/run_synthetic.m` | 从 Python 仿真器导出采集，跑 `validation` / `data_only` / `sweep` 三种模式并和 Python 结果对照 |

```bash
cd matlab/error_attribution/tests && octave --no-gui --eval run_tests
cd matlab/error_attribution/examples && octave --no-gui --eval "run_synthetic('validation')"
```

中文使用说明 (数据格式、怎么填配置、采集计划、怎么读结果、实测数据的局限) 在 Project 文档
`docs/matlab-error-attribution-guide.md` 里。
