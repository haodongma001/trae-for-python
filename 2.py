# -*- coding: utf-8 -*-
"""
直接希尔伯特变换计算互相关
- 不用傅里叶变换，不用复数
- 输入：命令行拖入两个数据文件
- 输出：弹窗 + 保存互相关图像，打印相关峰位置
- 峰值处做三点抛物线插值，得到亚采样时延
"""

import sys

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ── 1. 读数据 ──────────────────────────────────────────
def read_signal(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    data = [float(ln.split()[0]) for ln in lines[2:]]   # 跳过前 2 行头
    return np.array(data, dtype=float)


# 支持：命令行参数 或 交互拖入
def clean(p):
    return p.strip().lstrip("\ufeff").strip().strip('"').strip("'")


if len(sys.argv) >= 3:
    path1, path2 = clean(sys.argv[1]), clean(sys.argv[2])
else:
    path1 = clean(input("拖入文件 1："))
    path2 = clean(input("拖入文件 2："))

x = read_signal(path1)
y = read_signal(path2)
N = len(x)
dt = 20   # 采样间隔 μs
print(f"样本数 N = {N}，采样间隔 = {dt} μs")


# ── 2. 直接希尔伯特变换 ─────────────────────────────────
# h[n] = (1/π) Σ_{k≠n} sig[k]/(n-k)，仍是 O(N²) 的直接求和，
# 只是把内层循环换成 numpy 向量运算（不涉及 FFT、不涉及复数）
def hilbert_direct(sig):
    N = len(sig)
    k = np.arange(N, dtype=float)
    h = np.empty(N)
    for n in range(N):
        d = n - k          # n - k
        d[n] = np.inf      # 第 n 项应跳过 → sig[n]/(π·∞) = 0
        h[n] = np.sum(sig / (np.pi * d))
    return h


print("希尔伯特变换中（O(N²)）...")
xh = hilbert_direct(x)
yh = hilbert_direct(y)

# ── 3. 包络 ────────────────────────────────────────────
Ax = np.sqrt(x**2 + xh**2)
Ay = np.sqrt(y**2 + yh**2)


# 滑动平均（用于平滑互相关结果，不在包络上平滑以免丢失延迟关系）
def smooth(arr, win=11):
    out = arr.copy()
    half = win // 2
    for i in range(len(arr)):
        lo = max(0, i - half)
        hi = min(len(arr), i + half + 1)
        out[i] = np.mean(arr[lo:hi])
    return out


# ── 4. 互相关 ──────────────────────────────────────────
# r(τ) = Σ a[n]·b[n+τ] / N，同样是 O(N²) 直接求和
def xcorr_direct(a, b):
    N = len(a)
    lags = np.arange(-N + 1, N)
    r = np.empty(2 * N - 1)
    for i, tau in enumerate(lags):
        if tau >= 0:
            r[i] = np.dot(a[:N - tau], b[tau:]) / N
        else:
            r[i] = np.dot(a[-tau:], b[:N + tau]) / N
    return lags, r


print("互相关中（O(N²)）...")
lags_env, r_env = xcorr_direct(Ax, Ay)
lags_raw, r_raw = xcorr_direct(x, y)


# ── 5. 归一化 + 平滑互相关曲线 ─────────────────────────
def normalize(r, a, b):
    return r / np.sqrt(np.sum(a**2) / N * np.sum(b**2) / N)


rho_env = normalize(r_env, Ax, Ay)
rho_raw = normalize(r_raw, x, y)

# 只平滑希尔伯特包络互相关曲线（消除锯齿）
rho_env_s = smooth(rho_env, win=11)


# ── 6. 找峰 ────────────────────────────────────────────
def find_peak(lags, rho):
    idx = int(np.argmax(np.abs(rho)))
    return lags[idx], rho[idx], idx


peak_env_lag, peak_env_val, _ = find_peak(lags_env, rho_env_s)
peak_raw_lag, peak_raw_val, _ = find_peak(lags_raw, rho_raw)

print(f"\n{'方法':<16} {'peak lag':>9} {'时延(μs)':>10} {'归一化值':>10}")
print("-" * 50)
print(f"{'希尔伯特包络互相关':<16} {peak_env_lag:>9} {peak_env_lag*dt:>10} {peak_env_val:>10.4f}")
print(f"{'原始信号互相关':<16} {peak_raw_lag:>9} {peak_raw_lag*dt:>10} {peak_raw_val:>10.4f}")


# ---- 三点抛物线插值：用峰及左右各一点拟合抛物线，顶点就是亚采样峰位 ----
def parabolic_peak(rho, idx):
    a = np.abs(rho)
    if 0 < idx < len(a) - 1:
        y0, y1, y2 = a[idx - 1], a[idx], a[idx + 1]
        den = y0 - 2 * y1 + y2
        return 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return 0.0


idx_env = int(np.argmax(np.abs(rho_env_s)))      # 峰的下标（不是 lag 本身）
d_env = parabolic_peak(rho_env_s, idx_env)       # 亚采样修正量（单位：采样点）
lag_env_f = lags_env[idx_env] + d_env            # 插值后的 lag
tau_env_f = lag_env_f * dt                       # 插值后的时延（μs）

print("\n三点抛物线插值（希尔伯特包络）：")
print(f"  lag = {lag_env_f:.2f} 采样点  →  τ = {tau_env_f:.2f} μs")
print(f"（本程序 lag < 0 表示文件2比文件1先到；整数点分辨率 ±{dt/2:.1f} μs）")

# ── 7. 画图 ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(lags_env, rho_env_s, lw=0.8, color='#ff7f0e', label='Hilbert envelope (smoothed)')
ax.plot(lags_env, rho_env, lw=0.3, color='#ff7f0e', alpha=0.3, label='raw (zigzag)')
ax.legend(fontsize=8)
ax.axvline(peak_env_lag, color='red', ls='--', lw=1)
ax.annotate(f'peak: lag={peak_env_lag}, rho={peak_env_val:.3f}\n延迟={peak_env_lag*dt} μs',
            xy=(peak_env_lag, peak_env_val),
            xytext=(1.0, 0.95), textcoords='axes fraction',
            fontsize=9, color='red', ha='left', va='top',
            arrowprops=dict(arrowstyle='->', lw=0.8, color='red'))
ax.set_xlabel('lag（样本点）')
ax.set_ylabel('归一化互相关系数')
ax.set_title('希尔伯特包络互相关')
ax.grid(alpha=0.3)

fig.tight_layout()
out = 'xcorr_result.png'
plt.savefig(out, dpi=150)
print(f"\n图像已保存到 {out}")
plt.show()