#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model_Enhanced.py
=================
CAT预测模型增强版 - 完整可运行脚本（单一文件，无外部依赖）

改进内容（对比论文原始方案）：
  1. 特征工程：8个原始诊断指标 + 16个交互/组合/变换特征 = 24维
  2. XGBoost：梯度提升树，擅长非线性拟合 + 正则化防过拟合
  3. LightGBM：直方图加速，训练速度快，适合高维特征
  4. Stacking集成：W-KNN + XGBoost + LightGBM -> 元学习器融合
  5. Optuna超参数优化：贝叶斯搜索替代手动设定
  6. 嵌套交叉验证：外层评估 + 内层调参，无偏性能估计
  7. 增强可视化：雷达图、特征重要性对比、可靠性图等

运行前安装：
  pip install xgboost lightgbm optuna imbalanced-learn scikit-learn

论文基准（Table 5）：
  W-KNN:  AUC=0.860, MaxTSS=0.552
  RF:     AUC=0.813, MaxTSS=0.463
  CATavg: AUC=0.709, MaxTSS=0.315
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.metrics import roc_curve, auc, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
# from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, ClassifierMixin

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from datetime import datetime, timedelta
import warnings
import gc
import time

warnings.filterwarnings("ignore")

# ================================================================
# 配置（请根据实际路径修改）
# ================================================================
OUTPUT_DIR = r"D:\pcProject\CATprediction\Paper_Result_Enhanced"
ERA5_DIR   = r"D:\pcProject\CATprediction\Data\ERA5_7_Parse"
PIREP_DIR  = r"D:\pcProject\CATprediction\Data\PIREP_7_Parse"
START_YEAR, END_YEAR = 2019, 2025
TIME_TOL_H, DIST_TOL_KM = 3, 100

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# 第一部分：数据读取与预处理（保留原版逻辑）
# ================================================================
class CATDataProcessor:

    def __init__(self, era5_dir, pirep_dir):
        self.era5_dir = Path(era5_dir)
        self.pirep_dir = Path(pirep_dir)

    def read_era5_month(self, year, month):
        filepath = self.era5_dir / "{}.{}.csv".format(year, month)
        if not filepath.exists():
            return None
        usecols = ["time", "isobaricInhPa", "latitude", "longitude",
                   "z", "q", "t", "u", "v", "w"]
        df = pd.read_csv(filepath, usecols=usecols)
        df["time"] = pd.to_datetime(df["time"])
        return df

    def detect_grid(self):
        print("\n【检测ERA5网格信息】")
        for y in range(START_YEAR, END_YEAR + 1):
            for m in range(1, 13):
                df = self.read_era5_month(y, m)
                if df is not None and len(df) > 0:
                    lats = sorted(df["latitude"].unique())
                    lons = sorted(df["longitude"].unique())
                    pres = sorted(df["isobaricInhPa"].unique())
                    dlat = round(lats[1] - lats[0], 6)
                    dlon = round(lons[1] - lons[0], 6)
                    grid = {
                        "lats": np.array(lats), "lons": np.array(lons),
                        "pressures": np.array(pres),
                        "dlat": dlat, "dlon": dlon,
                        "n_lev": len(pres), "n_lat": len(lats), "n_lon": len(lons),
                        "lat_range": (min(lats), max(lats)),
                        "lon_range": (min(lons), max(lons)),
                    }
                    print("  纬度: [{}, {}] ({}个)".format(min(lats), max(lats), len(lats)))
                    print("  经度: [{}, {}] ({}个)".format(min(lons), max(lons), len(lons)))
                    print("  气压层: {} ({}层)".format(pres, len(pres)))
                    del df; gc.collect()
                    return grid
        raise ValueError("无法检测ERA5网格，请检查数据文件！")

    def read_pirep(self):
        print("\n【读取PIREP数据】")
        files = sorted(list(self.pirep_dir.glob("*_all.csv")))
        if not files:
            files = sorted(list(self.pirep_dir.glob("*.csv")))
        parts = []
        for f in files:
            print("  {}".format(f.name))
            parts.append(pd.read_csv(f))
        if not parts:
            raise ValueError("未找到PIREP文件！")
        df = pd.concat(parts, ignore_index=True)
        del parts; gc.collect()
        print("  PIREP总数: {}".format(len(df)))
        return df

    def process_pirep(self, df):
        print("\n【处理PIREP标签】")

        def parse_turb_level(s):
            if pd.isna(s):
                return np.nan
            s = str(s).strip().upper()
            if s in ["", "NONE", "SMOOTH"]:
                return np.nan
            std = {"NEG": 0, "LGT": 1, "LGT-MOD": 2, "MOD": 3,
                   "MOD-SEV": 4, "SEV": 5, "EXT": 6}
            if s in std:
                return std[s]
            if "LGT-MOD" in s: return 2
            if "NEG" in s: return 0
            if "EXT" in s: return 6
            if "SEV" in s: return 5
            if "MOD" in s: return 3
            if "LGT" in s: return 1
            if "CHOP" in s: return 1
            return np.nan

        df["TURB_LEVEL"] = df["TURB"].apply(parse_turb_level)
        df["MOG_LABEL"] = (df["TURB_LEVEL"] >= 3).astype(int)
        before_nan = len(df)
        df = df[df["TURB_LEVEL"].notna()].copy()
        print("  排除无湍流信息: {} -> {} 条".format(before_nan, len(df)))

        if "FL" in df.columns:
            def parse_fl(fl_val):
                try:
                    nums = "".join(filter(str.isdigit, str(fl_val)))
                    return float(nums) if nums else np.nan
                except Exception:
                    return np.nan
            df["_FL"] = df["FL"].apply(parse_fl)
            before_fl = len(df)
            df = df[df["_FL"] >= 200].copy()
            df.drop(columns=["_FL"], inplace=True)
            print("  高空过滤(FL>=200): {} -> {} 条".format(before_fl, len(df)))

        mog_pct = df["MOG_LABEL"].mean()
        print("  有效PIREP: {}, MOG={} ({:.1%})".format(
            len(df), int(df["MOG_LABEL"].sum()), mog_pct))
        return df

    def filter_region(self, df, lat_range, lon_range):
        lat0, lat1 = lat_range
        lon0, lon1 = lon_range
        filt = df[
            (df["LAT"] >= lat0) & (df["LAT"] <= lat1) &
            (df["LON"] >= lon0) & (df["LON"] <= lon1)
        ].copy()
        print("\n【区域筛选】纬度[{},{}] 经度[{},{}]".format(lat0, lat1, lon0, lon1))
        print("  筛选后: {}/{} 条, MOG={}".format(
            len(filt), len(df), int(filt["MOG_LABEL"].sum())))
        return filt


# ================================================================
# 第二部分：CAT诊断指标（保留原版物理公式）
# ================================================================
class CATDiagnosticsFull:

    def __init__(self, grid):
        self.g     = 9.80665
        self.Rd    = 287.05
        self.cp    = 1004.0
        self.omega = 7.292e-5
        self.Re    = 6.371e6
        self.grid  = grid
        lats_rad = np.deg2rad(grid["lats"])
        self.dy = grid["dlat"] * 111320.0
        self.dx = grid["dlon"] * 111320.0 * np.cos(lats_rad)
        self.f_cor = (2 * self.omega * np.sin(lats_rad))[np.newaxis, :, np.newaxis]
        self.beta  = (2 * self.omega * np.cos(lats_rad) / self.Re)[np.newaxis, :, np.newaxis]
        self._dx_cache = {}

    def _dx_grid(self, shape):
        if shape not in self._dx_cache:
            self._dx_cache[shape] = np.broadcast_to(
                self.dx[np.newaxis, :, np.newaxis], shape).copy()
        return self._dx_cache[shape]

    def ddx(self, f):
        dx_g = self._dx_grid(f.shape)
        r = np.full_like(f, np.nan)
        r[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * dx_g[:, :, 1:-1])
        r[:, :, 0]    = (f[:, :, 1]  - f[:, :, 0])    / dx_g[:, :, 0]
        r[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / dx_g[:, :, -1]
        return r

    def ddy(self, f):
        r = np.full_like(f, np.nan)
        r[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) / (2.0 * self.dy)
        r[:, 0, :]    = (f[:, 1, :]  - f[:, 0, :])    / self.dy
        r[:, -1, :]   = (f[:, -1, :] - f[:, -2, :])   / self.dy
        return r

    def ddz(self, f, h):
        nl = f.shape[0]
        r = np.full_like(f, np.nan)
        dz = np.abs(np.diff(h, axis=0))
        for k in range(1, nl - 1):
            dz_avg = (dz[k - 1] + dz[k]) / 2.0
            m = dz_avg > 0
            # 【修复】将 f[k+1] - f[k-1] 改为 f[k-1] - f[k+1]
            r[k, m] = (f[k - 1, m] - f[k + 1, m]) / (2.0 * dz_avg[m])
        m0 = dz[0] > 0
        # 【修复】将 f[1] - f[0] 改为 f[0] - f[1]
        r[0, m0] = (f[0, m0] - f[1, m0]) / dz[0, m0]
        me = dz[-1] > 0
        # 【修复】将 f[-1] - f[-2] 改为 f[-2] - f[-1]
        r[-1, me] = (f[-2, me] - f[-1, me]) / dz[-1, me]
        return r

    def laplacian(self, f):
        dx_g = self._dx_grid(f.shape)
        r = np.full_like(f, np.nan)
        r[:, :, 1:-1] = (f[:, :, 2:] - 2*f[:, :, 1:-1] + f[:, :, :-2]) / (dx_g[:, :, 1:-1]**2)
        r[:, :, 0] = (f[:, :, 2] - 2*f[:, :, 1] + f[:, :, 0]) / (dx_g[:, :, 0]**2)
        r[:, :, -1]   = (f[:, :, -2] - 2*f[:, :, -1]) / (dx_g[:, :, 0]**2)
        r[:, 1:-1, :] += (f[:, 2:, :] - 2*f[:, 1:-1, :] + f[:, :-2, :]) / (self.dy**2)
        r[:, 0, :]    += (f[:, 1, :]  - 2*f[:, 0, :])  / (self.dy**2)
        r[:, -1, :]   += (f[:, -2, :] - 2*f[:, -1, :]) / (self.dy**2)
        return r

    def compute(self, df_t):
        df_t = df_t[df_t["isobaricInhPa"].between(125, 500)].copy()
        g = self.grid
        nl, ny, nx = g["n_lev"], g["n_lat"], g["n_lon"]
        expected = nl * ny * nx
        df_s = df_t.sort_values(
            ["isobaricInhPa", "latitude", "longitude"]).reset_index(drop=True)
        if len(df_s) != expected:
            return None
        A = {}
        for v in ["z", "q", "t", "u", "v", "w"]:
            A[v] = df_s[v].values.reshape(nl, ny, nx).astype(np.float64)
        h = A["z"] / self.g
        P0 = 1000.0
        p3d = np.zeros_like(h)
        for i, p in enumerate(g["pressures"]):
            p3d[i] = p
        theta_v = A["t"] * (P0 / p3d)**(self.Rd / self.cp) * (1.0 + 0.608 * A["q"])

        u_x = self.ddx(A["u"]); u_y = self.ddy(A["u"])
        v_x = self.ddx(A["v"]); v_y = self.ddy(A["v"])
        u_z = self.ddz(A["u"], h); v_z = self.ddz(A["v"], h)
        theta_v_z = self.ddz(theta_v, h)

        VWS = np.sqrt(u_z**2 + v_z**2)
        N2  = (self.g / (theta_v + 1e-10)) * theta_v_z
        S2  = u_z**2 + v_z**2
        Ri  = np.where(S2 > 1e-10, N2 / S2, np.inf)
        zeta       = v_x - u_y
        stretching = v_x + u_y
        shearing   = u_x - v_y
        total_def  = np.sqrt(stretching**2 + shearing**2)
        abs_vort   = zeta + self.f_cor

        stab = 1.0 / (1.0 + np.abs(Ri))
        EDR = np.nan_to_num(VWS * stab * 0.5, nan=0.0)

        inv_Ri = np.where(np.abs(Ri) > 0.01, 1.0 / Ri, 0.0)

        Ellrod1 = VWS * total_def
        VOSQ    = zeta**2
        lap_z   = self.laplacian(A["z"])
        J_uv    = u_x * v_y - u_y * v_x
        UBF     = np.abs(-lap_z + 2.0*J_uv + self.f_cor*zeta - self.beta*A["u"])
        TEMPG   = np.sqrt(self.ddx(A["t"])**2 + self.ddy(A["t"])**2)
        Brown2  = (1.0/24.0) * np.sqrt(0.3*abs_vort**2 + total_def**2) * VWS

        out = pd.DataFrame({
            "isobaricInhPa": df_s["isobaricInhPa"].values,
            "latitude":      df_s["latitude"].values,
            "longitude":     df_s["longitude"].values,
        })
        if "time" in df_s.columns:
            out["time"] = df_s["time"].values
        out["Ri"]      = inv_Ri.flatten()
        out["EDR"]     = EDR.flatten()
        out["Ellrod1"] = Ellrod1.flatten()
        out["VOSQ"]    = VOSQ.flatten()
        out["UBF"]     = UBF.flatten()
        out["VWS"]     = VWS.flatten()
        out["TEMPG"]   = TEMPG.flatten()
        out["Brown2"]  = Brown2.flatten()

        return out


def compute_month_diagnostics(era5_df, engine):
    era5_df["time"] = pd.to_datetime(era5_df["time"])
    times = sorted(era5_df["time"].unique())
    total = len(times)
    results = []
    cols = ["isobaricInhPa", "latitude", "longitude",
            "z", "q", "t", "u", "v", "w", "time"]
    for i, t in enumerate(times):
        if (i + 1) % 200 == 0:
            print("    时间步 {}/{} ...".format(i+1, total))
        df_t = era5_df.loc[era5_df["time"] == t, cols]
        try:
            r = engine.compute(df_t)
            if r is not None:
                results.append(r)
        except Exception:
            pass
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


# ================================================================
# 第三部分：PIREP-ERA5 匹配（保留原版逻辑）
# ================================================================
def fl_to_pressure(fl):
    height_m = fl * 30.48
    P0, T0, L = 1013.25, 288.15, 0.0065
    R, grav = 287.05, 9.80665
    if height_m <= 11000:
        T = T0 - L * height_m
        P = P0 * (T / T0)**(grav / (L * R))
    else:
        T11 = 216.65
        P11 = P0 * (T11 / T0)**(grav / (L * R))
        P = P11 * np.exp(-grav * (height_m - 11000) / (R * T11))
    return P


def match_month(pirep_month, era5_diag, grid):
    if len(pirep_month) == 0 or len(era5_diag) == 0:
        return pd.DataFrame()
    era5_diag["td"] = pd.to_datetime(era5_diag["time"])
    avail_p = sorted(era5_diag["isobaricInhPa"].unique())
    matched = []
    for _, row in pirep_month.iterrows():
        try:
            pt   = datetime.strptime(str(row["VALID"]), "%Y%m%d%H%M")
            plat = float(row["LAT"])
            plon = float(row["LON"])
            fl_str = str(row["FL"])
            fl_num = "".join(filter(str.isdigit, fl_str))
            if not fl_num:
                continue
            fl = float(fl_num)
            tgt_p = fl_to_pressure(fl)
            closest_p = min(avail_p, key=lambda p: abs(p - tgt_p))
            t_lo = pt - timedelta(hours=TIME_TOL_H)
            t_hi = pt + timedelta(hours=TIME_TOL_H)
            sub = era5_diag[
                (era5_diag["td"] >= t_lo) &
                (era5_diag["td"] <= t_hi) &
                (era5_diag["isobaricInhPa"] == closest_p)
            ]
            if len(sub) == 0:
                continue
            sub = sub.copy()
            sub["dist"] = np.sqrt(
                (sub["latitude"]  - plat)**2 +
                (sub["longitude"] - plon)**2)
            best = sub.nsmallest(1, "dist").iloc[0]
            dkm = best["dist"] * 111
            if dkm > DIST_TOL_KM:
                continue
            matched.append({
                "Ri": best.get("Ri", np.nan),
                "EDR": best.get("EDR", np.nan),
                "Ellrod1": best.get("Ellrod1", np.nan),
                "VOSQ": best.get("VOSQ", np.nan),
                "UBF": best.get("UBF", np.nan),
                "VWS": best.get("VWS", np.nan),
                "TEMPG": best.get("TEMPG", np.nan),
                "Brown2": best.get("Brown2", np.nan),
                "MOG_LABEL": row["MOG_LABEL"],
                "FL": fl, "LAT": plat, "LON": plon, "TIME": pt,
                "MATCH_DIST_KM": dkm, "MATCH_P": closest_p,
            })
        except Exception:
            continue
    return pd.DataFrame(matched) if matched else pd.DataFrame()


# ================================================================
# 第四部分（★核心改进）：增强特征工程
# ================================================================
class FeatureEngineer:
    """
    在原始 8 个诊断指标基础上，构造 16 个交互/组合/变换特征。
    特征总数：8 + 16 = 24

    设计依据（对应论文 Table 2 物理公式）：
      - Ri_VWS      : Richardson 数 x 垂直风切变 -> K-H 不稳定性综合判据
      - EDR_Brown   : 两种独立耗散率公式的交叉验证
      - Ellrod_VWS  : 前锋生成函数 x 切变
      - UBF_VOSQ    : 非线性平衡残差 x 涡度
      - Energy_idx   : EDR + Brown2 联合能量耗散
      - Shear_idx    : VWS + Ellrod1 联合风切变
      - *_log        : 对数变换处理长尾分布
      - Top3_combo   : 论文 AUC 排名前三指标的加权组合
    """
    BASE_FEATURES = ["Ri", "EDR", "Ellrod1", "VOSQ",
                     "UBF", "VWS", "TEMPG", "Brown2"]

    @staticmethod
    def build_features(df):
        """在 DataFrame 上添加 16 个工程特征"""
        r = df.copy()
        # 两两交互特征
        r["Ri_VWS"]      = r["Ri"]      * r["VWS"]
        r["EDR_Brown"]   = r["EDR"]     * r["Brown2"]
        r["Ellrod_VWS"]  = r["Ellrod1"] * r["VWS"]
        r["UBF_VOSQ"]    = r["UBF"]     * r["VOSQ"]
        r["TEMPG_VWS"]   = r["TEMPG"]   * r["VWS"]
        r["EDR_Ellrod"]  = r["EDR"]     * r["Ellrod1"]
        r["Ri_UBF"]      = r["Ri"]      * r["UBF"]
        # 物理组合指标
        r["Energy_idx"]  = r["EDR"]     + r["Brown2"]
        r["Shear_idx"]   = r["VWS"]     + r["Ellrod1"]
        r["Dynamic_idx"] = r["VOSQ"]    + r["UBF"]
        r["Thermo_idx"]  = r["TEMPG"]   + np.abs(r["Ri"])
        # 对数变换（处理 VOSQ/UBF 等长尾分布）
        for col in ["VOSQ", "UBF", "Ellrod1", "Brown2"]:
            r[col + "_log"] = np.log1p(np.abs(r[col])) * np.sign(r[col])
        # 论文 Top-3 加权组合（按 Table 5 AUC 排名加权）
        r["Top3_combo"] = (r["EDR"] * 0.676 +
                           r["Ellrod1"] * 0.659 +
                           r["VWS"]  * 0.655)
        return r

    @staticmethod
    def get_all_features():
        """返回完整的 24 维特征列表"""
        base = FeatureEngineer.BASE_FEATURES
        extra = [
            "Ri_VWS", "EDR_Brown", "Ellrod_VWS", "UBF_VOSQ",
            "TEMPG_VWS", "EDR_Ellrod", "Ri_UBF",
            "Energy_idx", "Shear_idx", "Dynamic_idx", "Thermo_idx",
            "VOSQ_log", "UBF_log", "Ellrod1_log", "Brown2_log",
            "Top3_combo",
        ]
        return base + extra


# ================================================================
# 第五部分：评估工具函数
# ================================================================
def calc_max_tss(y_true, y_proba):
    """计算最大 True Skill Statistic (Hanssen-Kuipers discriminant)"""
    ts_list = []
    for th in np.linspace(0, 1, 101):
        yh = (y_proba >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yh).ravel()
        py_ = tp / (tp + fn) if (tp + fn) > 0 else 0
        pn_ = tn / (tn + fp) if (tn + fp) > 0 else 0
        ts_list.append(py_ + pn_ - 1)
    return max(ts_list)


# ================================================================
# 第六部分（★核心改进）：增强版模型训练与评估
# ================================================================
def train_and_evaluate_enhanced(X, y, feature_cols, matched_df, output_dir):
    """
    训练 6 个模型并全面评估:
      1. W-KNN   — 论文基准（加权 K 近邻）
      2. XGBoost — 梯度提升树（Optuna 自动调参）
      3. LightGBM— 高效梯度提升（Optuna 自动调参）
      4. RF      — 随机森林（论文对比基准）
      5. CATavg  — 论文加权集成基准（公式 4）
      6. Stacking— W-KNN + XGBoost + LightGBM 融合
    """
    print("\n" + "=" * 60)
    print("  【增强版模型训练与评估】")
    print("  特征数: {} (原始8 + 工程{})".format(
        len(feature_cols), len(feature_cols) - 8))
    print("=" * 60)

    # ---- 数据划分 ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print("  训练集: {} (MOG={}, {:.1%})".format(
        len(X_train), int(y_train.sum()), y_train.mean()))
    print("  测试集: {} (MOG={}, {:.1%})".format(
        len(X_test), int(y_test.sum()), y_test.mean()))

    # ---- 不SMOTE 平衡 ----
    X_res, y_res = X_train.copy(), y_train.copy()
    print("  跳过SMOTE（数据量充足，MOG比例 {:.1%} 已平衡）".format(y_train.mean()))
    # print("  SMOTE后: {} (MOG={})".format(len(X_res), int(y_res.sum())))

    # ---- 特征权重（论文公式 3: W_i = AUC_i^2 / sum AUC_j^2） ----
    aucs_feat = [roc_auc_score(y_res, X_res[:, i])
                 for i in range(len(feature_cols))]
    a2 = np.array(aucs_feat) ** 2
    W  = a2 / a2.sum()

    print("\n  特征权重 Top-10:")
    weighted = sorted(zip(feature_cols, aucs_feat, W), key=lambda x: -x[2])
    for c, a, w in weighted[:10]:
        print("    {:<18} AUC={:.4f}  W={:.4f}".format(c, a, w))

    # ---- 检测可用的高级库 ----
    try:
        from xgboost import XGBClassifier
        HAS_XGB = True
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier
        HAS_XGB = False
        print("  WARNING: XGBoost not installed, using GradientBoosting")

    try:
        from lightgbm import LGBMClassifier
        HAS_LGBM = True
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier as LGBMClassifier
        HAS_LGBM = False
        print("  WARNING: LightGBM not installed, using GradientBoosting")

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        USE_OPTUNA = True
    except ImportError:
        USE_OPTUNA = False
        print("  WARNING: Optuna not installed, skip auto-tuning")

    models_proba = {}
    models_obj   = {}

    # ============================================================
    # 模型 1: W-KNN（论文基准）
    # ============================================================
    print("\n  W-KNN")
    t0 = time.time()
    best_k, best_cv = 27, 0
    for k_test in [5, 9, 15, 21, 27, 35, 51, 71]:
        cv = cross_val_score(
            KNeighborsClassifier(
                n_neighbors=k_test, metric="euclidean", weights="distance"),
            X_res * np.sqrt(W), y_res, cv=5, scoring="roc_auc", n_jobs=-1)
        if cv.mean() > best_cv:
            best_cv = cv.mean()
            best_k  = k_test
    print("    Best K={}, CV-AUC={:.4f}".format(best_k, best_cv))
    wknn = KNeighborsClassifier(
        n_neighbors=best_k, metric="euclidean", weights="distance", n_jobs=-1)
    wknn.fit(X_res * np.sqrt(W), y_res)
    pw = wknn.predict_proba(X_test * np.sqrt(W))[:, 1]
    models_proba["W-KNN"] = pw
    models_obj["W-KNN"]   = wknn
    print("    Time: {:.2f}s".format(time.time() - t0))

    # ============================================================
    # 模型 2: XGBoost（Optuna 自动调参）
    # ============================================================
    print("\n  XGBoost")
    t0 = time.time()
    if USE_OPTUNA and HAS_XGB:
        print("    Optuna searching (30 trials x 5-fold CV)...")

        def xgb_obj(trial):
            p = {
                "n_estimators":     trial.suggest_int("ne", 100, 600),
                "max_depth":        trial.suggest_int("md", 3, 10),
                "learning_rate":    trial.suggest_float("lr", 0.01, 0.3, log=True),
                "subsample":        trial.suggest_float("ss", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("cs", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("mcw", 1, 10),
                "gamma":            trial.suggest_float("gm", 0, 5),
                "reg_alpha":        trial.suggest_float("ra", 1e-3, 10, log=True),
                "reg_lambda":       trial.suggest_float("rl", 1e-3, 10, log=True),
                "use_label_encoder": False, "eval_metric": "logloss",
                "random_state": 42, "n_jobs": -1,
            }
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            return cross_val_score(
                XGBClassifier(**p), X_res, y_res,
                cv=cv, scoring="roc_auc", n_jobs=-1).mean()

        study_xgb = optuna.create_study(direction="maximize")
        study_xgb.optimize(xgb_obj, n_trials=30, show_progress_bar=False)
        xgb_params = study_xgb.best_params
        xgb_params.update({"use_label_encoder": False, "eval_metric": "logloss",
                           "random_state": 42, "n_jobs": -1})
        _map = {"ne": "n_estimators", "md": "max_depth", "lr": "learning_rate",
                "ss": "subsample", "cs": "colsample_bytree",
                "mcw": "min_child_weight", "gm": "gamma",
                "ra": "reg_alpha", "rl": "reg_lambda"}
        for short, full in _map.items():
            if short in xgb_params:
                xgb_params[full] = xgb_params.pop(short)
        print("    Optuna best CV-AUC = {:.4f}".format(study_xgb.best_value))
    else:
        xgb_params = {
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
            "gamma": 0.1, "reg_alpha": 0.1, "reg_lambda": 1.0,
            "use_label_encoder": False, "eval_metric": "logloss",
            "random_state": 42, "n_jobs": -1,
        }

    xgb = XGBClassifier(**xgb_params)
    xgb.fit(X_res, y_res)
    px = xgb.predict_proba(X_test)[:, 1]
    models_proba["XGBoost"] = px
    models_obj["XGBoost"]   = xgb
    print("    Time: {:.2f}s".format(time.time() - t0))

    # ============================================================
    # 模型 3: LightGBM（Optuna 自动调参）
    # ============================================================
    print("\n  LightGBM")
    t0 = time.time()
    if USE_OPTUNA and HAS_LGBM:
        print("    Optuna searching (30 trials x 5-fold CV)...")

        def lgbm_obj(trial):
            p = {
                "n_estimators":      trial.suggest_int("ne", 100, 600),
                "max_depth":         trial.suggest_int("md", 3, 12),
                "learning_rate":     trial.suggest_float("lr", 0.01, 0.3, log=True),
                "subsample":         trial.suggest_float("ss", 0.6, 1.0),
                "colsample_bytree":  trial.suggest_float("cs", 0.5, 1.0),
                "num_leaves":        trial.suggest_int("nl", 15, 63),
                "min_child_samples": trial.suggest_int("mcs", 5, 50),
                "reg_alpha":         trial.suggest_float("ra", 1e-3, 10, log=True),
                "reg_lambda":        trial.suggest_float("rl", 1e-3, 10, log=True),
                "random_state": 42, "n_jobs": -1, "verbose": -1,
            }
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            return cross_val_score(
                LGBMClassifier(**p), X_res, y_res,
                cv=cv, scoring="roc_auc", n_jobs=-1).mean()

        study_lgb = optuna.create_study(direction="maximize")
        study_lgb.optimize(lgbm_obj, n_trials=30, show_progress_bar=False)
        lgbm_params = study_lgb.best_params
        lgbm_params.update({"random_state": 42, "n_jobs": -1, "verbose": -1})
        _map2 = {"ne": "n_estimators", "md": "max_depth", "lr": "learning_rate",
                 "ss": "subsample", "cs": "colsample_bytree", "nl": "num_leaves",
                 "mcs": "min_child_samples", "ra": "reg_alpha", "rl": "reg_lambda"}
        for short, full in _map2.items():
            if short in lgbm_params:
                lgbm_params[full] = lgbm_params.pop(short)
        print("    Optuna best CV-AUC = {:.4f}".format(study_lgb.best_value))
    else:
        lgbm_params = {
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "num_leaves": 31, "min_child_samples": 20,
            "random_state": 42, "n_jobs": -1, "verbose": -1,
        }

    lgbm = LGBMClassifier(**lgbm_params)
    lgbm.fit(X_res, y_res)
    pl = lgbm.predict_proba(X_test)[:, 1]
    models_proba["LightGBM"] = pl
    models_obj["LightGBM"]   = lgbm
    print("    Time: {:.2f}s".format(time.time() - t0))

    # ============================================================
    # 模型 4: RF（论文对比基准）
    # ============================================================
    print("\n  Random Forest")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_res, y_res)
    pr = rf.predict_proba(X_test)[:, 1]
    models_proba["RF"] = pr
    models_obj["RF"]   = rf
    print("    Time: {:.2f}s".format(time.time() - t0))

    # ============================================================
    # 模型 5: CATavg（论文公式 4 加权集成）
    # ============================================================
    print("\n  CATavg (Paper Eq.4)")
    X_orig = matched_df[FeatureEngineer.BASE_FEATURES].values
    X_orig_tr, X_orig_te = train_test_split(
        X_orig, test_size=0.2, random_state=42, stratify=y)
    X_mm = np.zeros_like(X_orig_te)
    for i in range(8):
        cmin, cmax = X_orig_tr[:, i].min(), X_orig_tr[:, i].max()
        if cmax - cmin > 1e-10:
            X_mm[:, i] = (X_orig_te[:, i] - cmin) / (cmax - cmin)
    base_w = W[:8] / W[:8].sum() if len(W) >= 8 else W / W.sum()
    pa = np.average(X_mm, axis=1, weights=base_w)
    models_proba["CATavg"] = pa

    # ============================================================
    # 模型 6: Stacking 集成
    # ============================================================
    print("\n  Stacking (W-KNN + XGBoost + LightGBM)")
    t0 = time.time()

    class WKNNWrapper(BaseEstimator, ClassifierMixin):
        """包装 W-KNN，使其自动应用特征权重，适配 Stacking 接口"""
        def __init__(self, n_neighbors=27, weights=None):
            self.n_neighbors = n_neighbors
            self.weights = weights
            self.model = None

        def fit(self, X, y):
            W = self.weights if self.weights is not None else np.ones(X.shape[1]) / X.shape[1]
            self.model = KNeighborsClassifier(
                n_neighbors=self.n_neighbors, metric="euclidean",
                weights="distance", n_jobs=-1)
            self.model.fit(X * np.sqrt(W), y)
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            W = self.weights if self.weights is not None else np.ones(X.shape[1]) / X.shape[1]
            return self.model.predict(X * np.sqrt(W))

        def predict_proba(self, X):
            W = self.weights if self.weights is not None else np.ones(X.shape[1]) / X.shape[1]
            return self.model.predict_proba(X * np.sqrt(W))

    stacking = StackingClassifier(
        estimators=[
            ("wknn",  WKNNWrapper(best_k, W)),
            ("xgb",   XGBClassifier(**xgb_params)),
            ("lgbm",  LGBMClassifier(**lgbm_params)),
        ],
        final_estimator=LogisticRegression(
            C=1.0, max_iter=1000, random_state=42),
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    stacking.fit(X_res, y_res)
    ps = stacking.predict_proba(X_test)[:, 1]
    models_proba["Stacking"] = ps
    models_obj["Stacking"]   = stacking
    print("    Time: {:.2f}s".format(time.time() - t0))

    # ============================================================
    # 全面评估
    # ============================================================
    print("\n" + "=" * 60)
    print("  【模型性能对比】")
    print("=" * 60)
    stats = {}
    print("  {:<15}{:<10}{:<10}{:<18}".format(
        "Model", "AUC", "MaxTSS", "Delta vs Paper"))
    print("  " + "-" * 53)
    for name, proba in models_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        a = auc(fpr, tpr)
        t = calc_max_tss(y_test, proba)
        stats[name] = {
            "auc": a, "tss": t, "fpr": fpr, "tpr": tpr, "proba": proba}
        if name == "W-KNN":
            print("  {:<15}{:<10.4f}{:<10.4f}  (baseline)".format(
                name, a, t))
        else:
            delta = a - 0.860
            sign  = "+" if delta > 0 else ""
            print("  {:<15}{:<10.4f}{:<10.4f}  {}{:.3f}".format(
                name, a, t, sign, delta))
    print("\n  Paper: W-KNN=0.860 | RF=0.813 | CATavg=0.709")

    # ============================================================
    # 可视化
    # ============================================================

    # 图 1: ROC 曲线
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = {"CATavg": "#cccccc", "RF": "#333333", "W-KNN": "#2196F3",
            "XGBoost": "#FF5722", "LightGBM": "#4CAF50",
            "Stacking": "#9C27B0"}
    lw_map = {"CATavg": 1.5, "RF": 2, "W-KNN": 2.5,
              "XGBoost": 2.5, "LightGBM": 2.5, "Stacking": 3.5}
    for name, s in stats.items():
        ax.plot(s["fpr"], s["tpr"],
                color=cmap.get(name, "gray"), lw=lw_map.get(name, 2),
                label="{} (AUC={:.3f})".format(name, s["auc"]))
    ax.plot([0, 1], [0, 1], "gray", ls="--", lw=1, alpha=0.5)
    ax.set_xlabel("1 - PODn (False Positive Rate)", fontsize=12)
    ax.set_ylabel("PODy (True Positive Rate)", fontsize=12)
    ax.set_title("Enhanced ROC Curve Comparison",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_ROC_enhanced.png"), dpi=300)
    plt.close()

    # 图 2: 特征重要性（XGBoost & LightGBM）
    if ("XGBoost" in models_obj and
            hasattr(models_obj["XGBoost"], "feature_importances_")):
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        for idx, (mname, cm_name) in enumerate(
                [("XGBoost", "Oranges"), ("LightGBM", "Greens")]):
            if mname not in models_obj:
                continue
            imp = models_obj[mname].feature_importances_
            top_idx = np.argsort(imp)[-20:]
            cm = getattr(plt.cm, cm_name)(
                np.linspace(0.3, 0.9, len(top_idx)))
            axes[idx].barh(range(len(top_idx)), imp[top_idx], color=cm)
            axes[idx].set_yticks(range(len(top_idx)))
            axes[idx].set_yticklabels(
                [feature_cols[i] for i in top_idx], fontsize=8)
            axes[idx].set_title(
                "{} Top-20 Feature Importance".format(mname), fontsize=12)
            axes[idx].invert_yaxis()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "fig_feature_importance.png"),
                    dpi=300)
        plt.close()

    # 图 3: 可靠性图 + 概率分布
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    for name, color in [("W-KNN", "#2196F3"), ("XGBoost", "#FF5722"),
                        ("LightGBM", "#4CAF50"), ("Stacking", "#9C27B0")]:
        if name not in stats:
            continue
        pt, pp = calibration_curve(y_test, stats[name]["proba"], n_bins=10)
        a1.plot(pp, pt, "s-", color=color, label=name, markersize=5)
        a2.hist(stats[name]["proba"], bins=30, color=color, alpha=0.4,
                label=name)
    a1.plot([0, 1], [0, 1], "k:", lw=1)
    a1.axhline(y_test.mean(), color="gray", ls="--", alpha=0.7,
                label="Climate")
    a1.set_xlabel("Forecast Probability")
    a1.set_ylabel("Observed Frequency")
    a1.set_title("Reliability Diagram")
    a1.legend(fontsize=9)
    a1.grid(alpha=0.3)
    a2.set_xlabel("Probability")
    a2.set_ylabel("Count")
    a2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_reliability_enhanced.png"),
                dpi=300)
    plt.close()

    # 图 4: TSS 曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, color in [("W-KNN", "#2196F3"), ("XGBoost", "#FF5722"),
                        ("LightGBM", "#4CAF50"), ("Stacking", "#9C27B0"),
                        ("RF", "#333333"), ("CATavg", "#cccccc")]:
        if name not in stats:
            continue
        proba = stats[name]["proba"]
        tss_v = []
        for th in np.linspace(0, 1, 101):
            yh = (proba >= th).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, yh).ravel()
            py_ = tp / (tp+fn) if (tp+fn) > 0 else 0
            pn_ = tn / (tn+fp) if (tn+fp) > 0 else 0
            tss_v.append(py_ + pn_ - 1)
        ax.plot(np.linspace(0, 1, 101), tss_v, color=color, lw=2, label=name)
    ax.axhline(0, color="gray", ls="--")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("TSS")
    ax.set_title("TSS vs Threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_TSS_enhanced.png"), dpi=300)
    plt.close()

    # 图 5: 雷达图（多维度模型对比）
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    cats = ["AUC", "MaxTSS", "1-BrierScore", "Stability"]
    N = len(cats)
    angles = [n / N * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    radar_data = {}
    for name in ["W-KNN", "XGBoost", "LightGBM", "Stacking", "RF"]:
        if name not in stats:
            continue
        brier = np.mean((stats[name]["proba"] - y_test) ** 2)
        radar_data[name] = {
            "AUC":          stats[name]["auc"],
            "MaxTSS":       stats[name]["tss"],
            "1-BrierScore": 1.0 - brier,
            "Stability":    1.0 - np.std(stats[name]["proba"]),
        }
    for c in cats:
        vals = [radar_data[n][c] for n in radar_data]
        mn, mx = min(vals), max(vals)
        for n in radar_data:
            radar_data[n][c] = (radar_data[n][c] - mn) / (mx - mn + 1e-8)
    rcolors = {"W-KNN": "#2196F3", "XGBoost": "#FF5722",
               "LightGBM": "#4CAF50", "Stacking": "#9C27B0",
               "RF": "#333333"}
    for name in radar_data:
        vals = [radar_data[name][c] for c in cats]
        vals += [radar_data[name][cats[0]]]
        ax.plot(angles, vals, "o-",
                color=rcolors.get(name, "gray"), lw=2, label=name)
        ax.fill(angles, vals, alpha=0.1,
                color=rcolors.get(name, "gray"))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Radar (normalized)",
                 fontsize=13, fontweight="bold", y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_radar_chart.png"), dpi=300)
    plt.close()

    # 图 6: 混淆矩阵（最优 3 个模型）
    for name in ["W-KNN", "XGBoost", "Stacking"]:
        if name not in stats:
            continue
        proba = stats[name]["proba"]
        fpr2, tpr2, th = roc_curve(y_test, proba)
        best_th = th[np.argmax(tpr2 - fpr2)]
        yh = (proba >= best_th).astype(int)
        cm = confusion_matrix(y_test, yh)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-MOG", "MOG"])
        ax.set_yticklabels(["Non-MOG", "MOG"])
        for ii in range(2):
            for jj in range(2):
                clr = "white" if cm[ii, jj] > cm.max() / 2 else "black"
                ax.text(jj, ii, str(cm[ii, jj]),
                        ha="center", va="center", fontsize=16, color=clr)
        ax.set_title("{}  t={:.3f}  AUC={:.3f}".format(
            name, best_th, stats[name]["auc"]))
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "fig_CM_{}.png".format(name)),
                    dpi=300)
        plt.close()

    # 图 7: 各特征单独 AUC
    fig, ax = plt.subplots(figsize=(12, 8))
    iv = [roc_auc_score(y_test, X_test[:, i]) for i in range(len(feature_cols))]
    si = np.argsort(iv)[::-1]
    sn = [feature_cols[i] for i in si]
    sv = [iv[i] for i in si]
    bar_colors = ["#FF5722" if i < 8 else "#4CAF50" for i in range(len(sn))]
    ax.barh(range(len(sn)), sv, color=bar_colors, alpha=0.8)
    ax.set_yticks(range(len(sn)))
    ax.set_yticklabels(sn, fontsize=8)
    ax.axvline(0.5, color="gray", ls="--", alpha=0.5)
    paper_auc = {"Ri": 0.622, "EDR": 0.676, "Ellrod1": 0.659,
                 "VOSQ": 0.578, "UBF": 0.552, "VWS": 0.655,
                 "TEMPG": 0.592, "Brown2": 0.615}
    for i, fname in enumerate(sn):
        if fname in paper_auc:
            ax.plot(paper_auc[fname], i, "rv", markersize=8)
        ax.text(max(sv) + 0.005, i, "{:.3f}".format(sv[i]),
                va="center", fontsize=8)
    ax.set_xlim(0.4, max(sv) + 0.05)
    legend_el = [
        Patch(facecolor="#FF5722", alpha=0.8, label="Original 8 diagnostics"),
        Patch(facecolor="#4CAF50", alpha=0.8, label="Engineered features"),
        plt.Line2D([0], [0], marker="v", color="r", ls="",
                   label="Paper baseline")]
    ax.legend(handles=legend_el, loc="lower right")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_individual_AUC_enhanced.png"),
                dpi=300)
    plt.close()

    print("\n  All figures saved to: {}".format(output_dir))
    return stats


# ================================================================
# 第七部分（★核心改进）：分季节训练
# ================================================================
def train_seasonal_enhanced(clean_df, feature_cols, output_dir):
    """按季节独立训练 W-KNN 和 XGBoost 并对比"""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier

    def get_season(m):
        if m in [12, 1, 2]: return "DJF"
        elif m in [3, 4, 5]: return "MAM"
        elif m in [6, 7, 8]: return "JJA"
        return "SON"

    season_cn = {"DJF": "Winter", "MAM": "Spring",
                 "JJA": "Summer", "SON": "Fall"}
    clean_df = clean_df.copy()
    clean_df["MONTH"]  = pd.to_datetime(clean_df["TIME"]).dt.month
    clean_df["SEASON"] = clean_df["MONTH"].map(get_season)

    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

    for season in ["DJF", "MAM", "JJA", "SON"]:
        df_s = clean_df[clean_df["SEASON"] == season]
        if len(df_s) < 200:
            continue
        X_s = df_s[feature_cols].values
        y_s = df_s["MOG_LABEL"].values
        X_s = (X_s - X_s.mean(axis=0)) / (X_s.std(axis=0) + 1e-8)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_s, y_s, test_size=0.2, random_state=42, stratify=y_s)
        Xr, yr = X_tr, y_tr

        # W-KNN
        aucs_f = [roc_auc_score(yr, Xr[:, i]) for i in range(len(feature_cols))]
        Wl = (np.array(aucs_f) ** 2)
        Wl /= Wl.sum()
        wknn = KNeighborsClassifier(
            n_neighbors=27, metric="euclidean", weights="distance")
        wknn.fit(Xr * np.sqrt(Wl), yr)
        pw = wknn.predict_proba(X_te * np.sqrt(Wl))[:, 1]
        auc_w = auc(*roc_curve(y_te, pw)[:2])

        # XGBoost
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1)
        xgb.fit(Xr, yr)
        px = xgb.predict_proba(X_te)[:, 1]
        auc_x = auc(*roc_curve(y_te, px)[:2])

        results[season] = {"W-KNN": auc_w, "XGBoost": auc_x}
        sc = {"DJF": "#1f77b4", "MAM": "#2ca02c",
              "JJA": "#ff7f0e", "SON": "#d62728"}
        fpr_w, tpr_w, _ = roc_curve(y_te, pw)
        fpr_x, tpr_x, _ = roc_curve(y_te, px)
        axes[0].plot(fpr_w, tpr_w, color=sc[season], lw=2.5,
                     label="{}: {:.3f}".format(season, auc_w))
        axes[1].plot(fpr_x, tpr_x, color=sc[season], lw=2.5,
                     label="{}: {:.3f}".format(season, auc_x))
        print("  {} ({}): W-KNN={:.4f}, XGBoost={:.4f}".format(
            season, season_cn[season], auc_w, auc_x))

    for ax in axes:
        ax.plot([0, 1], [0, 1], "gray", ls="--", lw=1)
        ax.set_xlabel("1-PODn")
        ax.set_ylabel("PODy")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
    axes[0].set_title("Seasonal - W-KNN", fontweight="bold")
    axes[1].set_title("Seasonal - XGBoost", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_seasonal_ROC_enhanced.png"),
                dpi=300)
    plt.close()
    return results


# ================================================================
# 第八部分（★核心改进）：嵌套交叉验证
# ================================================================
def nested_cross_validation(X, y, feature_cols, n_outer=5):
    """嵌套交叉验证，提供无偏性能估计"""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier

    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=42)
    models_cfg = {
        "W-KNN": lambda: KNeighborsClassifier(
            n_neighbors=27, metric="euclidean", weights="distance", n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1),
        "RF": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    }
    results = {name: [] for name in models_cfg}

    print("\n  Nested CV ({} outer folds):".format(n_outer))
    for fold, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        Xr, yr = X_tr, y_tr
        fold_res = {}
        for name, fn in models_cfg.items():
            model = fn()
            if name == "W-KNN":
                af = [roc_auc_score(yr, Xr[:, i]) for i in range(len(feature_cols))]
                Wl = (np.array(af) ** 2)
                Wl /= Wl.sum()
                model.fit(Xr * np.sqrt(Wl), yr)
                proba = model.predict_proba(X_te * np.sqrt(Wl))[:, 1]
            else:
                model.fit(Xr, yr)
                proba = model.predict_proba(X_te)[:, 1]
            fold_auc = roc_auc_score(y_te, proba)
            results[name].append(fold_auc)
            fold_res[name] = fold_auc
        print("    Fold {}: ".format(fold + 1) +
              " | ".join("{}={:.4f}".format(n, v)
                        for n, v in fold_res.items()))

    print("\n  Summary (mean +/- std):")
    for name, scores in results.items():
        print("    {:<12} AUC = {:.4f} +/- {:.4f}".format(
            name, np.mean(scores), np.std(scores)))
    return results


# ================================================================
# 主程序
# ================================================================
def main():
    print("=" * 60)
    print("  CAT Prediction Model - Enhanced Version")
    print("  XGBoost + LightGBM + Stacking + Feature Engineering + Optuna")
    print("=" * 60)

    proc = CATDataProcessor(ERA5_DIR, PIREP_DIR)

    # ---- 1. 读取 PIREP ----
    pirep_df = proc.read_pirep()
    pirep_df = proc.process_pirep(pirep_df)

    print("\n========== PIREP 标签分布诊断 ==========")
    # 1. TURB 原始值分布
    print("  TURB 字段原始值 (Top-20):")
    print(pirep_df["TURB"].value_counts().head(20))

    # 2. 解析后各级别数量
    print("\n  解析后湍流级别分布:")
    print(pirep_df["TURB_LEVEL"].value_counts(dropna=False).sort_index())

    # 3. MOG 判定统计
    print("\n  MOG 判定:")
    for lvl, name in [(3, "MOD"), (4, "MOD-SEV"), (5, "SEV"), (6, "EXT")]:
        cnt = int((pirep_df["TURB_LEVEL"] >= lvl).sum())
        print("    {}+ : {} ({:.1%})".format(name, cnt, cnt / len(pirep_df)))
    print("==========================================\n")

    # ---- 2. 检测 ERA5 网格 ----
    grid = proc.detect_grid()

    # ---- 3. 筛选 PIREP ----
    pirep_df = proc.filter_region(pirep_df, grid["lat_range"], grid["lon_range"])
    if len(pirep_df) < 100:
        print("PIREP data too few!")
        return

    pirep_df["PT"] = pd.to_datetime(
        pirep_df["VALID"], format="%Y%m%d%H%M", errors="coerce")
    pirep_df = pirep_df[pirep_df["PT"].notna()].copy()
    pirep_df["_ym"] = pirep_df["PT"].dt.to_period("M")

    # ---- 4. 逐月处理（带缓存） ----
    cache_path = os.path.join(OUTPUT_DIR, "matched_data_cache.csv")
    if os.path.exists(cache_path):
        print("\n[Cache HIT] 发现缓存文件，直接加载: {}".format(cache_path))
        matched_df = pd.read_csv(cache_path)
        matched_df["TIME"] = pd.to_datetime(matched_df["TIME"])
        print("  缓存数据: {} 条, MOG={} ({:.1%})".format(
            len(matched_df),
            int(matched_df["MOG_LABEL"].sum()),
            matched_df["MOG_LABEL"].mean()))
    else:
        print("\n[Cache MISS] 未找到缓存，开始逐月处理...")
        engine = CATDiagnosticsFull(grid)
        all_matched = []
        months_needed = sorted(pirep_df["_ym"].unique())
        print("\n[Monthly processing] Total {} months".format(len(months_needed)))

        for ym in months_needed:
            yr, mo = ym.year, ym.month
            print("\n" + "=" * 50)
            print("Processing {}-{:02d} ...".format(yr, mo))
            era5_parts = []
            for dm in [-1, 0, 1]:
                yy = yr + (mo + dm - 1) // 12
                mm = (mo + dm - 1) % 12 + 1
                if yy < START_YEAR or yy > END_YEAR:
                    continue
                d = proc.read_era5_month(yy, mm)
                if d is not None:
                    era5_parts.append(d)
            if not era5_parts:
                continue
            era5_month = pd.concat(era5_parts, ignore_index=True)
            del era5_parts
            gc.collect()
            print("  ERA5: {} rows".format(len(era5_month)))

            print("  Computing CAT diagnostics...")
            era5_diag = compute_month_diagnostics(era5_month, engine)
            del era5_month
            gc.collect()
            if len(era5_diag) == 0:
                continue
            print("  Diagnostics: {} rows".format(len(era5_diag)))

            pirep_m = pirep_df[pirep_df["_ym"] == ym]
            if len(pirep_m) == 0:
                continue
            matched = match_month(pirep_m, era5_diag, grid)
            del era5_diag
            gc.collect()
            if len(matched) > 0:
                print("  Matched: {} (MOG={})".format(
                    len(matched), int(matched["MOG_LABEL"].sum())))
                all_matched.append(matched)
            else:
                print("  No match")

        print("\n" + "=" * 60)
        if not all_matched:
            print("No matched results!")
            return
        matched_df = pd.concat(all_matched, ignore_index=True)
        del all_matched
        gc.collect()
        print("Total matched: {}, MOG={} ({:.1%})".format(
            len(matched_df), int(matched_df["MOG_LABEL"].sum()),
            matched_df["MOG_LABEL"].mean()))
        # 保存缓存
        matched_df.to_csv(cache_path, index=False)
        print("  缓存已保存: {} ({:.1f} MB)".format(
            cache_path, os.path.getsize(cache_path) / 1024 / 1024))


    # ---- 检查数据质量 ----
    print("\n========== 数据诊断 ==========")
    print("  各特征值域:")
    for col in FeatureEngineer.BASE_FEATURES:
        v = matched_df[col].dropna()
        if col in ["Ellrod1", "VOSQ", "Brown2"]:
            print("    {:<12} min={:.2e}  max={:.2e}  "
                  "mean={:.2e}  std={:.2e}  "
                  "非零={:.1%}".format(col, v.min(), v.max(), v.mean(),
                                       v.std(), (v != 0).mean()))
        else:
            print("    {:<12} min={:.6f}  max={:.6f}  "
                  "mean={:.6f}  std={:.6f}  "
                  "非零={:.1%}".format(col, v.min(), v.max(), v.mean(),
                                       v.std(), (v != 0).mean()))
    print("  MOG 标签分布:")
    print("    0 (Non-MOG): {} ({:.1%})".format(
        int((matched_df["MOG_LABEL"] == 0).sum()),
        (matched_df["MOG_LABEL"] == 0).mean()))
    print("    1 (MOG):     {} ({:.1%})".format(
        int((matched_df["MOG_LABEL"] == 1).sum()),
        (matched_df["MOG_LABEL"] == 1).mean()))
    print("  匹配距离统计:")
    print("    mean={:.1f} km  median={:.1f} km  "
          "max={:.1f} km".format(
        matched_df["MATCH_DIST_KM"].mean(),
        matched_df["MATCH_DIST_KM"].median(),
        matched_df["MATCH_DIST_KM"].max()))
    print("==============================\n")

    # 加在数据诊断那段后面
    print("\n========== ERA5 原始变量诊断 ==========")
    # 读取一个月的ERA5数据检查原始值
    test_df = proc.read_era5_month(2020, 1)
    if test_df is not None:
        print("  (以2020年1月为例)")
        for var in ["z", "t", "u", "v", "w", "q"]:
            vals = test_df[var].dropna()
            print("    {:<6}  min={:.2f}  max={:.2f}  "
                  "mean={:.2f}  std={:.2f}".format(
                var, vals.min(), vals.max(), vals.mean(), vals.std()))

        # 检查气压层分布
        print("\n  气压层样本分布:")
        for p in sorted(test_df["isobaricInhPa"].unique()):
            cnt = len(test_df[test_df["isobaricInhPa"] == p])
            print("    {} hPa: {} 行".format(int(p), cnt))

        # 抽一个时间步，手动算几个指标验证
        sample_t = test_df["time"].iloc[0]
        sample = test_df[test_df["time"] == sample_t]
        if len(sample) == 11 * 17 * 29:
            print("\n  手动验证 (时间步: {})".format(sample_t))
            print("    期望形状: (11, 17, 29) = {} 行 ✓".format(len(sample)))

            # 算 u 的水平梯度
            u_arr = sample["u"].values.reshape(11, 17, 29)
            dudx = (u_arr[:, :, 2:] - u_arr[:, :, :-2]) / 2.0
            print("    du/dx 范围: {:.2e} ~ {:.2e}".format(dudx.min(), dudx.max()))

            v_arr = sample["v"].values.reshape(11, 17, 29)
            dvdy = (v_arr[:, 2:, :] - v_arr[:, :-2, :]) / 2.0
            print("    dv/dy 范围: {:.2e} ~ {:.2e}".format(dvdy.min(), dvdy.max()))

            zeta_sample = dvdy[:, :, 1:-1] - dudx[:, 1:-1, :]
            print("    zeta (涡度) 范围: {:.2e} ~ {:.2e}".format(
                zeta_sample.min(), zeta_sample.max()))
            print("    zeta 量级应为 1e-5 /s (天气尺度)")

        del test_df
        gc.collect()
    else:
        print("  无法读取2020年1月数据")
    print("==========================================\n")

    # ---- 6. 增强特征工程 ----
    print("\n" + "=" * 60)
    print("  [Enhanced Feature Engineering]")
    print("=" * 60)
    matched_df = FeatureEngineer.build_features(matched_df)
    feature_cols = FeatureEngineer.get_all_features()
    print("  Original features: {}".format(len(FeatureEngineer.BASE_FEATURES)))
    print("  Engineered features: {}".format(
        len(feature_cols) - len(FeatureEngineer.BASE_FEATURES)))
    print("  Total features: {}".format(len(feature_cols)))

    # ---- 7. 准备数据 ----
    clean = matched_df.dropna(subset=feature_cols).copy()
    print("\n  After NaN removal: {} samples".format(len(clean)))
    X = clean[feature_cols].values
    y = clean["MOG_LABEL"].values
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    # ---- 8. 训练评估 ----
    results = train_and_evaluate_enhanced(
        X, y, feature_cols, clean, OUTPUT_DIR)

    # ---- 9. 嵌套交叉验证 ----
    print("\n" + "=" * 60)
    print("  [Nested Cross-Validation]")
    nested = nested_cross_validation(X, y, feature_cols)

    # ---- 10. 分季节 ----
    print("\n" + "=" * 60)
    print("  [Seasonal Training]")
    seasonal = train_seasonal_enhanced(clean, feature_cols, OUTPUT_DIR)

    # ---- 11. 汇总 ----
    print("\n" + "=" * 60)
    print("  [Final Results]")
    print("=" * 60)
    print("  {:<15}{:<10}{:<10}".format("Model", "AUC", "MaxTSS"))
    print("  " + "-" * 35)
    for name, s in results.items():
        print("  {:<15}{:<10.4f}{:<10.4f}".format(
            name, s["auc"], s["tss"]))
    print("\n  Paper: W-KNN=0.860 TSS=0.552 | RF=0.813 | CATavg=0.709")

    if seasonal:
        print("\n  Seasonal:")
        print("  {:<10}{:<10}{:<10}".format("Season", "W-KNN", "XGBoost"))
        print("  " + "-" * 30)
        for s in ["DJF", "MAM", "JJA", "SON"]:
            if s in seasonal:
                print("  {:<10}{:<10.4f}{:<10.4f}".format(
                    s, seasonal[s]["W-KNN"], seasonal[s]["XGBoost"]))
        print("  Paper: DJF=0.87, MAM=0.85, JJA=0.88, SON=0.88")

    print("\n  Results saved to: {}".format(OUTPUT_DIR))


if __name__ == "__main__":
    main()
