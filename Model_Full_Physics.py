import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.metrics import roc_curve, auc, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
import gc

warnings.filterwarnings('ignore')

# ================================================================
# 配置
# ================================================================
OUTPUT_DIR = r"D:\pcProject\CATprediction\Paper_Result"
ERA5_DIR = r"D:\pcProject\CATprediction\Data\ERA5_7_Parse"
PIREP_DIR = r"D:\pcProject\CATprediction\Data\PIREP_7_Parse"
START_YEAR, END_YEAR = 2019, 2025
TIME_TOL_H, DIST_TOL_KM = 3, 100

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"输出目录: {OUTPUT_DIR}")


# ================================================================
# 第一部分：数据读取与预处理
# ================================================================
class CATDataProcessor:
    """读取ERA5和PIREP数据的类"""

    def __init__(self, era5_dir, pirep_dir):
        self.era5_dir = Path(era5_dir)
        self.pirep_dir = Path(pirep_dir)

    # ---------- ERA5 ----------
    def read_era5_month(self, year, month):
        """读取单月ERA5数据，仅保留所需列以节省内存"""
        filename = f"{year}.{month}.csv"
        filepath = self.era5_dir / filename
        if not filepath.exists():
            return None
        usecols = ['time', 'isobaricInhPa', 'latitude', 'longitude',
                   'z', 'q', 't', 'u', 'v', 'w']
        df = pd.read_csv(filepath, usecols=usecols)
        df['time'] = pd.to_datetime(df['time'])
        return df

    def detect_grid(self):
        """从第一个可用文件检测网格结构"""
        print("\n【检测ERA5网格信息】")
        for y in range(START_YEAR, END_YEAR + 1):
            for m in range(1, 13):
                df = self.read_era5_month(y, m)
                if df is not None and len(df) > 0:
                    lats = sorted(df['latitude'].unique())
                    lons = sorted(df['longitude'].unique())
                    pres = sorted(df['isobaricInhPa'].unique())
                    dlat = round(lats[1] - lats[0], 6)
                    dlon = round(lons[1] - lons[0], 6)
                    grid = {
                        'lats': np.array(lats), 'lons': np.array(lons),
                        'pressures': np.array(pres),
                        'dlat': dlat, 'dlon': dlon,
                        'n_lev': len(pres), 'n_lat': len(lats), 'n_lon': len(lons),
                        'lat_range': (min(lats), max(lats)),
                        'lon_range': (min(lons), max(lons)),
                    }
                    print(f"  纬度: [{min(lats)}, {max(lats)}] dlat={dlat} ({len(lats)}个)")
                    print(f"  经度: [{min(lons)}, {max(lons)}] dlon={dlon} ({len(lons)}个)")
                    print(f"  气压层: {pres} ({len(pres)}层)")
                    print(f"  每时间步网格点: {len(pres) * len(lats) * len(lons)}")
                    del df;
                    gc.collect()
                    return grid
        raise ValueError("无法检测ERA5网格，请检查数据文件！")

    # ---------- PIREP ----------
    def read_pirep(self):
        """读取所有PIREP数据"""
        print("\n【读取PIREP数据】")
        files = sorted(list(self.pirep_dir.glob("*_all.csv")))
        if not files:
            files = sorted(list(self.pirep_dir.glob("*.csv")))
        parts = []
        for f in files:
            print(f"  {f.name}")
            parts.append(pd.read_csv(f))
        if not parts:
            raise ValueError("未找到PIREP文件！")
        df = pd.concat(parts, ignore_index=True)
        del parts;
        gc.collect()
        print(f"  PIREP总数: {len(df)}")
        return df

    def process_pirep(self, df):
        """处理PIREP湍流标签（支持原始PIREP文本格式 + 高空过滤）"""
        print("\n【处理PIREP标签】")

        def parse_turb_level(s):
            """
            解析PIREP湍流文本为数值等级
            原始PIREP格式: [频率] + 强度 + [类型]
              频率: OCNL(偶尔), CONS(持续), INTM(间歇), 省略=OCNL
              强度: NEG, LGT, LGT-MOD, MOD, MOD-SEV, SEV, EXT
              类型: CHOP(颠簸), CAT(晴空), 省略=CAT
            返回: 0=NEG, 1=LGT, 2=LGT-MOD, 3=MOD, 4=MOD-SEV, 5=SEV, 6=EXT
            """
            if pd.isna(s):
                return np.nan
            s = str(s).strip().upper()
            if s in ['', 'NONE', 'SMOOTH']:
                return np.nan

            # 标准值直接映射
            std = {'NEG': 0, 'LGT': 1, 'LGT-MOD': 2, 'MOD': 3,
                   'MOD-SEV': 4, 'SEV': 5, 'EXT': 6}
            if s in std:
                return std[s]

            # 复杂格式解析: "OCNL LGT CHOP", "CONS MOD", "LGT-MOD CHOP"
            # 规则: LGT-MOD优先匹配，否则取最高强度
            if 'LGT-MOD' in s:
                return 2
            if 'NEG' in s:
                return 0
            if 'EXT' in s:
                return 6
            if 'SEV' in s:
                return 5
            if 'MOD' in s:
                return 3
            if 'LGT' in s:
                return 1
            if 'CHOP' in s:
                return 1  # 只有CHOP无强度，默认LGT
            return np.nan

        df['TURB_LEVEL'] = df['TURB'].apply(parse_turb_level)

        # ★ 论文MOG定义: MOD(3) 及以上
        df['MOG_LABEL'] = (df['TURB_LEVEL'] >= 3).astype(int)

        # ★ 排除无湍流信息报告（论文Table 1: Missing 18.12%被排除）
        before_nan = len(df)
        df = df[df['TURB_LEVEL'].notna()].copy()
        print(f"  排除无湍流信息: {before_nan} → {len(df)} 条")

        # ★★★ 论文关键过滤: 仅保留 FL ≥ 200 高空报告 ★★★
        # 论文Section 2.1: "altitudes predominantly range from 20,000 to 50,000 ft (FL200–500)"
        # 低空报告含大量CHOP(颠簸)，非CAT，会严重稀释MOG比例
        if 'FL' in df.columns:
            def parse_fl(fl_val):
                try:
                    nums = ''.join(filter(str.isdigit, str(fl_val)))
                    return float(nums) if nums else np.nan
                except:
                    return np.nan

            df['_FL'] = df['FL'].apply(parse_fl)
            before_fl = len(df)
            df = df[df['_FL'] >= 200].copy()
            df.drop(columns=['_FL'], inplace=True)
            print(f"  高空过滤(FL≥200): {before_fl} → {len(df)} 条")
        else:
            print("  ⚠️ 未找到FL字段，跳过高空过滤")

        mog_count = int(df['MOG_LABEL'].sum())
        mog_pct = df['MOG_LABEL'].mean()
        print(f"  有效PIREP: {len(df)}, MOG: {mog_count} ({mog_pct:.1%})")
        print(f"  论文MOG比例: ~48.28%")

        # 打印详细分布
        print("  湍流等级分布:")
        level_names = {0: 'NEG', 1: 'LGT', 2: 'LGT-MOD',
                       3: 'MOD', 4: 'MOD-SEV', 5: 'SEV', 6: 'EXT'}
        for lv in sorted(df['TURB_LEVEL'].dropna().unique()):
            cnt = int((df['TURB_LEVEL'] == lv).sum())
            name = level_names.get(int(lv), '?')
            tag = " → MOG" if lv >= 3 else ""
            print(f"    {name:<10} {cnt:>8} ({100 * cnt / len(df):5.1f}%){tag}")

        return df

    def filter_region(self, df, lat_range, lon_range):
        """按经纬度范围筛选PIREP"""
        lat0, lat1 = lat_range
        lon0, lon1 = lon_range
        filt = df[
            (df['LAT'] >= lat0) & (df['LAT'] <= lat1) &
            (df['LON'] >= lon0) & (df['LON'] <= lon1)
            ].copy()
        print(f"\n【区域筛选】纬度[{lat0},{lat1}] 经度[{lon0},{lon1}]")
        print(f"  筛选后: {len(filt)}/{len(df)} 条, MOG={int(filt['MOG_LABEL'].sum())}")
        return filt


# ================================================================
# 第二部分：CAT诊断指标（基于论文Table 2物理公式）
# ================================================================
class CATDiagnosticsFull:
    """
    基于论文 Table 2 的8个CAT诊断指标
    使用3D网格空间中心差分计算水平/垂直导数
    所需ERA5变量: u, v, t, z, q, w (全部已有)

    8个指标与论文对应:
      1. 1/Ri   - Richardson数倒数
      2. EDR    - Eddy Dissipation Rate
      3. Ellrod1 - Ellrod湍流指数
      4. VOSQ   - 涡度平方
      5. UBF    - 非线性平衡方程残差
      6. VWS    - 垂直风切变
      7. TEMPG  - 水平温度梯度
      8. Brown2 - Brown能量耗散率指数
    """

    def __init__(self, grid):
        self.g = 9.80665  # 重力加速度 m/s²
        self.Rd = 287.05  # 干空气气体常数
        self.cp = 1004.0  # 定压比热
        self.omega = 7.292e-5  # 地球自转角速度
        self.Re = 6.371e6  # 地球半径
        self.grid = grid

        # 预计算网格间距
        lats_rad = np.deg2rad(grid['lats'])
        self.dy = grid['dlat'] * 111320.0  # 南北间距
        self.dx = grid['dlon'] * 111320.0 * np.cos(lats_rad)  # 东西间距(随纬度变化)

        # 科里奥利参数 f = 2Ω sin(φ) 和 β = df/dy
        self.f_cor = (2 * self.omega * np.sin(lats_rad))[np.newaxis, :, np.newaxis]
        self.beta = (2 * self.omega * np.cos(lats_rad) / self.Re)[np.newaxis, :, np.newaxis]

        # dx缓存 (避免重复broadcast)
        self._dx_cache = {}

    def _dx_grid(self, shape):
        """生成与f同shape的dx网格，按shape缓存"""
        if shape not in self._dx_cache:
            self._dx_cache[shape] = np.broadcast_to(
                self.dx[np.newaxis, :, np.newaxis], shape).copy()
        return self._dx_cache[shape]

    # ---- 空间导数 (中心差分 + 边界单侧差分) ----

    def ddx(self, f):
        """∂f/∂x — 沿经度(东西)方向"""
        dx_g = self._dx_grid(f.shape)
        r = np.full_like(f, np.nan)
        r[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * dx_g[:, :, 1:-1])
        r[:, :, 0] = (f[:, :, 1] - f[:, :, 0]) / dx_g[:, :, 0]
        r[:, :, -1] = (f[:, :, -1] - f[:, :, -2]) / dx_g[:, :, 0]
        return r

    def ddy(self, f):
        """∂f/∂y — 沿纬度(南北)方向"""
        r = np.full_like(f, np.nan)
        r[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) / (2.0 * self.dy)
        r[:, 0, :] = (f[:, 1, :] - f[:, 0, :]) / self.dy
        r[:, -1, :] = (f[:, -1, :] - f[:, -2, :]) / self.dy
        return r

    def ddz(self, f, h):
        """∂f/∂z — 垂直方向，基于位势高度差"""
        nl = f.shape[0]
        r = np.full_like(f, np.nan)
        dz = np.abs(np.diff(h, axis=0))  # 相邻层高度差
        # 内部层：中心差分
        for k in range(1, nl - 1):
            dz_avg = (dz[k - 1] + dz[k]) / 2.0
            m = dz_avg > 0
            r[k, m] = (f[k + 1, m] - f[k - 1, m]) / (2.0 * dz_avg[m])
        # 顶层/底层：单侧差分
        m0 = dz[0] > 0
        r[0, m0] = (f[1, m0] - f[0, m0]) / dz[0, m0]
        me = dz[-1] > 0
        r[-1, me] = (f[-1, me] - f[-2, me]) / dz[-1, me]
        return r

    def laplacian(self, f):
        """∇²f = ∂²f/∂x² + ∂²f/∂y² (用于UBF)"""
        dx_g = self._dx_grid(f.shape)
        r = np.full_like(f, np.nan)
        # ∂²f/∂x²
        r[:, :, 1:-1] = (f[:, :, 2:] - 2 * f[:, :, 1:-1] + f[:, :, :-2]) / (dx_g[:, :, 1:-1] ** 2)
        r[:, :, 0] = (f[:, :, 1] - 2 * f[:, :, 0]) / (dx_g[:, :, 0] ** 2)
        r[:, :, -1] = (f[:, :, -2] - 2 * f[:, :, -1]) / (dx_g[:, :, 0] ** 2)
        # ∂²f/∂y²
        r[:, 1:-1, :] += (f[:, 2:, :] - 2 * f[:, 1:-1, :] + f[:, :-2, :]) / (self.dy ** 2)
        r[:, 0, :] += (f[:, 1, :] - 2 * f[:, 0, :]) / (self.dy ** 2)
        r[:, -1, :] += (f[:, -2, :] - 2 * f[:, -1, :]) / (self.dy ** 2)
        return r

    # ---- 核心计算：单个时间步 ----

    def compute(self, df_t):
        """
        对单个时间步计算全部8个诊断指标
        df_t: 单时间步ERA5 DataFrame (须含 isobaricInhPa,latitude,longitude,z,q,t,u,v,w)
        返回: 添加了诊断列的DataFrame，若网格不完整返回None
        """

        # ====== 添加气压层过滤 ======
        df_t = df_t[df_t['isobaricInhPa'].between(125, 500)].copy()

        g = self.grid
        nl, ny, nx = g['n_lev'], g['n_lat'], g['n_lon']
        expected = nl * ny * nx

        # 排序并重塑为3D数组
        df_s = df_t.sort_values(['isobaricInhPa', 'latitude', 'longitude']).reset_index(drop=True)
        if len(df_s) != expected:
            return None

        A = {}
        for v in ['z', 'q', 't', 'u', 'v', 'w']:
            A[v] = df_s[v].values.reshape(nl, ny, nx).astype(np.float64)

        # 位势高度
        h = A['z'] / self.g

        # 虚位温 θ_v = θ × (1 + 0.608q)
        # θ = T × (P0/P)^(Rd/cp)
        P0 = 1000.0
        p3d = np.zeros_like(h)
        for i, p in enumerate(g['pressures']):
            p3d[i] = p
        theta_v = A['t'] * (P0 / p3d) ** (self.Rd / self.cp) * (1.0 + 0.608 * A['q'])

        # ---- 水平导数 ----
        u_x = self.ddx(A['u']);
        u_y = self.ddy(A['u'])
        v_x = self.ddx(A['v']);
        v_y = self.ddy(A['v'])

        # ---- 垂直导数 ----
        u_z = self.ddz(A['u'], h);
        v_z = self.ddz(A['v'], h)
        theta_v_z = self.ddz(theta_v, h)

        # ---- 中间量 ----
        VWS = np.sqrt(u_z ** 2 + v_z ** 2)  # 垂直风切变
        N2 = (self.g / (theta_v + 1e-10)) * theta_v_z  # Brunt-Väisälä频率²
        S2 = u_z ** 2 + v_z ** 2  # 垂直风切变²
        Ri = np.where(S2 > 1e-10, N2 / S2, np.inf)  # Richardson数

        zeta = v_x - u_y  # 相对涡度 ζ
        stretching = v_x + u_y  # 伸缩变形
        shearing = u_x - v_y  # 切变变形
        total_def = np.sqrt(stretching ** 2 + shearing ** 2)  # 总变形
        abs_vort = zeta + self.f_cor  # 绝对涡度 ζa

        # ================================================================
        # 8个诊断指标（严格按论文Table 2公式）
        # ================================================================

        # 1. 1/Ri  — Richardson数倒数（论文Figure 5中标注为 1/Ri）
        inv_Ri = np.where(np.abs(Ri) > 0.01, 1.0 / Ri, 0.0)

        # 2. EDR — Eddy Dissipation Rate
        #    论文: EDR = ε^(1/3) × 100, 其中 ε = CKP² × TKE × (∂U/∂z)
        #    因ERA5无TKE，用参数化: ε ∝ VWS × stab(Ri), stab在Ri<Ri_c时>0
        Ri_c = 0.25
        stab = np.where(Ri < 0, 1.0,
                        np.where(Ri < Ri_c, np.clip(1.0 - Ri / Ri_c, 0, 1), 0.01))
        EDR = np.nan_to_num(VWS * stab * 0.5, nan=0.0)

        # 3. Ellrod1 = VWS × Deformation
        Ellrod1 = VWS * total_def

        # 4. VOSQ = ζ² (涡度平方)
        VOSQ = zeta ** 2

        # 5. UBF = |-∇²Φ + 2J(u,v) + fζ - βu|
        #    Φ = z (位势), J(u,v) = ∂u/∂x·∂v/∂y - ∂u/∂y·∂v/∂x
        lap_z = self.laplacian(A['z'])
        J_uv = u_x * v_y - u_y * v_x
        UBF = np.abs(-lap_z + 2.0 * J_uv + self.f_cor * zeta - self.beta * A['u'])

        # 6. VWS = √((∂u/∂z)² + (∂v/∂z)²)
        VWS_diag = VWS.copy()

        # 7. TEMPG = |∇_H T| = √((∂T/∂x)² + (∂T/∂y)²)
        TEMPG = np.sqrt(self.ddx(A['t']) ** 2 + self.ddy(A['t']) ** 2)

        # 8. Brown2 = (1/24) × √(0.3ζa² + Def²) × VWS
        Brown2 = (1.0 / 24.0) * np.sqrt(0.3 * abs_vort ** 2 + total_def ** 2) * VWS

        # ---- 组装结果 ----
        out = pd.DataFrame({
            'isobaricInhPa': df_s['isobaricInhPa'].values,
            'latitude': df_s['latitude'].values,
            'longitude': df_s['longitude'].values,
        })
        if 'time' in df_s.columns:
            out['time'] = df_s['time'].values
        out['Ri'] = inv_Ri.flatten()
        out['EDR'] = EDR.flatten()
        out['Ellrod1'] = Ellrod1.flatten()
        out['VOSQ'] = VOSQ.flatten()
        out['UBF'] = UBF.flatten()
        out['VWS'] = VWS_diag.flatten()
        out['TEMPG'] = TEMPG.flatten()
        out['Brown2'] = Brown2.flatten()
        return out


def compute_month_diagnostics(era5_df, engine):
    """计算整月所有时间步的诊断指标"""
    era5_df['time'] = pd.to_datetime(era5_df['time'])
    times = sorted(era5_df['time'].unique())
    total = len(times)
    results = []
    cols = ['isobaricInhPa', 'latitude', 'longitude', 'z', 'q', 't', 'u', 'v', 'w', 'time']

    for i, t in enumerate(times):
        if (i + 1) % 200 == 0:
            print(f"    时间步 {i + 1}/{total} ...")
        df_t = era5_df.loc[era5_df['time'] == t, cols]
        try:
            r = engine.compute(df_t)
            if r is not None:
                results.append(r)
        except Exception:
            pass

    if results:
        return pd.concat(results, ignore_index=True)
    return pd.DataFrame()


# ================================================================
# 第三部分：PIREP-ERA5 匹配
# ================================================================

def fl_to_pressure(fl):
    """飞行高度层(百英尺) → 气压"""
    height_m = fl * 30.48
    P0, T0, L = 1013.25, 288.15, 0.0065
    R, grav = 287.05, 9.80665
    if height_m <= 11000:
        T = T0 - L * height_m
        P = P0 * (T / T0) ** (grav / (L * R))
    else:
        T11 = 216.65
        P11 = P0 * (T11 / T0) ** (grav / (L * R))
        P = P11 * np.exp(-grav * (height_m - 11000) / (R * T11))
    return P


def match_month(pirep_month, era5_diag, grid):
    """匹配单月PIREP与ERA5诊断数据"""
    if len(pirep_month) == 0 or len(era5_diag) == 0:
        return pd.DataFrame()

    era5_diag['td'] = pd.to_datetime(era5_diag['time'])
    avail_p = sorted(era5_diag['isobaricInhPa'].unique())

    matched = []
    for _, row in pirep_month.iterrows():
        try:
            pt = datetime.strptime(str(row['VALID']), '%Y%m%d%H%M')
            plat, plon = float(row['LAT']), float(row['LON'])
            fl_str = str(row['FL'])
            fl_num = ''.join(filter(str.isdigit, fl_str))
            if not fl_num:
                continue
            fl = float(fl_num)
            tgt_p = fl_to_pressure(fl)
            closest_p = min(avail_p, key=lambda p: abs(p - tgt_p))

            t_lo = pt - timedelta(hours=TIME_TOL_H)
            t_hi = pt + timedelta(hours=TIME_TOL_H)
            sub = era5_diag[
                (era5_diag['td'] >= t_lo) &
                (era5_diag['td'] <= t_hi) &
                (era5_diag['isobaricInhPa'] == closest_p)
                ]
            if len(sub) == 0:
                continue
            sub = sub.copy()
            sub['dist'] = np.sqrt(
                (sub['latitude'] - plat) ** 2 + (sub['longitude'] - plon) ** 2)
            best = sub.nsmallest(1, 'dist').iloc[0]
            dkm = best['dist'] * 111
            if dkm > DIST_TOL_KM:
                continue
            matched.append({
                'Ri': best.get('Ri', np.nan),
                'EDR': best.get('EDR', np.nan),
                'Ellrod1': best.get('Ellrod1', np.nan),
                'VOSQ': best.get('VOSQ', np.nan),
                'UBF': best.get('UBF', np.nan),
                'VWS': best.get('VWS', np.nan),
                'TEMPG': best.get('TEMPG', np.nan),
                'Brown2': best.get('Brown2', np.nan),
                'MOG_LABEL': row['MOG_LABEL'],
                'FL': fl, 'LAT': plat, 'LON': plon,
                'TIME': pt, 'MATCH_DIST_KM': dkm,
                'MATCH_P': closest_p,
            })
        except Exception:
            continue

    if matched:
        return pd.DataFrame(matched)
    return pd.DataFrame()


# ================================================================
# 第四部分：模型训练与评估 + 可视化
# ================================================================

def train_and_evaluate(X, y, feature_cols, matched_df, output_dir):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.calibration import calibration_curve

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"  训练集: {len(X_train)}(MOG={y_train.sum()})  "
          f"测试集: {len(X_test)}(MOG={y_test.sum()})")
    print(f"  ★ MOG比例: 训练{y_train.mean():.2%}, 测试{y_test.mean():.2%} "
          f"(论文基准: ~48%)")

    Xr, yr = SMOTE(random_state=42).fit_resample(X_train, y_train)
    print(f"  SMOTE后: {len(Xr)}(MOG={yr.sum()})")

    # ---- 特征权重 ----
    aucs = []
    for i, c in enumerate(feature_cols):
        a = roc_auc_score(yr, Xr[:, i])
        aucs.append(a)
    a2 = np.array(aucs)**2
    W = a2 / a2.sum()
    print("  特征权重:")
    for c, w in zip(feature_cols, W):
        print(f"    {c:<10} AUC={aucs[feature_cols.index(c)]:.4f}  W={w:.4f}")

    # ============ 图1: 特征权重 ============
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(feature_cols, W, color=plt.cm.Blues(np.linspace(0.3, 0.9, len(feature_cols))))
    ax.set_title('Feature Weights (Eq.3)'); ax.set_ylabel('W')
    for i, (c, w) in enumerate(zip(feature_cols, W)):
        ax.text(i, w + 0.003, f'{w:.3f}', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_feature_weights.png'), dpi=300); plt.close()

    # ============ 图2: 匹配距离 ============
    if 'MATCH_DIST_KM' in matched_df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(matched_df['MATCH_DIST_KM'], bins=40, color='steelblue', alpha=0.8)
        ax.axvline(matched_df['MATCH_DIST_KM'].mean(), color='red', ls='--',
                   label=f"Mean={matched_df['MATCH_DIST_KM'].mean():.1f}km")
        ax.set_title('Matching Distance'); ax.set_xlabel('km'); ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fig_match_dist.png'), dpi=300); plt.close()

    # ================================================================
    # ★★★ 修复1: CATavg 使用 Min-Max 归一化（论文公式4）★★★
    # ================================================================
    # 从 clean DataFrame 获取原始值（非Z-score）
    X_orig = matched_df[feature_cols].values
    X_orig_train, X_orig_test = train_test_split(
        X_orig, test_size=0.2, random_state=42, stratify=y)  # 用相同random_state保证对齐

    # 对每个特征做 Min-Max 归一化到 [0, 1]
    X_mm_train = np.zeros_like(X_orig_train)
    X_mm_test = np.zeros_like(X_orig_test)
    for i in range(len(feature_cols)):
        col_min = X_orig_train[:, i].min()
        col_max = X_orig_train[:, i].max()
        if col_max - col_min > 1e-10:
            X_mm_train[:, i] = (X_orig_train[:, i] - col_min) / (col_max - col_min)
            X_mm_test[:, i] = (X_orig_test[:, i] - col_min) / (col_max - col_min)
        else:
            X_mm_train[:, i] = 0.0
            X_mm_test[:, i] = 0.0

    # CATavg = Σ Wi × Di（Min-Max归一化后的值）
    pa = np.average(X_mm_test, axis=1, weights=W)
    print(f"\n  ★ CATavg: 使用Min-Max归一化（论文公式4）")

    # ---- 训练 W-KNN 和 RF（仍用Z-score，适合距离度量）----
    K = 27
    wknn = KNeighborsClassifier(n_neighbors=K, metric='euclidean', weights='distance')
    wknn.fit(Xr * np.sqrt(W), yr)
    pw = wknn.predict_proba(X_test * np.sqrt(W))[:, 1]

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(Xr, yr)
    pr = rf.predict_proba(X_test)[:, 1]

    # ================================================================
    # ★★★ 修复2: K值交叉验证（而非硬编码27）★★★
    # ================================================================
    print("\n  K值交叉验证:")
    from sklearn.model_selection import cross_val_score
    best_k, best_cv = 27, 0
    for k_test in [5, 9, 15, 21, 27, 35, 51, 71]:
        cv_scores = cross_val_score(
            KNeighborsClassifier(n_neighbors=k_test, metric='euclidean', weights='distance'),
            Xr * np.sqrt(W), yr, cv=10, scoring='roc_auc')
        mean_cv = cv_scores.mean()
        if mean_cv > best_cv:
            best_cv = mean_cv
            best_k = k_test
        print(f"    K={k_test:<3} CV-AUC={mean_cv:.4f}" +
              (" ← best" if k_test == best_k else ""))
    print(f"  ★ 最优K={best_k} (论文K=27)")

    # 用最优K重新训练
    wknn = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean', weights='distance')
    wknn.fit(Xr * np.sqrt(W), yr)
    pw = wknn.predict_proba(X_test * np.sqrt(W))[:, 1]

    # ---- 评估 ----
    def calc_max_tss(yt, yp):
        ts = []
        for th in np.arange(0, 1.01, 0.01):
            yh = (yp >= th).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, yh).ravel()
            py_ = tp / (tp + fn) if (tp + fn) > 0 else 0
            pn_ = tn / (tn + fp) if (tn + fp) > 0 else 0
            ts.append(py_ + pn_ - 1)
        return max(ts)

    models = {'W-KNN': pw, 'RF': pr, 'CATavg': pa}
    stats = {}
    print(f"\n  {'Model':<10}{'AUC':<10}{'MaxTSS':<10}")
    print("  " + "-" * 30)
    for n, p in models.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        a = auc(fpr, tpr); t = calc_max_tss(y_test, p)
        stats[n] = {'auc': a, 'tss': t, 'fpr': fpr, 'tpr': tpr}
        print(f"  {n:<10}{a:<10.4f}{t:<10.4f}")

    # ============ 图3: ROC ============
    fig, ax = plt.subplots(figsize=(8, 7))
    clr = {'W-KNN': 'blue', 'RF': 'black', 'CATavg': 'red'}
    for n, s in stats.items():
        ax.plot(s['fpr'], s['tpr'], color=clr[n], lw=2.5,
                label=f"{n}(AUC={s['auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'gray', ls='--', lw=1)
    ax.set_xlabel('1-PODn'); ax.set_ylabel('PODy')
    ax.set_title(f'ROC Curve (K={best_k})'); ax.legend(loc='lower right'); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_ROC_curve.png'), dpi=300); plt.close()

    # ============ 图4: 可靠性 ============
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    for n, p, c in [('W-KNN', pw, 'red'), ('RF', pr, 'blue')]:
        pt, pp = calibration_curve(y_test, p, n_bins=10)
        a1.plot(pp, pt, 's-', color=c, label=n)
    a1.plot([0, 1], [0, 1], 'k:'); a1.axhline(y_test.mean(), color='gray', ls='--')
    a1.set_xlabel('Forecast Prob'); a1.set_ylabel('Observed Freq')
    a1.set_title('Reliability Diagram'); a1.legend(); a1.grid(alpha=0.3)
    for n, p, c in [('W-KNN', pw, 'orange'), ('RF', pr, 'steelblue')]:
        a2.hist(p, bins=30, color=c, alpha=0.6, label=n)
    a2.set_xlabel('Prob'); a2.set_ylabel('Count'); a2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_reliability.png'), dpi=300); plt.close()

    # ============ 图5: 各特征AUC ============
    iv = [roc_auc_score(y_test, X_test[:, i]) for i in range(len(feature_cols))]
    si = np.argsort(iv)[::-1]
    sn = [feature_cols[i] for i in si]; sv = [iv[i] for i in si]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(range(len(sn)), sv, color=plt.cm.Set2(np.linspace(0, 1, len(feature_cols))))
    ax.set_yticks(range(len(sn))); ax.set_yticklabels(sn)
    ax.axvline(0.5, color='gray', ls='--')
    # 标注论文基准值
    paper_auc = {'Ri':0.622,'EDR':0.676,'Ellrod1':0.659,'VOSQ':0.578,
                 'UBF':0.552,'VWS':0.655,'TEMPG':0.592,'Brown2':0.615}
    for i, name in enumerate(sn):
        if name in paper_auc:
            ax.plot(paper_auc[name], i, 'rv', markersize=10, label='Paper' if i==0 else '')
    for i, v in enumerate(sv): ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=10)
    ax.set_xlim(0.4, max(max(sv), 0.7) + 0.05); ax.set_xlabel('AUC')
    ax.set_title('Individual AUC (bars=ours, ▼=paper Table5)')
    if any(n in paper_auc for n in sn): ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_individual_AUC.png'), dpi=300); plt.close()

    # ============ 图6: 混淆矩阵 ============
    for n, p, cm_name in [('W-KNN', pw, 'Blues'), ('RF', pr, 'Greens')]:
        fpr2, tpr2, th = roc_curve(y_test, p)
        bt = th[np.argmax(tpr2 - fpr2)]
        yh = (p >= bt).astype(int)
        cm = confusion_matrix(y_test, yh)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap=cm_name)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Non-MOG', 'MOG']); ax.set_yticklabels(['Non-MOG', 'MOG'])
        for ii in range(2):
            for jj in range(2):
                ax.text(jj, ii, str(cm[ii, jj]), ha='center', va='center', fontsize=16,
                        color='white' if cm[ii, jj] > cm.max()/2 else 'black')
        ax.set_title(f'{n} CM (t={bt:.3f})')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'fig_CM_{n}.png'), dpi=300); plt.close()

    # ============ 图7: TSS曲线 ============
    fig, ax = plt.subplots(figsize=(10, 6))
    for n, p, c in [('W-KNN', pw, 'blue'), ('RF', pr, 'black'), ('CATavg', pa, 'red')]:
        tss_c = []
        for th in np.arange(0, 1.01, 0.01):
            yh = (p >= th).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, yh).ravel()
            py_ = tp/(tp+fn) if (tp+fn)>0 else 0
            pn_ = tn/(tn+fp) if (tn+fp)>0 else 0
            tss_c.append(py_ + pn_ - 1)
        ax.plot(np.arange(0, 1.01, 0.01), tss_c, color=c, lw=2, label=n)
    ax.axhline(0, color='gray', ls='--')
    ax.set_xlabel('Threshold'); ax.set_ylabel('TSS')
    ax.set_title('TSS vs Threshold'); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_TSS_threshold.png'), dpi=300); plt.close()

    print(f"\n  ✓ 图表已保存至: {output_dir}")
    return stats


# ================================================================
# 分季节训练与评估
# ================================================================
def train_and_evaluate_seasonal(clean_df, feature_cols, output_dir, n_neighbors=27):
    """按季节独立训练 W-KNN，返回每季结果和综合结果"""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, auc

    def get_season(month):
        if month in [12, 1, 2]:
            return 'DJF'
        elif month in [3, 4, 5]:
            return 'MAM'
        elif month in [6, 7, 8]:
            return 'JJA'
        else:
            return 'SON'

    season_names_cn = {'DJF': '冬季', 'MAM': '春季', 'JJA': '夏季', 'SON': '秋季'}
    season_order = ['DJF', 'MAM', 'JJA', 'SON']

    clean_df = clean_df.copy()
    clean_df['MONTH'] = clean_df['TIME'].dt.month
    clean_df['SEASON'] = clean_df['MONTH'].map(get_season)

    all_season_results = {}

    # ============ 图: 分季节ROC曲线 ============
    fig, ax = plt.subplots(figsize=(8, 7))
    season_colors = {'DJF': '#1f77b4', 'MAM': '#2ca02c', 'JJA': '#ff7f0e', 'SON': '#d62728'}

    for season in season_order:
        df_s = clean_df[clean_df['SEASON'] == season]
        if len(df_s) < 200:
            print(f"  {season} 样本不足({len(df_s)}), 跳过")
            continue

        # ---- 特征准备 (每季独立Z-score) ----
        X_s = df_s[feature_cols].values
        y_s = df_s['MOG_LABEL'].values
        X_s = (X_s - X_s.mean(axis=0)) / (X_s.std(axis=0) + 1e-8)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_s, y_s, test_size=0.2, random_state=42, stratify=y_s)

        # SMOTE
        Xr, yr = SMOTE(random_state=42).fit_resample(X_tr, y_tr)

        # 特征权重
        aucs_feat = [roc_auc_score(yr, Xr[:, i]) for i in range(len(feature_cols))]
        a2 = np.array(aucs_feat) ** 2
        W = a2 / a2.sum()

        # W-KNN
        wknn = KNeighborsClassifier(n_neighbors=n_neighbors, metric='euclidean', weights='distance')
        wknn.fit(Xr * np.sqrt(W), yr)
        pw = wknn.predict_proba(X_te * np.sqrt(W))[:, 1]

        # 评估
        fpr, tpr, _ = roc_curve(y_te, pw)
        a = auc(fpr, tpr)
        t = calc_max_tss_from_proba(y_te, pw)  # 复用已有的TSS函数

        all_season_results[season] = {
            'auc': a, 'tss': t, 'n': len(df_s),
            'mog_pct': df_s['MOG_LABEL'].mean(), 'fpr': fpr, 'tpr': tpr
        }

        # 画ROC
        ax.plot(fpr, tpr, color=season_colors[season], lw=2.5,
                label=f"{season} ({season_names_cn[season]}): AUC={a:.3f}, n={len(df_s)}")

        print(f"  {season} ({season_names_cn[season]}): "
              f"n={len(df_s):>6}, MOG={df_s['MOG_LABEL'].mean():.1%}, "
              f"AUC={a:.4f}, TSS={t:.4f}")

    ax.plot([0, 1], [0, 1], 'gray', ls='--', lw=1)
    ax.set_xlabel('1-PODn');
    ax.set_ylabel('PODy')
    ax.set_title('Seasonal ROC Curves (W-KNN)')
    ax.legend(loc='lower right');
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig_seasonal_ROC.png'), dpi=300)
    plt.close()

    return all_season_results


def calc_max_tss_from_proba(y_true, y_proba):
    """计算 Max TSS（从概率值）"""
    from sklearn.metrics import confusion_matrix
    ts_list = []
    for th in np.arange(0, 1.01, 0.01):
        yh = (y_proba >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yh).ravel()
        py_ = tp / (tp + fn) if (tp + fn) > 0 else 0
        pn_ = tn / (tn + fp) if (tn + fp) > 0 else 0
        ts_list.append(py_ + pn_ - 1)
    return max(ts_list)


# ================================================================
# 主程序
# ================================================================

def main():
    print("=" * 60)
    print("CAT预测模型复现 - 加权KNN（物理公式版）")
    print("=" * 60)

    proc = CATDataProcessor(ERA5_DIR, PIREP_DIR)

    # ---- 1. 读取PIREP ----
    pirep_df = proc.read_pirep()
    pirep_df = proc.process_pirep(pirep_df)

    # ---- 2. 检测ERA5网格 ----
    grid = proc.detect_grid()

    # ---- 3. 筛选PIREP ----
    pirep_df = proc.filter_region(pirep_df, grid['lat_range'], grid['lon_range'])

    if len(pirep_df) < 100:
        print("PIREP数据太少！");
        return

    # 解析PIREP时间
    pirep_df['PT'] = pd.to_datetime(pirep_df['VALID'], format='%Y%m%d%H%M', errors='coerce')
    pirep_df = pirep_df[pirep_df['PT'].notna()].copy()
    pirep_df['_ym'] = pirep_df['PT'].dt.to_period('M')

    # pirep_df = proc.process_pirep(pirep_df)

    # ★★★ 诊断PIREP标签分布 ★★★
    print("\n【PIREP标签分布诊断】")
    print(pirep_df['TURB'].value_counts(dropna=False).head(15))
    print(f"MOG比例: {pirep_df['MOG_LABEL'].mean():.2%}")
    print(f"论文MOG比例: ~48.28%")
    if pirep_df['MOG_LABEL'].mean() < 0.3:
        print("⚠️ 警告: MOG比例远低于论文！建议检查：")
        print("  1. TURB字段的文本值是否与论文一致")
        print("  2. 是否需要过滤掉SMOOTH/NEG/None报告")
        print("  3. 论文可能只保留了有明确湍流强度的PIREP")

    # ---- 4. 逐月处理 ----
    engine = CATDiagnosticsFull(grid)
    all_matched = []

    months_needed = sorted(pirep_df['_ym'].unique())
    print(f"\n【逐月处理】共需处理 {len(months_needed)} 个月份")

    for ym in months_needed:
        yr, mo = ym.year, ym.month
        print(f"\n{'=' * 50}")
        print(f"处理 {yr}-{mo:02d} ...")

        # 加载ERA5 (当前月 ± 1个月缓冲，处理时间容差边界)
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
        del era5_parts;
        gc.collect()
        print(f"  ERA5: {len(era5_month)} 行")

        # 计算诊断指标
        print(f"  计算CAT诊断指标...")
        era5_diag = compute_month_diagnostics(era5_month, engine)
        del era5_month;
        gc.collect()
        if len(era5_diag) == 0:
            print("  无诊断结果，跳过");
            continue
        print(f"  诊断结果: {len(era5_diag)} 行")

        # 匹配PIREP
        pirep_m = pirep_df[pirep_df['_ym'] == ym]
        if len(pirep_m) == 0:
            continue
        matched = match_month(pirep_m, era5_diag, grid)
        del era5_diag;
        gc.collect()
        if len(matched) > 0:
            print(f"  ✓ 匹配: {len(matched)} 个 (MOG={int(matched['MOG_LABEL'].sum())})")
            all_matched.append(matched)
        else:
            print(f"  × 未匹配")

    # ---- 5. 合并 ----
    print(f"\n{'=' * 60}")
    if not all_matched:
        print("无匹配结果！");
        return
    matched_df = pd.concat(all_matched, ignore_index=True)
    del all_matched;
    gc.collect()
    n_mog = int(matched_df['MOG_LABEL'].sum())
    print(f"总匹配: {len(matched_df)}, MOG={n_mog} ({100 * matched_df['MOG_LABEL'].mean():.1f}%)")
    if 'MATCH_DIST_KM' in matched_df.columns:
        print(f"平均匹配距离: {matched_df['MATCH_DIST_KM'].mean():.2f} km")

    def get_season(month):
        if month in [12, 1, 2]:
            return 'DJF'
        elif month in [3, 4, 5]:
            return 'MAM'
        elif month in [6, 7, 8]:
            return 'JJA'
        else:
            return 'SON'

    matched_df['MONTH'] = pd.to_datetime(matched_df['TIME']).dt.month
    matched_df['SEASON'] = matched_df['MONTH'].map(get_season)
    print(f"\n季节分布:")
    for s in ['DJF', 'MAM', 'JJA', 'SON']:
        n_s = (matched_df['SEASON'] == s).sum()
        mog_s = matched_df.loc[matched_df['SEASON'] == s, 'MOG_LABEL'].mean()
        print(f"  {s}: {n_s:>6} ({100 * n_s / len(matched_df):5.1f}%), MOG={mog_s:.1%}")

    # ---- 6. 特征准备 ----
    feature_cols = ['Ri', 'EDR', 'Ellrod1', 'VOSQ', 'UBF', 'VWS', 'TEMPG', 'Brown2']
    clean = matched_df.dropna(subset=feature_cols).copy()
    print(f"\n清理NaN后: {len(clean)} 个样本")

    X = clean[feature_cols].values
    y = clean['MOG_LABEL'].values
    # Z-score标准化
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    # ---- 7. 训练评估 ----
    print(f"\n{'=' * 60}")
    print("【模型训练与评估】")

    print(f"\n{'=' * 60}")
    print("【分季节训练 (W-KNN)】")
    seasonal_results = train_and_evaluate_seasonal(
        clean, feature_cols, OUTPUT_DIR, n_neighbors=27  # 先用27, 后续可用最优K
    )

    results = train_and_evaluate(X, y, feature_cols, clean, OUTPUT_DIR)

    print(f"\n{'=' * 60}")
    print("最终结果 (对比论文Table 5):")
    print(f"{'Model':<10}{'AUC':<10}{'MaxTSS':<10}")
    print("-" * 30)
    for name, s in results.items():
        print(f"{name:<10}{s['auc']:<10.4f}{s['tss']:<10.4f}")
    print(f"\n论文基准: W-KNN AUC=0.860, TSS=0.552")

    if seasonal_results:
        print(f"\n{'=' * 60}")
        print("【分季节结果】")
        print(f"{'Season':<8}{'Samples':>10}{'MOG%':>8}{'AUC':>10}{'MaxTSS':>10}")
        print("-" * 50)
        season_names = {'DJF': '冬季', 'MAM': '春季', 'JJA': '夏季', 'SON': '秋季'}
        for s in ['DJF', 'MAM', 'JJA', 'SON']:
            if s in seasonal_results:
                r = seasonal_results[s]
                print(f"{s}({season_names[s]:<4}){r['n']:>10}{r['mog_pct']:>7.1%}"
                      f"{r['auc']:>10.4f}{r['tss']:>10.4f}")
        print("-" * 50)
        # 论文分季节基准 (Fig.7)
        print("论文基准: DJF=0.87, MAM=0.85, JJA=0.88, SON=0.88")

    print(f"所有结果已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
