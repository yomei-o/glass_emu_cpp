// Glass OS — グラスに水を注ぐシミュレータ (MLS-MPM + レイマーチしたガラス)  (C++ / WASM)
//
// umi_emu_cpp (= webgpu-ocean を GPU 無しで写経したもの) の続き。
// 変えたのは3つだけで、あとは全部そのまま持ってきている。
//
//   1) 容れ物が箱ではなく **回転体**。プロファイル r = Ro(y) の樽型タンブラー。
//      格子の壁も粒子のバネも、軸対称の法線 (nx, -R'(y), nz) で押し返す。
//   2) 水を **上から注ぐ**。エミッタが毎サブステップだけ粒子を足す。
//      ゆっくり回る揺れを与えると、自由落下で引き伸ばされて写真の「捻れた縄」になる。
//   3) **ガラス自体を描く**。粒子の画面空間レンダリングだけだと、水は写っても
//      容れ物が写らない。ガラスは SDF（回転体のシェル＋角丸の台座）にして
//      1画素ずつレイマーチし、界面ごとに Snell で曲げて Fresnel で混ぜる。
//      ★カメラが止まっている間はガラスも背景も動かないので **1回だけ焼いて使い回す**。
//        毎フレーム掛かるのは流体（粒子）と最後の合成だけ。
//
// 描画の骨格は本家 webgpu-ocean のまま（matsuoka-601 の解説記事の5段）:
//   深度を撒く → 双方向フィルタ → 深度から法線 → 厚み(加算) → Fresnel(Schlick F0=0.02)
//   ＋ Beer-Lambert ＋ Blinn-Phong。
//   違うのは「屈折の先」が平らな灰 0.8 ではなく、**焼いたガラス越しの実際の背景**なこと。
//
// 参考:
//   Hu et al. "A Moving Least Squares Material Point Method ..." (SIGGRAPH 2018)
//   NVIDIA "Screen Space Fluid Rendering for Games" (GDC 2010)
//   matsuoka-601 / webgpu-ocean, https://zenn.dev/sparkle/articles/217cc2bb44fd9e
#define OLIVEC_IMPLEMENTATION
#include "olive.c"
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define KEEP EMSCRIPTEN_KEEPALIVE
#else
#define KEEP
#endif

// ---------------------------------------------------------------- 画面
// 写真が 16:9 なので合わせる。
static const int FW = 960, FH = 540;

static inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }
static inline uint32_t rgb(int r, int g, int b) {
    return 0xFF000000u | ((uint32_t)b << 16) | ((uint32_t)g << 8) | (uint32_t)r;
}
static inline int cl255(float v) { int i = (int)(v + 0.5f); return i < 0 ? 0 : (i > 255 ? 255 : i); }

// 色を 1 画素 4 バイトに詰める。scale は「この値で割って 0..1 にする」。
// ガラスの G バッファは全画面ぶん持つので、float3 のままだと 3 倍重い。
// 最後に必ずグレインを足すので、8bit の段差は見えない。
static inline uint32_t packc(float r, float g, float b, float scale) {
    float s = 255.0f / scale;
    return (uint32_t)cl255(clampf(r * s, 0, 255)) | ((uint32_t)cl255(clampf(g * s, 0, 255)) << 8)
         | ((uint32_t)cl255(clampf(b * s, 0, 255)) << 16);
}
static inline void unpackc(uint32_t c, float& r, float& g, float& b, float scale) {
    const float s = scale / 255.0f;
    r = (c & 255) * s; g = ((c >> 8) & 255) * s; b = ((c >> 16) & 255) * s;
}
static const float ADD_SCALE = 2.0f;    // 反射・鏡面は 1 を超えるので 0..2 で詰める
// ★ガラス越しの背景も 1 を超える。発光の芯は 1.12〜1.40 あるので、
//   0..1 で詰めると **芯が真っ白に潰れて色の比が消える**。
//   写真のガラス内部は (200,230,254) と青いのに、こちらが (221,222,228) と
//   灰白色（＝「アクエリアス」）だったのはこれが原因だった。0..2 で持つ。
static const float BACK_SCALE = 2.0f;

// ---------------------------------------------------------------- 乱数
static uint32_t rng = 88675123u;
static inline float rnd() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng & 0xFFFFFF) / (float)0x1000000; }

// ================================================================ グラスの形
// ★単位は umi と同じ「格子1マス = 1」。dx = 1。位置も速度も半径も全部マス数。
//
// 写真の実測（768x432 の中で）: 外幅 224px / 高さ 362px → h/w = 1.62。
// 胴が一番太く、口と底はすこし絞れている。口の肉厚 ≈ 6px（= 外半径の 5.4%）。
// 底は 45px ぶんが中実（= 高さの 12.4%）。それを次の式にした。
//
//   Ro(u) = Rmax·(1 − 0.44·s² − 0.62·s⁴),  s = u − 0.52,  u = (y−Y0)/H
//        u=0 → 0.836   u=0.52 → 1.000   u=1 → 0.866      （写真 0.821 / 1.000 / 0.871）
//   w(u)  = Wtop·(1 + 1.35·(1−u)³)        口で薄く、底に向かって厚く
//
// ガラスの立体は「中面 r = Rm(y) を半径 w(y)/2 で太らせたシェル」＋「角丸の台座」。
// ★シェルをカプセルとして作ると **縁が勝手にトーラスに丸まる**。写真でいちばん目立つ
//   「口のふちの明るい線」はこれで出る。平らに切ると出ない。
static float G_RMAX = 11.0f;     // 最大外半径
static float G_H    = 36.3f;     // 高さ（テーブル面から口まで）
static float G_Y0   = 2.0f;      // テーブル面の高さ（格子の下端に壁の帯を残すため 0 ではない）
static float G_WTOP = 0.6f;      // 口の肉厚
static float G_FLOOR= 4.9f;      // 中実の台座の厚み（キャビティの床の高さ = G_Y0 + G_FLOOR）
static float G_CX   = 13.5f, G_CZ = 13.5f;   // 軸の水平位置
static float G_YS0, G_YS1;       // シェルの中心線の下端・上端
static float PUNT_R, PUNT_CY;    // パント（底の窪み）＝彫り抜く球
static float G_INVH = 1.0f / 36.3f;

static inline float prof_Ro(float y) {
    float u = (y - G_Y0) * G_INVH;
    u = u < 0 ? 0 : (u > 1 ? 1 : u);
    float s = u - 0.52f, s2 = s * s;
    return G_RMAX * (1.0f - 0.44f * s2 - 0.62f * s2 * s2);
}
static inline float prof_dRo(float y) {
    float u = (y - G_Y0) * G_INVH;
    if (u < 0.0f || u > 1.0f) return 0.0f;
    float s = u - 0.52f;
    return G_RMAX * (-0.88f * s - 2.48f * s * s * s) * G_INVH;
}
static inline float prof_w(float y) {
    float u = (y - G_Y0) * G_INVH;
    u = u < 0 ? 0 : (u > 1 ? 1 : u);
    float t = 1.0f - u;
    return G_WTOP * (1.0f + 1.35f * t * t * t);
}
static inline float prof_dw(float y) {
    float u = (y - G_Y0) * G_INVH;
    if (u < 0.0f || u > 1.0f) return 0.0f;
    float t = 1.0f - u;
    return G_WTOP * (-4.05f * t * t) * G_INVH;
}
static inline float prof_Rm(float y) { return prof_Ro(y) - 0.5f * prof_w(y); }         // 中面
static inline float prof_Ri(float y) { return prof_Ro(y) - prof_w(y); }                // 内面
static inline float prof_dRm(float y) { return prof_dRo(y) - 0.5f * prof_dw(y); }
static inline float prof_dRi(float y) { return prof_dRo(y) - prof_dw(y); }

static inline float g_rimY()   { return G_Y0 + G_H; }
static inline float g_floorY() { return G_Y0 + G_FLOOR; }

// ガラス本体の符号付き距離。
// シェル = 中面カプセル、台座 = (r,y) 平面の角丸長方形を回したもの。滑らかに合体させる。
static inline float sd_glass(float x, float y, float z) {
    float dx = x - G_CX, dz = z - G_CZ;
    float r = sqrtf(dx * dx + dz * dz);
    float ds;
    if (y < G_YS0) {                                  // 下の端（台座の中に埋まる）
        float a = r - prof_Rm(G_YS0), b = y - G_YS0;
        ds = sqrtf(a * a + b * b) - 0.5f * prof_w(G_YS0);
    } else if (y > G_YS1) {                           // 口のふち（= トーラス）
        float a = r - prof_Rm(G_YS1), b = y - G_YS1;
        ds = sqrtf(a * a + b * b) - 0.5f * prof_w(G_YS1);
    } else {                                          // 側面。傾きぶん距離を補正する
        float g = prof_dRm(y);
        ds = fabsf(r - prof_Rm(y)) / sqrtf(1.0f + g * g) - 0.5f * prof_w(y);
    }
    const float rc = 0.06f * G_RMAX;                  // 台座の角丸
    float hb = 0.5f * G_FLOOR, cyb = G_Y0 + hb;
    float qx = r - (prof_Ro(y) - rc);
    float qy = fabsf(y - cyb) - (hb - rc);
    float mx = qx > 0 ? qx : 0, my = qy > 0 ? qy : 0;
    float db = sqrtf(mx * mx + my * my) + fminf(fmaxf(qx, qy), 0.0f) - rc;
    // ★パント（底の窪み）。ここが無いと台座がただの透明な円盤になって、
    //   逆光がまっすぐ抜けて **底が明るく光ってしまう**。写真の底は逆で、
    //   中央が暗く (43,50,78)、下の縁だけが明るい (133,147,156)。
    //   窪みがあると中央を通る光は2回大きく曲げられて、暗い台のほうへ逃げる。
    //   グラスが接地しているのも縁だけ。実物どおり球の一部を彫り抜く。
    {
        float ay = y - PUNT_CY;
        float dsph = sqrtf(r * r + ay * ay) - PUNT_R;   // 負 = 窪みの中
        const float k2 = 0.045f * G_RMAX;
        float h2 = k2 - fabsf(db + dsph); h2 = h2 > 0 ? h2 / k2 : 0;
        db = fmaxf(db, -dsph) + h2 * h2 * k2 * 0.25f;
    }
    const float k = 0.12f * G_RMAX;                   // 側面と台座のつなぎ目の丸み
    float h = k - fabsf(ds - db); h = h > 0 ? h / k : 0;
    return fminf(ds, db) - h * h * k * 0.25f;
}
static inline void sd_normal(float x, float y, float z, float& nx, float& ny, float& nz) {
    const float e = 0.003f * G_RMAX;
    nx = sd_glass(x + e, y, z) - sd_glass(x - e, y, z);
    ny = sd_glass(x, y + e, z) - sd_glass(x, y - e, z);
    nz = sd_glass(x, y, z + e) - sd_glass(x, y, z - e);
    float l = sqrtf(nx * nx + ny * ny + nz * nz);
    if (l < 1e-12f) { nx = 0; ny = 1; nz = 0; } else { nx /= l; ny /= l; nz /= l; }
}
// キャビティ（中の空洞）の中か
static inline bool cav_inside(float x, float y, float z) {
    if (y <= g_floorY() || y >= g_rimY()) return false;
    float dx = x - G_CX, dz = z - G_CZ;
    return dx * dx + dz * dz < prof_Ri(y) * prof_Ri(y);
}

// ================================================================ 実測の物理定数
// ★ここが「海のスケール」から「コップのスケール」に直した肝。
//   本家 webgpu-ocean の定数は **無次元のゲーム流体** で、海なら合う。
//   180cc のコップに持ってくると、粘性・表面張力・泡の閾値・壁のバネ・
//   ガラスの吸収まで、ぜんぶ桁がずれる。実際、棚卸ししたら
//     動粘性     10.6 倍（＝水ではなく薄い油）
//     泡の減衰   半減期 182ms（速すぎ）
//     ガラス吸収 「1マスあたり」で持っていた（＝解像度を上げると濃くなる）
//     厚み→光路長 手で 8 と置いていた（正しくは 6.21。式から出る）
//   だった。なので **実測値を持っておいて、毎回 1マス/1tu から換算する。**
static const float WATER_NU    = 1.004e-6f;   // 動粘度 [m²/s] 20℃
static const float WATER_SIGMA = 0.0728f;     // 表面張力 [N/m] 20℃
static const float WATER_RHO   = 998.2f;      // 密度 [kg/m³]
static const float G_MS2       = 9.80665f;    // 重力 [m/s²]
static const float FOAM_SHEAR  = 120.0f;      // 泡が立ち始めるひずみ速度 [1/s]
static const float FOAM_TAU    = 0.35f;       // 泡が消える時定数 [s]
static const float WALL_K      = 5.5f;        // 壁のバネ：1マス食い込むと重力の何倍で戻すか
static const float REAP_V      = 0.42f;       // 台の上でこれ以下になった雫は片付ける [m/s]
static const float VEL_CAP     = 5.0f;        // 速度の上限 [m/s]（数値の暴走止め。物理の最大は 1.6 程度）
static const float SLOSH_HZ    = 4.0f;        // スロッシング1次モード（58mm 径・水位 50mm）
static const float GLASS_ABS_MM[3] = { 0.00170f, 0.00062f, 0.00136f };  // ガラスの吸収 [1/mm]

// 物理スケール（実体は下の「物理スケール」節。表面張力より前で使うのでここに置く）
static float GLASS_CC    = 180.0f;    // グラスの容量。ここが物差しの原点
static float MM_PER_CELL = 1.766f;    // 1マスの長さ
static float MS_PER_TU   = 7.35f;     // 1時間単位
// 実測値から毎回引き直す量
static float foamShear = 0.9f;        // せん断の閾値 [1/tu]
static float foamDecay = 0.972f;      // 1サブステップあたりの減衰
static float wallWS    = 0.30f;       // 壁のバネ
static float reapV2    = 3.0f;        // 片付ける速さの二乗 [マス²/tu²]
static float thick2len = 6.21f;       // 厚み → 光路長 [マス]
static float wallFric  = 0.0f;        // 壁での接線速度の減衰（1サブステップあたり）
static float p_wallfric = 1.0f;       // その倍率
static float cDamp = 1.0f;            // APIC の C の減衰（1サブステップ。時定数から引き直す）
static float C_TAU = 0.004f;          // その時定数 [s]（格子で解けない渦を捨てる速さ）
static const float TALPHA = 0.05f;    // 厚みバッファの1粒子あたりの寄与（描画節で使う）
static float p_radius = 0.62f;        // 描画に使う球の半径 [マス]


// ---------------------------------------------------------------- 格子
static int GX = 27, GY = 48, GZ = 27;
static std::vector<float> grid;
static inline int gidx(int i, int j, int k) { return ((k * GY + j) * GX + i) * 4; }

// 壁の LUT。updateGrid は格子行 j ごとに同じ半径を使うので、毎回プロファイルを
// 評価せずに引く。傾き（法線の y 成分）も一緒に持つ。
static std::vector<float> RinJ, RoutJ, RinSlopeJ, RoutSlopeJ;
static void build_wall_lut() {
    RinJ.assign(GY, 1e9f); RoutJ.assign(GY, -1e9f);
    RinSlopeJ.assign(GY, 0.0f); RoutSlopeJ.assign(GY, 0.0f);
    for (int j = 0; j < GY; ++j) {
        float y = j + 0.5f;
        if (y >= g_rimY()) continue;                  // 口より上は壁が無い
        RinJ[j]  = prof_Ri(y);  RinSlopeJ[j]  = prof_dRi(y);
        RoutJ[j] = prof_Ro(y);  RoutSlopeJ[j] = prof_dRo(y);
    }
}

// ---------------------------------------------------------------- 粒子
// umi は 64B ちょうどだったが、泡（気泡を巻き込んだ量）を1つ足した。
// 粒子は順番に舐めるだけなので 4B 増えても帯域が 6% 増えるだけ。
struct Par {
    float x, y, z;
    float vx, vy, vz;
    float C[9];
    float dens;
    float foam;
};
static std::vector<Par> pars;
static float vmax2Cur = 0.0f;    // このステップの最大速度の二乗
static float shearMaxCur = 0.0f; // このステップの最大変形速度 |C|
static float shearMaxLast = 0.0f;
static float vmaxLast = 0.0f;    // 前フレームの最大速度
static int   lastNS = 2;         // 実際に刻んだサブステップ数
static float CFL_ADV = 0.45f;    // 1サブステップで許す移流距離 [マス]
static float CFL_DEF = 0.60f;    // 1サブステップで許す変形量 dt·|C|（補助）
static float velCap2 = 1e9f;     // 速度の上限の二乗 [マス²/tu²]

// ---------------------------------------------------------------- 物性
// ★剛性は本家の 3 でも、一度置いた 20 でもなく 150。
//   180cc のグラスで一番大きく残っていた物理の誤りが **音速** だった。
//     剛性    3 → c = 0.47 m/s  マッハ 3.44  静水圧で 63% 縮む（本家の値）
//     剛性   20 → c = 1.20 m/s  マッハ 1.33  20.7%
//     剛性  150 → c = 3.29 m/s  マッハ 0.49   3.8% ← 採用（移流の CFL と同じ 9 分割で済む）
//     剛性  400 → c = 5.37 m/s  マッハ 0.30   1.5%（15 分割になり 2 倍重い）
//   マッハ 1 を超える水は「圧縮性の気体」であって水ではない。
//   注ぐのをやめても波が収まらなかったのはこれで、音波のエネルギーが
//   スロッシング（4.0 Hz）と近い時間尺度で行き来し続けていた。
//   （音速がグラスを横切るのに 48ms、スロッシングの周期が 252ms しかない）
//
//   ★上げられるようになったのは **サブステップを速度から自動で刻む** ようにしたから。
//     移流の CFL で既に 9 分割しているので、剛性 400（音速の CFL で 15 分割）は
//     ほとんど追加コストにならない。固定 dt のままでは 80 でも発散していた。
//   それでも実物の 1480 m/s には遠い。弱圧縮性で明示時間積分を使う限りの上限。
static float STIFFNESS = 150.0f;
static float REST_DENS = 4.0f;
static float DYN_VISC  = 0.0095f;   // ★実測から毎回引き直す（calc_scale）
static float p_visc    = 1.0f;      // 実測値に対する倍率
static float DT        = 0.20f;
static float GRAV      = 0.3f;
static int   SUBSTEP   = 2;
static const float SPACING = 0.65f;

// レベル = グラスの大きさ（＝解像度）。満杯の粒子数は π·Ri²·(H−床) ·4 で決まる。
// レベル = グラスの外半径（マス）。格子は全部これに比例する。
// ★「細かさ」はこれで決まる。注ぐ水の縄は半径 0.105·Rmax なので、
//   lv2 だと直径 2.8 マスしかない。糸や雫を出すには 5〜7 マス要る（= lv5〜6）。
static const float LV_RMAX[7] = { 8.5f, 11.0f, 13.5f, 16.5f, 21.0f, 27.0f, 34.0f };
static int p_level = 3;
static int maxN = 60000;

// ================================================================ 粒子の並べ替え（umi のまま）
static std::vector<Par> parsTmp;
static std::vector<int> cellCount;
static void sort_particles() {
    const size_t N = pars.size();
    if (!N) return;
    const int NC = GX * GY * GZ;
    cellCount.assign(NC + 1, 0);
    auto cellOf = [&](const Par& q) {
        int i = (int)q.x, j = (int)q.y, k = (int)q.z;
        i = i < 0 ? 0 : (i >= GX ? GX - 1 : i);
        j = j < 0 ? 0 : (j >= GY ? GY - 1 : j);
        k = k < 0 ? 0 : (k >= GZ ? GZ - 1 : k);
        return (k * GY + j) * GX + i;
    };
    for (size_t p = 0; p < N; ++p) cellCount[cellOf(pars[p]) + 1]++;
    for (int c = 0; c < NC; ++c) cellCount[c + 1] += cellCount[c];
    parsTmp.resize(N);
    for (size_t p = 0; p < N; ++p) parsTmp[cellCount[cellOf(pars[p])]++] = pars[p];
    pars.swap(parsTmp);
}

// ================================================================ MLS-MPM
typedef float v4  __attribute__((vector_size(16)));
typedef float v4u __attribute__((vector_size(16), aligned(4)));
static inline v4 splat(float a) { return (v4){ a, a, a, a }; }

static inline void bspline(float p, int& c, float w[3], float& d) {
    c = (int)floorf(p);
    d = p - (c + 0.5f);
    w[0] = 0.5f * (0.5f - d) * (0.5f - d);
    w[1] = 0.75f - d * d;
    w[2] = 0.5f * (0.5f + d) * (0.5f + d);
}

// ================================================================ スレッド
// ★WASM でも std::thread はそのまま使える。Emscripten が pthread を Web Worker の
//   上に実装しているので、std::thread / std::atomic / std::mutex はソース無改変で動く。
//   条件は SharedArrayBuffer が使えること ＝ ページに COOP/COEP ヘッダが要る。
//   GitHub Pages はヘッダを付けられないので、サービスワーカで自分に付け直す。
//
//   どこを割るかは実測で決めた（1描画コマ・27,449 粒子・18 サブステップ）:
//     G2P        16.1 ms  集めるだけ。粒子ごとに独立 → そのまま割れる
//     P2G2       12.9 ms  撒く。同じ節点に複数が書く  → z 方向の色分けで割る
//     P2G1        4.5 ms  同上
//     updateGrid  2.1 ms  節点ごと                    → そのまま割れる
//
// ★待っているワーカーは **寝かせる**。最初スピンで待たせていたら、直列区間の
//   CPU を奪ってしまい 2 スレッドから先がまったく速くならなかった（35.8→28.8 で頭打ち）。
//   起こすのは条件変数。ただし **呼び出し側（ブラウザのメインスレッド）は眠れない**
//   （Atomics.wait が禁止）ので、そちらは自分のぶんを働いてからスピンで待つ。
static int NTHREAD = 1;
static std::atomic<int>  g_done{0};
static std::atomic<bool> g_quit{false};
static void (*g_fn)(int, int) = nullptr;
static std::vector<std::thread> g_workers;
static std::mutex g_mtx;
static std::condition_variable g_cv;
static int g_genv = 0;

static void par_worker(int tid) {
    // ★世代は **いま** の値から始める。0 から始めると、スレッド数を変えて
    //   作り直したときに新しいワーカーが「まだ見ていない世代」だと勘違いして、
    //   前回のジョブをいきなり実行してしまう（スレッド数を変えると落ちていた）。
    int seen;
    { std::lock_guard<std::mutex> lk(g_mtx); seen = g_genv; }
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(g_mtx);
            g_cv.wait(lk, [&] { return g_genv != seen || g_quit.load(std::memory_order_relaxed); });
            if (g_quit.load(std::memory_order_relaxed)) return;
            seen = g_genv;
        }
        g_fn(tid, NTHREAD);
        g_done.fetch_add(1, std::memory_order_release);
    }
}
static inline void par_run(void (*fn)(int, int)) {
    if (NTHREAD <= 1) { fn(0, 1); return; }
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_fn = fn;
        g_done.store(0, std::memory_order_relaxed);
        ++g_genv;
    }
    g_cv.notify_all();
    fn(0, NTHREAD);
    while (g_done.load(std::memory_order_acquire) < NTHREAD - 1) std::this_thread::yield();
}
static void par_shutdown() {
    if (g_workers.empty()) return;
    { std::lock_guard<std::mutex> lk(g_mtx); g_quit.store(true, std::memory_order_relaxed); ++g_genv; }
    g_cv.notify_all();
    for (auto& t : g_workers) t.join();
    g_workers.clear();
    g_quit.store(false, std::memory_order_relaxed);
}
// ★スレッド数は **起動時に一度だけ** 決める。
//   途中で作り直そうとすると par_shutdown() が join することになるが、
//   Emscripten のメインスレッドからの join はイベントループを止めるので固まる
//   （実際、走らせたら 2 スレッド目で無反応になった）。
//   数を変えたいときはページを読み直す。
static void par_init(int n) {
    if (!g_workers.empty()) return;
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    NTHREAD = n;
    for (int i = 1; i < n; ++i) g_workers.emplace_back(par_worker, i);
}
static inline void par_split(int total, int tid, int nth, int& a, int& b) {
    int q = total / nth, r = total % nth;
    a = tid * q + (tid < r ? tid : r);
    b = a + q + (tid < r ? 1 : 0);
}

// P2G の色分け用。粒子がどの z ブロックに属するかを先に配ってしまう。
// ★毎回 pars[] を舐めて z を読むと、1粒子 68B のキャッシュラインを
//   色の数×スレッド数だけ引くことになる。1バイトの表にしておけば L1 に載る。
static std::vector<uint8_t> pblock;
static int g_color = 0;
static int g_nblk  = 2;
static void pblock_range(int tid, int nth) {
    int pa, pb; par_split((int)pars.size(), tid, nth, pa, pb);
    const float sc = (float)g_nblk / (float)GZ;
    for (int p = pa; p < pb; ++p) {
        int b = (int)(pars[p].z * sc);
        if (b < 0) b = 0; if (b >= g_nblk) b = g_nblk - 1;
        pblock[p] = (uint8_t)b;
    }
}
static void build_pblock() {
    g_nblk = 2 * NTHREAD;
    int minw = GZ / 3;
    if (minw < 2) minw = 2;
    if (g_nblk > minw) g_nblk = minw;
    pblock.resize(pars.size());
    par_run(pblock_range);
}

// ================================================================ 表面張力（CSF）
// ★写真（Blender の物理シミュレーション）にあって、こちらに無かったのがこれ。
//   表面張力が無いと、薄いリボンは伸びる前に **粒に散る**。雫も丸くならない。
//   写真の「ちぎれずに伸びる薄い膜」と「丸い雫」はこの項が作っている。
//
//   Brackbill らの CSF（Continuum Surface Force）をそのまま:
//     色場 c = m / rest,  法線 n = ∇c/|∇c|,  曲率 κ = −∇·n
//     体積あたりの力 f = γ·κ·n·|∇c|      → 加速度 a = f/ρ
//
//   γ は測って決める。表面張力が重力に勝つ長さ（毛細管長）は
//     λ = √(γ/ρg) = √(0.072/(1000·9.81)) = 2.71 mm
//   これをマスに直して λ² · rest · g を γ にすれば、実物と同じ Bond 数になる。
//   lv3（1マス = 1.77mm）なら λ = 1.53 マス、γ = 2.8。
//   ★つまり「1.5 マスより細い構造は表面張力が支配する」。格子で解ける限界と
//     ちょうど同じなので、この項は **解けない細かさを丸めて雫にする** 働きをする。
static std::vector<float> nrmGrid;      // (nx, ny, nz, |∇c|)
static float p_tension = 1.0f;          // 倍率（0 で切れる）
static float gammaSim = 0.0f;

static void calc_tension() {
    // 毛細管長 λ = √(σ/ρg)。実測から出す（20℃ の水で 2.72mm）。
    float lambdaMM = sqrtf(WATER_SIGMA / (WATER_RHO * G_MS2)) * 1000.0f;
    float lambda = lambdaMM / MM_PER_CELL;              // [マス]
    gammaSim = lambda * lambda * REST_DENS * GRAV * p_tension;
}

// P2G1 のあと（質量が確定したあと）に呼ぶ。
static void surface_normals() {
    const int NC = GX * GY * GZ;
    if ((int)nrmGrid.size() != NC * 4) nrmGrid.assign((size_t)NC * 4, 0.0f);
    const float inv = 1.0f / REST_DENS;
    for (int k = 1; k < GZ - 1; ++k)
        for (int j = 1; j < GY - 1; ++j) {
            const float* mrow = &grid[gidx(0, j, k)];
            float* nrow = &nrmGrid[(size_t)((k * GY + j) * GX) * 4];
            for (int i = 1; i < GX - 1; ++i) {
                float gx = (mrow[(i + 1) * 4 + 3] - mrow[(i - 1) * 4 + 3]) * 0.5f * inv;
                float gy = (grid[gidx(i, j + 1, k) + 3] - grid[gidx(i, j - 1, k) + 3]) * 0.5f * inv;
                float gz = (grid[gidx(i, j, k + 1) + 3] - grid[gidx(i, j, k - 1) + 3]) * 0.5f * inv;
                float l = sqrtf(gx * gx + gy * gy + gz * gz);
                float* n = &nrow[i * 4];
                if (l > 1e-4f) { n[0] = gx / l; n[1] = gy / l; n[2] = gz / l; n[3] = l; }
                else { n[0] = n[1] = n[2] = 0.0f; n[3] = 0.0f; }
            }
        }
}

// κ = −∇·n を中心差分で出し、加速度に直す。updateGrid の中から呼ぶ。
static inline float tension_accel(int i, int j, int k, float m, float& ax, float& ay, float& az) {
    if (i < 2 || j < 2 || k < 2 || i > GX - 3 || j > GY - 3 || k > GZ - 3) { ax = ay = az = 0; return 0; }
    const float* n = &nrmGrid[(size_t)((k * GY + j) * GX + i) * 4];
    if (n[3] < 1e-3f) { ax = ay = az = 0; return 0; }
    size_t s1 = 4, s2 = (size_t)GX * 4, s3 = (size_t)GX * GY * 4;
    float div = (n[s1] - n[-(long)s1]) * 0.5f
              + (n[s2 + 1] - n[-(long)s2 + 1]) * 0.5f
              + (n[s3 + 2] - n[-(long)s3 + 2]) * 0.5f;
    float kappa = -div;
    float rho = m > 0.5f ? m : 0.5f;
    float f = gammaSim * kappa * n[3] / rho;
    ax = f * n[0]; ay = f * n[1]; az = f * n[2];
    return f;
}

// 安定にまわせる1サブステップの大きさ。★step_once を直に呼ぶ所（settle）でも使う。
//   ここを通さずに固定 dt で回していたせいで、剛性を 400 に上げた瞬間に
//   初期配置の settle() が発散していた（dt·c = 4.05）。
static float stable_dt(float vmax, float shear) {
    float dt = 0.85f / sqrtf(5.0f * STIFFNESS / REST_DENS);
    if (shear > 1e-3f) { float d = CFL_DEF / shear; if (d < dt) dt = d; }
    if (vmax  > 1e-3f) { float d = CFL_ADV / vmax;  if (d < dt) dt = d; }
    if (gammaSim > 0.0f) { float d = sqrtf(REST_DENS / (6.2831853f * gammaSim)); if (d < dt) dt = d; }
    return dt;
}

static void p2g1_color(int tid, int nth) {
    (void)nth;
    const size_t N = pars.size();
    // ---- P2G 1: 質量と運動量（APIC）----
    const int blk = 2 * tid + g_color;
    if (blk >= g_nblk) return;
    for (size_t p = 0; p < N; ++p) {
        if (pblock[p] != blk) continue;
        Par& q = pars[p];
        int ci, cj, ck; float wx[3], wy[3], wz[3], dx_, dy_, dz_;
        bspline(q.x, ci, wx, dx_); bspline(q.y, cj, wy, dy_); bspline(q.z, ck, wz, dz_);
        if (ci < 1 || cj < 1 || ck < 1 || ci > GX - 2 || cj > GY - 2 || ck > GZ - 2) continue;
        const float* C = q.C;
        const v4 vp = (v4){ q.vx, q.vy, q.vz, 1.0f };
        const v4 cx = (v4){ C[0], C[3], C[6], 0.0f };
        const v4 cy = (v4){ C[1], C[4], C[7], 0.0f };
        const v4 cz = (v4){ C[2], C[5], C[8], 0.0f };
        v4 cxd[3];
        for (int gx = 0; gx < 3; ++gx) cxd[gx] = cx * splat((float)(gx - 1) - dx_);
        for (int gz = 0; gz < 3; ++gz) {
            v4 acc_z = cz * splat((float)(gz - 1) - dz_);
            for (int gy = 0; gy < 3; ++gy) {
                v4 base = vp + acc_z + cy * splat((float)(gy - 1) - dy_);
                float wyz = wy[gy] * wz[gz];
                v4u* g = (v4u*)&grid[gidx(ci - 1, cj - 1 + gy, ck - 1 + gz)];
                g[0] = (v4)g[0] + splat(wx[0] * wyz) * (base + cxd[0]);
                g[1] = (v4)g[1] + splat(wx[1] * wyz) * (base + cxd[1]);
                g[2] = (v4)g[2] + splat(wx[2] * wyz) * (base + cxd[2]);
            }
        }
    }

}

static void p2g2_color(int tid, int nth) {
    (void)nth;
    const size_t N = pars.size();
    // ---- P2G 2: 密度 → Tait（負圧は捨てる）→ 応力 ----
    const int blk = 2 * tid + g_color;
    if (blk >= g_nblk) return;
    for (size_t p = 0; p < N; ++p) {
        if (pblock[p] != blk) continue;
        Par& q = pars[p];
        int ci, cj, ck; float wx[3], wy[3], wz[3], dx_, dy_, dz_;
        bspline(q.x, ci, wx, dx_); bspline(q.y, cj, wy, dy_); bspline(q.z, ck, wz, dz_);
        if (ci < 1 || cj < 1 || ck < 1 || ci > GX - 2 || cj > GY - 2 || ck > GZ - 2) continue;

        float dens = 0.0f;
        for (int gz = 0; gz < 3; ++gz)
            for (int gy = 0; gy < 3; ++gy) {
                float wyz = wy[gy] * wz[gz];
                const float* g = &grid[gidx(ci - 1, cj - 1 + gy, ck - 1 + gz)];
                dens += wyz * (wx[0] * g[3] + wx[1] * g[7] + wx[2] * g[11]);
            }
        q.dens = dens;
        if (dens <= 1e-6f) continue;

        float volume = 1.0f / dens;
        float r = dens / REST_DENS, r2 = r * r;
        float press = STIFFNESS * (r2 * r2 * r - 1.0f);
        if (press < 0.0f) press = 0.0f;

        const float* C = q.C;
        float s00 = -press + DYN_VISC * (C[0] + C[0]);
        float s11 = -press + DYN_VISC * (C[4] + C[4]);
        float s22 = -press + DYN_VISC * (C[8] + C[8]);
        float s01 = DYN_VISC * (C[1] + C[3]);
        float s02 = DYN_VISC * (C[2] + C[6]);
        float s12 = DYN_VISC * (C[5] + C[7]);

        float f = -volume * 4.0f * DT;
        const v4 tx = (v4){ f * s00, f * s01, f * s02, 0.0f };
        const v4 ty = (v4){ f * s01, f * s11, f * s12, 0.0f };
        const v4 tz = (v4){ f * s02, f * s12, f * s22, 0.0f };
        v4 txd[3];
        for (int gx = 0; gx < 3; ++gx) txd[gx] = tx * splat((float)(gx - 1) - dx_);
        for (int gz = 0; gz < 3; ++gz) {
            v4 acc_z = tz * splat((float)(gz - 1) - dz_);
            for (int gy = 0; gy < 3; ++gy) {
                v4 base = acc_z + ty * splat((float)(gy - 1) - dy_);
                float wyz = wy[gy] * wz[gz];
                v4u* g = (v4u*)&grid[gidx(ci - 1, cj - 1 + gy, ck - 1 + gz)];
                g[0] = (v4)g[0] + splat(wx[0] * wyz) * (base + txd[0]);
                g[1] = (v4)g[1] + splat(wx[1] * wyz) * (base + txd[1]);
                g[2] = (v4)g[2] + splat(wx[2] * wyz) * (base + txd[2]);
            }
        }
    }

}

static void update_grid_range(int tid, int nth) {
    // ---- updateGrid: v /= m、重力、そして **回転体の壁** ----
    // ★umi は箱だったので「i が端なら vx = 0」で済んだ。グラスは軸対称なので、
    //   壁の外向き法線 n = normalize(nx, −R'(y), nz) を作って、そこへ向かう成分だけ落とす。
    //   落とすのは「向かう向き」だけ（分離は許す）。全部落とすと水がガラスに貼り付く。
    const float gdt = GRAV * DT;
    const float rimY = g_rimY(), floorY = g_floorY();
    const float RinFloor = prof_Ri(floorY + 0.01f);
    int ka, kb; par_split(GZ, tid, nth, ka, kb);
    for (int k = ka; k < kb; ++k) {
        float zc = k + 0.5f - G_CZ;
        for (int j = 0; j < GY; ++j) {
            float yc = j + 0.5f;
            float Ri = RinJ[j], Ro = RoutJ[j];
            float Rmid = (Ri < 1e8f) ? 0.5f * (Ri + Ro) : -1.0f;
            // ★帯は **半マス** だけ。ここを ±1.6 マスにしていたら、水が床からも
            //   側壁からも 1.6 マス浮いて、グラスの内側に隙間ができていた
            //   （水位の判定が 0% のままだったのもこれが原因）。
            //   二次Bスプラインなら、粒子が触るのは自分のセルの ±1 節点。
            //   壁の外側の節点を1層だけ止めれば貫通しない。
            float lo = (Ri < 1e8f) ? (Ri - 0.5f) : 1e9f;
            float hi = (Ri < 1e8f) ? (Ro + 0.5f) : -1e9f;
            float lo2 = lo > 0 ? lo * lo : 0.0f, hi2 = hi > 0 ? hi * hi : 0.0f;
            bool nearFloor = (yc < floorY);
            bool botBand = (j < 2);
            bool topBand = (j > GY - 3);
            float* g = &grid[gidx(0, j, k)];
            for (int i = 0; i < GX; ++i, g += 4) {
                float m = g[3];
                if (m <= 0.0f) { g[0] = g[1] = g[2] = 0.0f; continue; }
                float inv = 1.0f / m;
                float vx = g[0] * inv, vy = g[1] * inv - gdt, vz = g[2] * inv;

                // 表面張力。1ステップで動かせる量に上限を付ける（CSF は低解像度だと暴れる）
                if (gammaSim > 0.0f) {
                    float ax, ay, az;
                    tension_accel(i, j, k, m, ax, ay, az);
                    float dvx = ax * DT, dvy = ay * DT, dvz = az * DT;
                    float l2 = dvx * dvx + dvy * dvy + dvz * dvz;
                    const float LIM = 0.30f;
                    if (l2 > LIM * LIM) { float s2 = LIM / sqrtf(l2); dvx *= s2; dvy *= s2; dvz *= s2; }
                    vx += dvx; vy += dvy; vz += dvz;
                }

                // 格子の外周（安全網。ここを抜けると配列外になる）
                if (i < 2 || i > GX - 3) vx = 0.0f;
                if (k < 2 || k > GZ - 3) vz = 0.0f;
                if (botBand && vy < 0.0f) vy = 0.0f;      // テーブル
                if (topBand && vy > 0.0f) vy = 0.0f;

                if (Rmid > 0.0f) {
                    float xc = i + 0.5f - G_CX;
                    float rr = xc * xc + zc * zc;
                    if (rr > lo2 && rr < hi2) {
                        float r = sqrtf(rr);
                        if (r > 1e-5f) {
                            float ux = xc / r, uz = zc / r;
                            float nx, ny, nz;
                            if (r < Rmid) { nx =  ux; ny = -RinSlopeJ[j];  nz =  uz; }   // 内壁 → 壁は外側
                            else          { nx = -ux; ny =  RoutSlopeJ[j]; nz = -uz; }   // 外壁 → 壁は内側
                            float nl = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
                            nx *= nl; ny *= nl; nz *= nl;
                            float d = vx * nx + vy * ny + vz * nz;
                            if (d > 0.0f) { vx -= d * nx; vy -= d * ny; vz -= d * nz; }
                            // 接線方向にも摩擦（解けない境界層のかわり）
                            if (wallFric > 0.0f) {
                                float dn = vx * nx + vy * ny + vz * nz;
                                float tx = vx - dn * nx, ty = vy - dn * ny, tz = vz - dn * nz;
                                vx -= wallFric * tx; vy -= wallFric * ty; vz -= wallFric * tz;
                            }
                        }
                    }
                    // キャビティの床
                    if (nearFloor && rr < RinFloor * RinFloor) {
                        if (vy < 0.0f) vy = 0.0f;
                        if (wallFric > 0.0f) { vx -= wallFric * vx; vz -= wallFric * vz; }
                    }
                }
                g[0] = vx; g[1] = vy; g[2] = vz;
            }
        }
    }

}

// G2P は集めるだけなので粒子ごとに完全に独立。★MPM の 45% がここ。
//   共有は vmax と |C|max の最大値だけなので、スレッドごとに持って後で畳む。
static float g_vmax2[16], g_shear[16];
static void g2p_range(int tid, int nth) {
    // ---- G2P: 速度と C を集め直し、位置を進め、壁のバネ ----
    const size_t N = pars.size();
    const float rimY = g_rimY(), floorY = g_floorY();
    const float ws = wallWS, kk = 3.0f;
    float vmax2Loc = 0.0f, shearLoc = 0.0f;
    int pa, pb; par_split((int)N, tid, nth, pa, pb);
    for (size_t p = (size_t)pa; p < (size_t)pb; ++p) {
        Par& q = pars[p];
        int ci, cj, ck; float wx[3], wy[3], wz[3], dx_, dy_, dz_;
        bspline(q.x, ci, wx, dx_); bspline(q.y, cj, wy, dy_); bspline(q.z, ck, wz, dz_);
        if (ci < 1 || cj < 1 || ck < 1 || ci > GX - 2 || cj > GY - 2 || ck > GZ - 2) continue;

        v4 vs = splat(0.0f), bx = splat(0.0f), by = splat(0.0f), bz = splat(0.0f);
        v4 dxs[3];
        for (int gx = 0; gx < 3; ++gx) dxs[gx] = splat((float)(gx - 1) - dx_);
        for (int gz = 0; gz < 3; ++gz) {
            v4 dzs = splat((float)(gz - 1) - dz_);
            for (int gy = 0; gy < 3; ++gy) {
                v4 dys = splat((float)(gy - 1) - dy_);
                float wyz = wy[gy] * wz[gz];
                const v4u* g = (const v4u*)&grid[gidx(ci - 1, cj - 1 + gy, ck - 1 + gz)];
                for (int gx = 0; gx < 3; ++gx) {
                    v4 vw = splat(wx[gx] * wyz) * (v4)g[gx];
                    vs += vw;
                    bx += vw * dxs[gx]; by += vw * dys; bz += vw * dzs;
                }
            }
        }
        q.vx = vs[0]; q.vy = vs[1]; q.vz = vs[2];
        q.C[0] = 4 * bx[0]; q.C[1] = 4 * by[0]; q.C[2] = 4 * bz[0];
        q.C[3] = 4 * bx[1]; q.C[4] = 4 * by[1]; q.C[5] = 4 * bz[1];
        q.C[6] = 4 * bx[2]; q.C[7] = 4 * by[2]; q.C[8] = 4 * bz[2];
        // ★APIC の C を少し減らす。格子で解けない渦（＝粒子ノイズ）を捨てる。
        //   これが無いと、静止状態から置いた水が勝手に 26cm/s まで動き出す。
        if (cDamp < 1.0f) for (int i = 0; i < 9; ++i) q.C[i] *= cDamp;

        // ★どちら側の壁で押し返すかは **動かす前の位置** で決める。
        //   中の水は内側へ、こぼれた雫は外側へ。中面 Rm を境にする。
        float ox = q.x - G_CX, oz = q.z - G_CZ;
        float r0 = sqrtf(ox * ox + oz * oz);
        float yq = q.y < rimY ? q.y : rimY;
        bool inside = (r0 < prof_Rm(yq));

        q.x += DT * q.vx; q.y += DT * q.vy; q.z += DT * q.vz;
        q.x = clampf(q.x, 1.0f, GX - 2.0f);
        q.y = clampf(q.y, 1.0f, GY - 2.0f);
        q.z = clampf(q.z, 1.0f, GZ - 2.0f);

        // 壁のバネ。umi と同じく **次の位置を予測して** 押し返す。
        float xn = q.x + q.vx * DT * kk, yn = q.y + q.vy * DT * kk, zn = q.z + q.vz * DT * kk;
        float ax = xn - G_CX, az = zn - G_CZ;
        float rn = sqrtf(ax * ax + az * az);
        float ux = rn > 1e-5f ? ax / rn : 0.0f, uz = rn > 1e-5f ? az / rn : 0.0f;
        if (inside) {
            if (yn < rimY) {
                float lim = prof_Ri(yn < g_floorY() ? g_floorY() : yn) - 0.55f;
                if (rn > lim) { float a = ws * (lim - rn); q.vx += a * ux; q.vz += a * uz; }
            }
            if (yn < floorY + 0.55f) q.vy += ws * (floorY + 0.55f - yn);
            // 位置のハードクランプ（すり抜け止め）
            if (q.y < floorY + 0.30f) q.y = floorY + 0.30f;
            if (q.y < rimY) {
                float lim = prof_Ri(q.y) - 0.30f;
                float bx2 = q.x - G_CX, bz2 = q.z - G_CZ;
                float rr = sqrtf(bx2 * bx2 + bz2 * bz2);
                if (rr > lim && rr > 1e-5f) { float s = lim / rr; q.x = G_CX + bx2 * s; q.z = G_CZ + bz2 * s; }
            }
        } else {
            if (yn < rimY) {
                float lim = prof_Ro(yn) + 0.55f;
                if (rn < lim) { float a = ws * (lim - rn); q.vx += a * ux; q.vz += a * uz; }
            }
            if (yn < G_Y0 + 0.55f) q.vy += ws * (G_Y0 + 0.55f - yn);
            if (q.y < G_Y0 + 0.30f) q.y = G_Y0 + 0.30f;
            if (q.y < rimY) {
                float lim = prof_Ro(q.y) + 0.30f;
                float bx2 = q.x - G_CX, bz2 = q.z - G_CZ;
                float rr = sqrtf(bx2 * bx2 + bz2 * bz2);
                if (rr < lim) { float s = lim / (rr > 1e-5f ? rr : 1e-5f); q.x = G_CX + bx2 * s; q.z = G_CZ + bz2 * s; }
            }
        }

        // ★速度に物理的な上限を置く。これが無いと「速い → 1ステップで飛ぶ →
        //   密度が跳ねる → 圧力が跳ねる → もっと速い」の輪が回って発散する。
        //   この場面で実際に出る最大は自由落下ぶんの 1.6 m/s 程度なので、
        //   5 m/s に切っても本物の運動には一切触らない。数値の暴走だけを断つ。
        { float sp2 = q.vx * q.vx + q.vy * q.vy + q.vz * q.vz;
          if (sp2 > velCap2) {
              float sc = sqrtf(velCap2 / sp2);
              q.vx *= sc; q.vy *= sc; q.vz *= sc; sp2 = velCap2;
          }
          if (sp2 > vmax2Loc) vmax2Loc = sp2; }

        // ---- 泡 ----
        // 気泡を巻き込んだ水は白く散乱する。生まれるのは一瞬、消えるのはゆっくり。
        //
        // ★判定に「速さ」を使うと **落下中の水流まで真っ白になる**。落ちているだけの水は
        //   泡立たない。速いかどうかではなく、**まわりとちぎれているか** が効く。
        //   APIC の C（速度勾配）がそのまま使える。自由落下では C ≈ 0、
        //   着水して潰れる所では C が跳ね上がる。密度の薄さと掛け合わせる。
        float shear = 0.0f;
        for (int i = 0; i < 9; ++i) shear += q.C[i] * q.C[i];
        shear = sqrtf(shear);
        if (shear > shearLoc) shearLoc = shear;
        float gen = clampf((2.90f - q.dens) * (1.0f / 1.90f), 0, 1)
                  * clampf((shear - foamShear) / (2.4f * foamShear), 0, 1);
        q.foam *= foamDecay;
        if (gen > q.foam) q.foam = gen;
    }
    g_vmax2[tid] = vmax2Loc; g_shear[tid] = shearLoc;
}

static void step_once() {
    const size_t N = pars.size();
    std::fill(grid.begin(), grid.end(), 0.0f);

    // ---- P2G は「撒く」ので同じ節点に複数の粒子が書く。z 方向を 2·スレッド数の
    //      ブロックに切り、偶数ブロック → 奇数ブロックの2回に分けて撒く。
    //      隣り合う偶数ブロックの間には必ず奇数ブロックが挟まるので、
    //      同時に走るブロック同士は書く節点が重ならない。
    build_pblock();
    g_color = 0; par_run(p2g1_color);
    g_color = 1; par_run(p2g1_color);

    // ---- 表面張力の法線（質量が確定したここで作る）----
    if (gammaSim > 0.0f) surface_normals();

    g_color = 0; par_run(p2g2_color);
    g_color = 1; par_run(p2g2_color);

    par_run(update_grid_range);

    par_run(g2p_range);
    for (int t = 0; t < NTHREAD; ++t) {
        if (g_vmax2[t] > vmax2Cur) vmax2Cur = g_vmax2[t];
        if (g_shear[t] > shearMaxCur) shearMaxCur = g_shear[t];
    }
}

// カメラの向きから決まる水平方向。
static float gRx = 1.0f, gRz = 0.0f;   // 画面の右にあたるワールド水平方向
// ★注ぐ向きは **ワールド固定**。
//   これをカメラ基準にしていたら「視点の向き」のレバーが完全に効かなかった。
//   グラスも台も背景シリンダも回転体なので、シーンで非対称なのは
//   「逆光の向き」と「注ぐ傾き」の2つだけ。その両方をカメラ基準にすると
//   カメラと一緒に回って **どの方位でも同じ絵** になる（実測で平均差 0.001/255）。
//   逆光はカメラ基準のまま（どの向きから見ても逆光にしたいので意図的）、
//   注ぐ向きだけワールドに固定した。これで方位を回すと、水流が
//   「真横から見た最大の傾き」〜「正面から見て垂直」まで変わる。
static const float POUR_AZ = 135.0f * 0.0174532925f;   // 既定のカメラ方位に合わせてある
static float pourDirX = cosf(POUR_AZ), pourDirZ = sinf(POUR_AZ);

// ================================================================ 物理スケール
// ★ここまでの計算は本家 webgpu-ocean の流儀で **全部無次元**（格子1マス = 1、重力 0.3）。
//   海ならそれで困らない。だが「180cc のコップの水がこんなに波立つのか？」は
//   無次元のままでは判定できない。**グラスの容量を決めると全部の単位が決まる。**
//
//     キャビティ体積 [マス³] と 180cc から   1マス = 1.766 mm
//     重力 0.3 マス/tu² = 9806.65 mm/s² から  1tu  = 7.35 ms
//     → グラスは 高さ 96mm・外径 58mm。ふつうのタンブラー。
//
//   この物差しで最初の版を測ったら、注ぎ口が **直径 7.7mm・2.0 m/s・95 cc/s**
//   ＝ 蛇口全開で、180cc を 1.9 秒で入れていた。跳ねて当たり前だった。
//   （ピッチャーからゆっくり注ぐのは 20〜40 cc/s・0.5〜1.0 m/s）
//
//   ★おまけに、こう書くとレベル間の相似則が **自動で** 揃う。
//     手で書いていた T = √(Rmax/13.5) は要らなくなった（速さを m/s で与えれば、
//     マスに直す時に MM_PER_CELL と MS_PER_TU が同じ比を持ち込んでくれる）。
static float cav_volume_to(float y);
static void calc_tension();
static void calc_scale() {
    float volCells = cav_volume_to(g_rimY());
    if (volCells < 1e-3f) return;
    MM_PER_CELL = cbrtf(GLASS_CC * 1000.0f / volCells);         // 1cc = 1000mm³
    MS_PER_TU   = sqrtf(GRAV * MM_PER_CELL / (G_MS2 * 1000.0f)) * 1000.0f;

    // ---- 実測値をマス/tu に落とす ----
    // 動粘度: ν[m²/s] ÷ (1マス²/1tu) → マス²/tu。μ = ν·ρ。
    float convNu = (MM_PER_CELL * 1e-3f) * (MM_PER_CELL * 1e-3f) / (MS_PER_TU * 1e-3f);
    DYN_VISC  = (WATER_NU / convNu) * REST_DENS * p_visc;
    foamShear = FOAM_SHEAR * (MS_PER_TU * 1e-3f);               // [1/s] → [1/tu]
    foamDecay = expf(-(DT * MS_PER_TU * 1e-3f) / FOAM_TAU);     // 1サブステップぶん
    wallWS    = WALL_K * GRAV * DT;                             // a = ws/dt = K·g（1マスあたり）
    { float v = REAP_V * MS_PER_TU / MM_PER_CELL; reapV2 = v * v; }
    { float v = VEL_CAP * MS_PER_TU / MM_PER_CELL; velCap2 = v * v; }
    // 壁の摩擦。★これが無いと波が収まらない。
    //   小さなグラスのスロッシングを止めているのは、ほとんど壁の境界層。
    //   厚みは √(2ν/ω) = 0.28mm で、格子（1.77mm）より薄いので **解けない**。
    //   解けないぶんを、壁のセルで接線速度を減らして代表させる。
    //   壁面せん断応力 τ = ρ√(νω/2)·U から、減衰率 = √(νω/2)/Δx [1/s]。
    {
        float rate = sqrtf(WATER_NU * (6.2831853f * SLOSH_HZ) * 0.5f) / (MM_PER_CELL * 1e-3f);
        wallFric = 1.0f - expf(-rate * p_wallfric * (DT * MS_PER_TU * 1e-3f));
    }
    // 厚み → 光路長。式で出る:  thick = ρ·L·TALPHA·(2/3)π r²  （深度にも解像度にも依らない）
    thick2len = 1.0f / (REST_DENS * TALPHA * (2.0f / 3.0f) * 3.14159265f * p_radius * p_radius);
    calc_tension();
}
static inline float cells_per_tu_from_ms(float v_ms) {          // m/s → マス/tu
    return v_ms * MS_PER_TU / MM_PER_CELL;                      // (mm/ms)·(ms/tu)/(mm/マス)
}
static inline float ms_from_cells_per_tu(float v) { return v * MM_PER_CELL / MS_PER_TU; }

// ================================================================ 注ぐ
// ★注ぎ口は物理量で持つ。既定はピッチャーからふつうに注ぐくらい。
//   （蛇口全開は 100〜200 cc/s。以前の既定は知らないうちに 95 cc/s だった）
static float p_flow  = 30.0f;    // 流量 [cc/s]
static float p_spout = 0.80f;    // 注ぎ口の速さ [m/s]
// ★写真は **斜めに注いでいる**。フレーム上端で軸から −10mm、着水点は軸の +4mm、
//   落差 78mm。落下中の速さの変化まで入れて逆算すると、水平成分は 0.21 m/s、
//   鉛直から 15°。まっすぐ落とすと写真の「斜めに入ってくる縄」にならない。
static float p_tilt  = 15.0f;    // 注ぐ角度 [°]（鉛直から、画面の右向き）
static float p_wobble= 0.0f;     // 注ぎ口の揺れ [mm]（既定 0 ＝ 揺らさない）
static float p_fill  = 0.20f;    // 目標水位（キャビティ高さに対する比）
static float pourPhase = 0.0f;
static bool  p_pouring = true;

static float waterLevel = 0.0f;  // 表示用（0..1）

// キャビティの体積（床から y まで）。水位の逆引きにも使う。
static float cav_volume_to(float y) {
    const int NS = 96;
    float y0 = g_floorY(), y1 = y < g_rimY() ? y : g_rimY();
    if (y1 <= y0) return 0.0f;
    float h = (y1 - y0) / NS, v = 0.0f;
    for (int i = 0; i < NS; ++i) {
        float yy = y0 + (i + 0.5f) * h;
        float R = prof_Ri(yy);
        v += 3.14159265f * R * R * h;
    }
    return v;
}

static void emit_pour(float dtSub) {
    if (!p_pouring) return;
    if (waterLevel >= p_fill) return;
    if ((int)pars.size() >= maxN) return;

    // ★注ぎ口は **物理量で** 与える。流量 [cc/s] と 注ぎ口の速さ [m/s]。
    //   口径はこの2つから決まる:  面積 = 流量/速さ,  r0 = √(面積/π)
    //   以前は「勢い」という無次元の倍率で持っていて、気づかないうちに
    //   95 cc/s・2.0 m/s（＝蛇口全開）を既定にしていた。
    //   こう書くと相似則も自動で揃う。m/s をマス/tu に直す時、MM_PER_CELL と
    //   MS_PER_TU が √(長さ) の比をそのまま持ち込んでくれるので、
    //   手で書いていた T = √(Rmax/13.5) は要らない。
    const float v0  = cells_per_tu_from_ms(p_spout);            // マス/tu
    float areaMM2   = (p_flow * 1000.0f) / (p_spout * 1000.0f); // mm³/s ÷ mm/s
    float r0        = sqrtf(areaMM2 / 3.14159265f) / MM_PER_CELL;
    if (r0 < 0.9f) r0 = 0.9f;                        // これ以下は格子が見てくれない
    // ★注ぎ口は揺らさない。以前は「手の震え」を入れていたが、
    //   ピッチャーを傾けて注ぐのに震えは要らないし、水流が壁まで振れて汚かった。
    //   目標の絵の「ねじれたリボン」は手の震えではなく、リボン状の噴流そのものの
    //   不安定性から出るもので、丸い噴流を揺らして真似るものではない。
    const float rateW = 1.0f;
    const float wob = p_wobble / MM_PER_CELL;                    // [マス]（既定 0）

    float a1 = pourPhase * rateW, a2 = pourPhase * (0.63f * rateW);
    float ox = wob * (sinf(a1) + 0.42f * sinf(a2 * 2.7f));
    float oz = wob * (cosf(a1 * 1.13f) + 0.42f * cosf(a2 * 2.1f));
    float vox = wob * rateW * cosf(a1);
    float voz = -wob * rateW * 1.13f * sinf(a1 * 1.13f);

    float rate = REST_DENS * 3.14159265f * r0 * r0 * v0 * dtSub;
    static float carry = 0.0f;
    carry += rate;
    int n = (int)carry; carry -= n;

    float ey = GY - 2.5f;
    // 斜めに注ぐ。着水点が軸に来るように、出口を手前（画面の左）へずらす。
    //   落下時間 t = (√(v0²+2gh) − v0)/g,  ずらす量 = −vh·t
    const float vh = v0 * tanf(p_tilt * 0.0174532925f);
    float ysurf = g_floorY() + waterLevel * (g_rimY() - g_floorY());
    float hfall = ey - ysurf; if (hfall < 1.0f) hfall = 1.0f;
    float tf = (sqrtf(v0 * v0 + 2.0f * GRAV * hfall) - v0) / GRAV;
    float aim = -vh * tf;
    // ★注ぐ角度をそのまま効かせると、落差が 10cm もあるので出口が縁の外まで
    //   寄ってしまい、**水が glass の外にこぼれる**（「跳ね過ぎ」の正体）。
    //   縄の太さと揺れを足しても口の内側に収まるところで頭打ちにする。
    {
        float lim = prof_Ri(g_rimY() - 0.5f) - r0 - 2.0f * wob - 0.5f;
        if (lim < 0.0f) lim = 0.0f;
        if (aim < -lim) aim = -lim;
        if (aim >  lim) aim =  lim;
    }
    ox += aim * pourDirX; oz += aim * pourDirZ;
    vox += vh * pourDirX; voz += vh * pourDirZ;
    // 出口の渦も 0。丸い噴流は自分ではねじれない。
    const float swirl = 0.0f;
    for (int i = 0; i < n && (int)pars.size() < maxN; ++i) {
        float th = 6.2831853f * rnd();
        float rr = r0 * sqrtf(rnd());
        float sx = rr * cosf(th), sz = rr * sinf(th);
        Par q{};
        q.x = G_CX + ox + sx;
        q.z = G_CZ + oz + sz;
        q.y = ey - rnd() * v0 * dtSub;               // サブステップの中で連続に出す
        q.vx = vox - swirl * sz + 0.12f * (rnd() - 0.5f);
        q.vz = voz + swirl * sx + 0.12f * (rnd() - 0.5f);
        q.vy = -v0 * (0.94f + 0.12f * rnd());
        pars.push_back(q);
    }
    pourPhase += dtSub;
}

// こぼれてテーブルに落ちた粒子を回収する（そのままだと水たまりが育ち続ける）。
static void reap() {
    size_t w = 0;
    for (size_t i = 0; i < pars.size(); ++i) {
        const Par& q = pars[i];
        bool dead = false;
        if (q.y < G_Y0 + 1.2f) {
            float dx = q.x - G_CX, dz = q.z - G_CZ;
            if (dx * dx + dz * dz > prof_Ro(G_Y0) * prof_Ro(G_Y0)) {
                float sp = q.vx * q.vx + q.vy * q.vy + q.vz * q.vz;
                if (sp < reapV2) dead = true;        // 台に落ちた雫は流れて行ったことにする
            }
        }
        if (q.y > GY - 2.5f && q.vy > 0.0f) dead = true;
        if (!dead) { if (w != i) pars[w] = pars[i]; ++w; }
    }
    pars.resize(w);
}

// ★水位は「粒子数 ÷ rest 密度」では測れない。
//   本家の物性（剛性 3・重力 0.3）だと水はかなり圧縮する。グラスの底では
//   静水圧 p = ρgh ≈ 25 で、Tait を逆に解くと ρ ≈ 6.2（rest の 1.55 倍）。
//   海の浅い箱では効かないが、縦に長いグラスでは水位が 2〜3 割ずれる。
//   だから **実際の粒子の高さのヒストグラム** から測る（上位 2% を水面とする）。
static void update_volume() {
    const size_t N = pars.size();
    if (!N) { waterLevel = 0.0f; return; }
    // 段の高さは 1 マス。細かく切りすぎると、床から 0.3 マス浮かせている
    // ハードクランプのせいで **一番下の段だけスカスカに見えて水位 0 になる**。
    const float y0 = g_floorY(), y1 = g_rimY();
    const int NB = (int)(y1 - y0) < 200 ? (int)(y1 - y0) : 200;
    if (NB < 2) { waterLevel = 0.0f; return; }
    static int hist[200];
    const float inv = NB / (y1 - y0);
    memset(hist, 0, sizeof(int) * NB);
    int inCav = 0;
    for (size_t i = 0; i < N; ++i) {
        float y = pars[i].y;
        if (y < y0 || y >= y1) continue;
        int b = (int)((y - y0) * inv);
        if (b < 0) b = 0; if (b >= NB) b = NB - 1;
        hist[b]++; inCav++;
    }
    if (!inCav) { waterLevel = 0.0f; return; }
    // ★「上位◯%」で切ると **落ちてくる水流** を水面と勘違いする（縄はキャビティの
    //   てっぺんまで届いているので、いきなり満杯と出る）。
    //   そうではなく、各段の断面がどれだけ埋まっているかを見て、下から連続して
    //   埋まっている一番上の段を水面とする。
    const float bh = (y1 - y0) / NB;
    int top = 0;
    for (int b = 0; b < NB; ++b) {
        float yy = y0 + (b + 0.5f) * bh;
        float R = prof_Ri(yy);
        float cap = 3.14159265f * R * R * bh * REST_DENS;
        if (cap < 1.0f) continue;
        if (hist[b] < cap * 0.35f) break;
        top = b + 1;
    }
    waterLevel = top / (float)NB;
}

// ================================================================ カメラ
// 写真はほぼ真横・望遠。fov 20°、距離はグラス高さの 3.38 倍にすると
// 画面高の 84% をグラスが占める（写真は 83.8%）。俯角は口の楕円の潰れ具合から 9°。
static const float TAN_HALF_FOV = 0.176327f;                 // tan(10°)
static const float camF = (FH * 0.5f) / TAN_HALF_FOV;
static float camAz = 135.0f * 0.0174532925f;
static float camEl = 9.0f * 0.0174532925f;
static float camR  = 122.7f;
static float camX, camY, camZ, cyaw, syaw, cpit, spit;
static float tgtX, tgtY, tgtZ;
static float gsx, gsz;                                       // 発光の方位（単位ベクトル）

static float BK_R    = 44.0f;                                // 背景シリンダの半径
static float GLOW_Y  = 22.0f;
static float GLOW_ISX = 0.0f, GLOW_ISY = 0.0f;

static void setup_camera() {
    tgtX = G_CX; tgtY = G_Y0 + G_H * 0.5f; tgtZ = G_CZ;
    camX = tgtX + camR * cosf(camEl) * sinf(camAz);
    camY = tgtY + camR * sinf(camEl);
    camZ = tgtZ - camR * cosf(camEl) * cosf(camAz);
    float yaw = -camAz;
    cyaw = cosf(yaw); syaw = sinf(yaw);
    cpit = cosf(camEl); spit = sinf(camEl);
    // 発光はいつもカメラの真後ろ（逆光）。方位を回しても写真の光り方が保たれる。
    gsx = -sinf(camAz); gsz = cosf(camAz);
    // 画面の右方向。sx は cos(az)·dx + sin(az)·dz で増えるので、これがそのまま右。
    gRx = cosf(camAz);  gRz = sinf(camAz);
}

static inline bool project(float x, float y, float z, float& sx, float& sy, float& depth) {
    float dx = x - camX, dy = y - camY, dz = z - camZ;
    float cx = cyaw * dx - syaw * dz;
    float cz = syaw * dx + cyaw * dz;
    float cy2 = cpit * dy + spit * cz;
    float cz2 = -spit * dy + cpit * cz;
    if (cz2 < 0.5f) return false;
    float inv = camF / cz2;
    sx = FW * 0.5f + cx * inv;
    sy = FH * 0.5f - cy2 * inv;
    depth = cz2;
    return true;
}
static inline float view_depth(float x, float y, float z) {
    float dx = x - camX, dy = y - camY, dz = z - camZ;
    float cz = syaw * dx + cyaw * dz;
    return -spit * dy + cpit * cz;
}
// full-res 画素 → ワールド方向
static inline void ray_full(float sx, float sy, float& dx, float& dy, float& dz) {
    float a = (sx - FW * 0.5f) / camF;
    float b = -(sy - FH * 0.5f) / camF;
    float c = 1.0f;
    float wy = cpit * b - spit * c;
    float cz = spit * b + cpit * c;
    float wx = cyaw * a + syaw * cz;
    float wz = -syaw * a + cyaw * cz;
    float n = 1.0f / sqrtf(wx * wx + wy * wy + wz * wz);
    dx = wx * n; dy = wy * n; dz = wz * n;
}

// ================================================================ 背景（手続き）
// 写真は「暗い青紫の背景 ＋ グラスの真後ろの大きなソフトボックス ＋ 紫がかった台」。
// 逆光なので、グラスの輪郭が光り、水は暗く落ちる。
// 背景は軸まわりの大きなシリンダにして、発光をカメラの真後ろに置いた。
// こうすると方位を回しても常に逆光のままになる。
//
// ★色は写真から直に測った。BMP に落として画素を読んだ値がこれ:
//     四隅（上）  (0,27,44)〜(10,41,61)   暗い青緑。R がほとんど無い
//     発光の芯    (247,255,255)           **白飛びしている**
//     グラスの外すぐ横 (247,255,255)      → 芯は 1.0 を超えていないと縁が光らない
//     台          (63,68,106)             こちらは紫。R<G<B
//     水・飛沫    (37,42,64)              逆光なので **水は暗い**
//   なので地色は「上＝暗い青緑／下＝紫」、発光は 1 を超える値を置いてクランプさせる。
// ★写真の背景を **ガラスの外側だけ** で測り直すと、等方な正規分布1つできれいに合う。
//   （最初は「芯＋広い裾」の2山だと思ったが、それは *ガラス越しの画素* を
//     背景だと思って混ぜていたせいだった。ガラスは光を散らすので裾があるように見える。）
//
//   横（y=150、グラスの外だけ）  d=160→0.77  220→0.57  280→0.41  340→0.28
//   縦（x=200、グラスの左）      d=187→0.79  255→0.58  269→0.48
//   どちらも base + A·exp(−(d/σ)²)、**σ ≈ 280px（写真 768 幅）** の1本で乗る。
//   960 幅に直すと 350px。背景シリンダまでの距離を掛けてワールドの σ にする。
static const float BD_LO[3]   = { 0.030f, 0.085f, 0.145f };   // 低いところの地色
static const float BD_HI[3]   = { 0.015f, 0.068f, 0.128f };   // 高いところの地色（四隅）
// ★振幅と σ は、写真の **ガラスの外側だけ** の 12 点を最小二乗で当てはめた値。
//   base + A·exp(−(d/σ)²) で  A=(0.938,0.990,1.047), σ=284px(写真768幅)。
//   この芯にガラスの透過 0.83 を掛けると (203,225,250)、
//   写真のガラス内部の実測 (200,230,254) とほぼ一致する。
//   （前は A=(1.09,1.22,1.25) で、ガラス越しでも飽和して灰白色になっていた）
static const float GLOW_A[3]  = { 0.938f, 0.990f, 1.047f };
static const float TBL_C[3]   = { 0.352f, 0.356f, 0.618f };   // 台の地色（紫）。写真の (68,76,114) に合わせた   // 台の地色（紫）

static void backdrop_color(float hx, float hy, float hz, float blur, float& r, float& g, float& b) {
    // ★床より下は無い（ホリゾントは床から立ち上がる）。ここを切らないと、
    //   水平に近い **下向き** の光線が「床のはるか下」の色を拾って、画面の下半分が
    //   不自然に暗くなる。写真の下半分は明るい（背景がそのまま続いている）。
    if (hy < G_Y0) hy = G_Y0;
    float u = clampf((hy - G_Y0) / (G_H * 1.5f), 0.0f, 1.0f);
    u = u * u * (3.0f - 2.0f * u);
    float br = BD_LO[0] + (BD_HI[0] - BD_LO[0]) * u;
    float bg = BD_LO[1] + (BD_HI[1] - BD_LO[1]) * u;
    float bb = BD_LO[2] + (BD_HI[2] - BD_LO[2]) * u;
    // 発光の中心（シリンダ上の1点）からの弦の長さで測る
    float px_ = G_CX + gsx * BK_R, pz_ = G_CZ + gsz * BK_R;
    float dx = hx - px_, dz = hz - pz_, dy = hy - GLOW_Y;
    float isx = GLOW_ISX / (1.0f + blur), isy = GLOW_ISY / (1.0f + blur);
    float e = (dx * dx + dz * dz) * isx + dy * dy * isy;
    float g1 = expf(-e);
    r = br + GLOW_A[0] * g1;
    g = bg + GLOW_A[1] * g1;
    b = bb + GLOW_A[2] * g1;
}

// 光線を背景シリンダまで延ばして色を拾う。★床の遠方フェード先もこれにする。
// そうしないと **水平線の上下で色が飛ぶ**（上はシリンダの高い所、下は床＝低い所の色になる）。
static void cyl_backdrop(float px_, float py_, float pz_, float dx, float dy, float dz,
                         float blur, float& r, float& g, float& b) {
    float ax = px_ - G_CX, az = pz_ - G_CZ;
    float A = dx * dx + dz * dz;
    if (A < 1e-9f) {
        backdrop_color(G_CX + gsx * BK_R, py_ + dy * BK_R, G_CZ + gsz * BK_R, blur, r, g, b);
        return;
    }
    float B = 2.0f * (ax * dx + az * dz);
    float C = ax * ax + az * az - BK_R * BK_R;
    float dsc = B * B - 4 * A * C;
    float t = dsc > 0 ? (-B + sqrtf(dsc)) / (2 * A) : BK_R;
    if (t < 0) t = 0;
    backdrop_color(px_ + dx * t, py_ + dy * t, pz_ + dz * t, blur, r, g, b);
}

static void scene_color(float px_, float py_, float pz_, float dx, float dy, float dz,
                        float& r, float& g, float& b) {
    // ---- 台（y = G_Y0 の **無限** 平面）----
    // ★ここを有限の円盤にすると、その **外周が画面の中に楕円の線として出る**。
    //   （カメラは軸から 3.4H 離れているので、半径をいくら広げても縁は消えない。）
    //   写真にそんな線は無い。無限平面にして、距離で背景色へ溶かす。
    if (dy < -1e-5f) {
        float t = (G_Y0 - py_) / dy;
        if (t > 0.0f) {
            float hx = px_ + dx * t, hz = pz_ + dz * t;
            float ex = hx - G_CX, ez = hz - G_CZ;
            float rr = sqrtf(ex * ex + ez * ez);
            {
                // 磨いた台。斜めから見るほど映り込みが強い（Schlick, F0=0.03）。
                float ct = clampf(-dy, 0, 1);
                float u = 1.0f - ct, u2 = u * u;
                float F = 0.03f + 0.97f * (u2 * u2 * u);
                // 反射先。ざらつきぶん発光をぼかして拾う
                float mr, mg, mb;
                cyl_backdrop(hx, G_Y0, hz, dx, -dy, dz, 1.6f, mr, mg, mb);
                float k = F * 0.80f;
                r = TBL_C[0] * (1 - k) + mr * k;
                g = TBL_C[1] * (1 - k) + mg * k;
                b = TBL_C[2] * (1 - k) + mb * k;
                // 接地の影 + 台座が集めた光の三日月（写真で底のまわりが少し明るい）
                float Rb = prof_Ro(G_Y0);
                float d = rr - Rb;
                if (d > 0.0f) {
                    float sh = expf(-(d * d) / (0.50f * G_RMAX * 0.50f * G_RMAX));
                    float toG = (ex * gsx + ez * gsz) / (rr > 1e-5f ? rr : 1e-5f);
                    float caus = 0.30f * expf(-(d * d) / (0.30f * G_RMAX * 0.30f * G_RMAX)) * clampf(toG, 0, 1);
                    float f2 = 1.0f - 0.72f * sh + caus;
                    r *= f2; g *= f2; b *= f2;
                }
                // 遠くは背景へ溶ける（ホリゾント）。
                // ★測り方は「軸から何マス **奥** か」。半径 rr で測ると手前の台まで
                //   一緒に溶ける。カメラは水平から 9° しか上にいないので、半径 0.3H の
                //   所がもう画面の y=456（グラスの足元のすぐ上）に来てしまう。
                //   写真でも台に見えるのは下端の数十 px だけで、その上はもう背景。
                float sdep = (hx - G_CX) * gsx + (hz - G_CZ) * gsz;
                float fade = clampf((sdep - 0.02f * G_H) / (0.40f * G_H), 0, 1);
                fade = fade * fade * (3.0f - 2.0f * fade);
                if (fade > 0.0f) {
                    float sr, sg, sb;
                    cyl_backdrop(px_, py_, pz_, dx, dy, dz, 0.0f, sr, sg, sb);
                    r += (sr - r) * fade; g += (sg - g) * fade; b += (sb - b) * fade;
                }
                return;
            }
        }
    }
    // ---- 背景シリンダ（内側から）----
    cyl_backdrop(px_, py_, pz_, dx, dy, dz, 0.0f, r, g, b);
}

// ================================================================ ガラスのレイマーチ
static const float IOR_G = 1.50f;
// ガラスの吸収は 1/mm で持つ。★1マスあたりで持っていると、解像度を上げるほど
// ガラスが濃くなってしまう（マスが小さくなるので）。

static bool bound_cyl(float ox, float oy, float oz, float dx, float dy, float dz, float& t0, float& t1) {
    const float R = G_RMAX * 1.03f;
    const float ylo = G_Y0 - 0.03f * G_RMAX, yhi = G_Y0 + G_H + 0.06f * G_RMAX;
    float ax = ox - G_CX, az = oz - G_CZ;
    float A = dx * dx + dz * dz;
    float B = 2.0f * (ax * dx + az * dz);
    float C = ax * ax + az * az - R * R;
    float a0 = -1e9f, a1 = 1e9f;
    if (A > 1e-9f) {
        float dsc = B * B - 4 * A * C;
        if (dsc <= 0) return false;
        float s = sqrtf(dsc);
        a0 = (-B - s) / (2 * A); a1 = (-B + s) / (2 * A);
    } else if (C > 0) return false;
    if (fabsf(dy) > 1e-9f) {
        float b0 = (ylo - oy) / dy, b1 = (yhi - oy) / dy;
        if (b0 > b1) { float tt = b0; b0 = b1; b1 = tt; }
        if (b0 > a0) a0 = b0;
        if (b1 < a1) a1 = b1;
    } else if (oy < ylo || oy > yhi) return false;
    if (a1 <= a0 || a1 <= 0) return false;
    t0 = a0 > 0 ? a0 : 0.0f; t1 = a1;
    return true;
}

// sign = +1: 外から内へ（sd が負になる所）、-1: 内から外へ
static bool march_surface(float ox, float oy, float oz, float dx, float dy, float dz,
                          float t0, float t1, float sign, float& tout) {
    float t = t0;
    const float mn = 1e-4f * G_RMAX;
    for (int i = 0; i < 192; ++i) {
        if (t > t1) return false;
        float s = sign * sd_glass(ox + dx * t, oy + dy * t, oz + dz * t);
        if (s < 1e-4f * G_RMAX) { tout = t; return true; }
        float st = s * 0.85f;
        t += st > mn ? st : mn;
    }
    return false;
}

struct GRes {
    bool  hit;
    float depth;
    float add[3], mul[3], back[3];
    bool  cav;
    float csx, csy;      // キャビティ内のサンプル点（full-res 画面座標）
};

// 空気の区間 [ta, tb] がキャビティを通るなら、水を拾う画面位置を決める。
static void probe_cavity(float px_, float py_, float pz_, float dx, float dy, float dz,
                         float ta, float tb, GRes& R) {
    const int NS = 10;
    for (int i = 0; i <= NS; ++i) {
        float t = ta + (tb - ta) * (i / (float)NS);
        float x = px_ + dx * t, y = py_ + dy * t, z = pz_ + dz * t;
        if (!cav_inside(x, y, z)) continue;
        // 軸にいちばん近づく所まで進める（= グラスの奥行きの真ん中あたり）
        float ax = x - G_CX, az = z - G_CZ;
        float den = dx * dx + dz * dz;
        float L = den > 1e-6f ? -(ax * dx + az * dz) / den : 0.0f;
        if (L < 0) L = 0; if (L > 2.0f * G_RMAX) L = 2.0f * G_RMAX;
        float sx, sy, dep;
        if (project(x + dx * L, y + dy * L, z + dz * L, sx, sy, dep)) {
            R.cav = true; R.csx = sx; R.csy = sy;
        }
        return;
    }
}

static void trace_glass(float ox, float oy, float oz, float dx, float dy, float dz, GRes& R) {
    R.hit = false; R.cav = false; R.depth = 1e9f;
    R.add[0] = R.add[1] = R.add[2] = 0.0f;
    R.mul[0] = R.mul[1] = R.mul[2] = 1.0f;
    float px_ = ox, py_ = oy, pz_ = oz, ddx = dx, ddy = dy, ddz = dz;
    float t0, t1;
    if (bound_cyl(px_, py_, pz_, ddx, ddy, ddz, t0, t1)) {
        bool inG = false;
        for (int nif = 0; nif < 6; ++nif) {
            float th;
            if (!march_surface(px_, py_, pz_, ddx, ddy, ddz, t0, t1, inG ? -1.0f : 1.0f, th)) break;
            if (inG) {                                       // ガラスの中を通った距離ぶん吸収
                float L = th - t0;
                float Lmm = L * MM_PER_CELL;
                R.mul[0] *= expf(-GLASS_ABS_MM[0] * Lmm);
                R.mul[1] *= expf(-GLASS_ABS_MM[1] * Lmm);
                R.mul[2] *= expf(-GLASS_ABS_MM[2] * Lmm);
            } else if (!R.cav) {
                probe_cavity(px_, py_, pz_, ddx, ddy, ddz, t0, th, R);
            }
            float hx = px_ + ddx * th, hy = py_ + ddy * th, hz = pz_ + ddz * th;
            float nx, ny, nz; sd_normal(hx, hy, hz, nx, ny, nz);
            float dn = ddx * nx + ddy * ny + ddz * nz;
            if (dn > 0) { nx = -nx; ny = -ny; nz = -nz; dn = -dn; }
            if (!R.hit) { R.hit = true; R.depth = view_depth(hx, hy, hz); }

            float eta = inG ? IOR_G : (1.0f / IOR_G);
            float ci = -dn;
            float kk2 = 1.0f - eta * eta * (1.0f - ci * ci);
            float rx = ddx - 2 * dn * nx, ry = ddy - 2 * dn * ny, rz = ddz - 2 * dn * nz;
            float er, eg, eb;
            scene_color(hx, hy, hz, rx, ry, rz, er, eg, eb);
            float F;
            if (kk2 < 0.0f) F = 1.0f;                        // 全反射
            else { float u = 1.0f - ci, u2 = u * u; F = 0.04f + 0.96f * (u2 * u2 * u); }
            R.add[0] += R.mul[0] * F * er; R.add[1] += R.mul[1] * F * eg; R.add[2] += R.mul[2] * F * eb;
            R.mul[0] *= (1 - F); R.mul[1] *= (1 - F); R.mul[2] *= (1 - F);
            if (kk2 < 0.0f) { R.mul[0] = R.mul[1] = R.mul[2] = 0.0f; break; }

            float f = eta * ci - sqrtf(kk2);
            float ndx = eta * ddx + f * nx, ndy = eta * ddy + f * ny, ndz = eta * ddz + f * nz;
            float nl = 1.0f / sqrtf(ndx * ndx + ndy * ndy + ndz * ndz);
            px_ = hx; py_ = hy; pz_ = hz;
            ddx = ndx * nl; ddy = ndy * nl; ddz = ndz * nl;
            inG = !inG;
            // 方向が変わったので境界も引き直す。表面から少し浮かせて再出発する。
            t0 = 0.004f * G_RMAX;
            float b0, b1;
            if (!bound_cyl(px_, py_, pz_, ddx, ddy, ddz, b0, b1)) break;
            t1 = b1;
            if (R.mul[0] + R.mul[1] + R.mul[2] < 0.004f) break;
        }
    }
    scene_color(px_, py_, pz_, ddx, ddy, ddz, R.back[0], R.back[1], R.back[2]);
}

// ================================================================ 焼いたバッファ
static std::vector<uint32_t> bgClean;    // 背景だけ（グレイン無し）
static std::vector<uint32_t> noFluid;    // ★背景＋ガラス＝「水を除いた絵」（グレイン無し）
                                         //   水の屈折先はこれを画面上でずらして引く
static std::vector<uint32_t> bgOut;      // ガラスも流体も無い画素はこれをそのまま使う
static std::vector<uint8_t>  gCov, gCav;
static std::vector<float>    gDep;
static std::vector<uint32_t> gAddP, gMulP, gBackP;
static std::vector<int16_t>  gOff;
static int gbX0, gbX1, gbY0, gbY1;       // ガラスの画面上の矩形
static std::vector<int8_t>   grainT;     // 256x256

static void build_grain() {
    grainT.resize(256 * 256);
    uint32_t s = 2463534242u;
    for (int i = 0; i < 256 * 256; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        int v = (int)(s & 1023) - 512;
        grainT[i] = (int8_t)((v * 9) / 512);          // ±9/255 くらい
    }
}
static inline int grain_at(int x, int y) { return grainT[((y & 255) << 8) | (x & 255)]; }

static void bake_bg_rows(int tid, int nth) {
    int ra, rb; par_split(FH, tid, nth, ra, rb);
    for (int y = ra; y < rb; ++y)
        for (int x = 0; x < FW; ++x) {
            float dx, dy, dz; ray_full(x + 0.5f, y + 0.5f, dx, dy, dz);
            float r, g, b; scene_color(camX, camY, camZ, dx, dy, dz, r, g, b);
            // 周辺減光。写真の四隅の落ち方に合わせる
            float u = (x - FW * 0.5f) / (FW * 0.5f), v = (y - FH * 0.5f) / (FH * 0.5f);
            // 周辺減光。写真は **四隅だけ** がぐっと落ちて、辺の中央はさほど落ちない。
            // 二次式そのままだと辺が落ちすぎるので、半径を頭打ちにしてから二乗する。
            float q = sqrtf(u * u * 0.55f + v * v) * (1.0f / 1.30f);
            if (q > 1.0f) q = 1.0f;
            float vg = 1.0f - 0.52f * q * q;
            r *= vg; g *= vg; b *= vg;
            size_t o = (size_t)y * FW + x;
            bgClean[o] = packc(r, g, b, 1.0f);
            int gn = grain_at(x, y);
            bgOut[o] = rgb(cl255(r * 255 + gn), cl255(g * 255 + gn), cl255(b * 255 + gn));
        }
}
static void bake_background() {
    bgClean.assign((size_t)FW * FH, 0);
    bgOut.assign((size_t)FW * FH, 0);
    par_run(bake_bg_rows);
}

// ガラスを焼く。★カメラが動かない限り、これは1回だけ。
static double tBake = 0;

// 焼きの1サンプル目。行を人数で割るだけ。
static void bake_glass_rows(int tid, int nth) {
    int ra, rb; par_split(gbY1 - gbY0 + 1, tid, nth, ra, rb);
    for (int y = gbY0 + ra; y < gbY0 + rb; ++y)
        for (int x = gbX0; x <= gbX1; ++x) {
            float dx, dy, dz; ray_full(x + 0.5f, y + 0.5f, dx, dy, dz);
            GRes R; trace_glass(camX, camY, camZ, dx, dy, dz, R);
            size_t o = (size_t)y * FW + x;
            if (!R.hit) continue;
            gCov[o] = 255;
            gDep[o] = R.depth;
            gAddP[o] = packc(R.add[0], R.add[1], R.add[2], ADD_SCALE);
            gMulP[o] = packc(R.mul[0], R.mul[1], R.mul[2], 1.0f);
            gBackP[o] = packc(R.back[0], R.back[1], R.back[2], BACK_SCALE);
            if (R.cav) {
                gCav[o] = 1;
                int ox = (int)lrintf(R.csx - (x + 0.5f)), oy = (int)lrintf(R.csy - (y + 0.5f));
                if (ox < -30000) ox = -30000; if (ox > 30000) ox = 30000;
                if (oy < -30000) oy = -30000; if (oy > 30000) oy = 30000;
                gOff[o * 2] = (int16_t)ox; gOff[o * 2 + 1] = (int16_t)oy;
            }
        }
}

static void bake_glass() {
    const size_t NP = (size_t)FW * FH;
    gCov.assign(NP, 0); gCav.assign(NP, 0);
    gDep.assign(NP, 1e9f);
    gAddP.assign(NP, 0); gMulP.assign(NP, 0); gBackP.assign(NP, 0);
    gOff.assign(NP * 2, 0);
    gbX0 = FW; gbX1 = -1; gbY0 = FH; gbY1 = -1;

    // ガラスの外接円柱を画面に落として、探す範囲を絞る
    {
        float xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
        for (int i = 0; i < 32; ++i) {
            float a = 6.2831853f * i / 32.0f;
            for (int s = 0; s < 2; ++s) {
                float yy = s ? G_Y0 + G_H + 0.1f : G_Y0 - 0.1f;
                float sx, sy, dep;
                if (project(G_CX + G_RMAX * 1.05f * cosf(a), yy, G_CZ + G_RMAX * 1.05f * sinf(a), sx, sy, dep)) {
                    if (sx < xmin) xmin = sx; if (sx > xmax) xmax = sx;
                    if (sy < ymin) ymin = sy; if (sy > ymax) ymax = sy;
                }
            }
        }
        gbX0 = (int)xmin - 2; gbX1 = (int)xmax + 2;
        gbY0 = (int)ymin - 2; gbY1 = (int)ymax + 2;
        if (gbX0 < 0) gbX0 = 0; if (gbY0 < 0) gbY0 = 0;
        if (gbX1 > FW - 1) gbX1 = FW - 1; if (gbY1 > FH - 1) gbY1 = FH - 1;
    }
    if (gbX1 < gbX0) return;

    auto store = [&](size_t o, const GRes& R, float cov) {
        gCov[o] = (uint8_t)cl255(cov * 255.0f);
        gDep[o] = R.depth;
        gAddP[o] = packc(R.add[0], R.add[1], R.add[2], ADD_SCALE);
        gMulP[o] = packc(R.mul[0], R.mul[1], R.mul[2], 1.0f);
        gBackP[o] = packc(R.back[0], R.back[1], R.back[2], BACK_SCALE);
    };

    // --- 1サンプル。★行で割る。1画素ずつ完全に独立なので素直に並列化できる。 ---
    par_run(bake_glass_rows);

    // --- 隣と食い違う所だけ 2x2 で撃ち直す（輪郭と、屈折が暴れる所）---
    // ★全画素を 4 倍にすると焼き直しが 4 倍になる。差が出る所だけで十分。
    std::vector<uint8_t> needAA((size_t)FW * FH, 0);
    for (int y = gbY0; y <= gbY1; ++y)
        for (int x = gbX0; x <= gbX1; ++x) {
            size_t o = (size_t)y * FW + x;
            int c = gCov[o];
            bool aa = false;
            for (int d = 0; d < 4 && !aa; ++d) {
                int nx = x + (d == 0) - (d == 1), ny = y + (d == 2) - (d == 3);
                if (nx < 0 || ny < 0 || nx >= FW || ny >= FH) continue;
                size_t p = (size_t)ny * FW + nx;
                if ((gCov[p] != 0) != (c != 0)) { aa = true; break; }
                if (c) {
                    uint32_t a = gBackP[o], b = gBackP[p];
                    int dr = (int)(a & 255) - (int)(b & 255);
                    int dg = (int)((a >> 8) & 255) - (int)((b >> 8) & 255);
                    int db2 = (int)((a >> 16) & 255) - (int)((b >> 16) & 255);
                    if (abs(dr) + abs(dg) + abs(db2) > 40) aa = true;
                }
            }
            needAA[o] = aa;
        }
    for (int y = gbY0; y <= gbY1; ++y)
        for (int x = gbX0; x <= gbX1; ++x) {
            size_t o = (size_t)y * FW + x;
            if (!needAA[o]) continue;
            float ar[3] = {0,0,0}, mr[3] = {0,0,0}, br[3] = {0,0,0};
            float cov = 0, dep = 1e9f;
            int ncav = 0; float csx = 0, csy = 0;
            for (int sy = 0; sy < 2; ++sy) for (int sx = 0; sx < 2; ++sx) {
                float fx = x + 0.25f + 0.5f * sx, fy = y + 0.25f + 0.5f * sy;
                float dx, dy, dz; ray_full(fx, fy, dx, dy, dz);
                GRes R; trace_glass(camX, camY, camZ, dx, dy, dz, R);
                if (!R.hit) continue;
                cov += 0.25f;
                if (R.depth < dep) dep = R.depth;
                for (int c = 0; c < 3; ++c) { ar[c] += R.add[c]; mr[c] += R.mul[c]; br[c] += R.back[c]; }
                if (R.cav) { ncav++; csx += R.csx - fx; csy += R.csy - fy; }
            }
            if (cov <= 0.0f) { gCov[o] = 0; continue; }
            float inv = 1.0f / (cov * 4.0f);
            GRes A; A.depth = dep;
            for (int c = 0; c < 3; ++c) { A.add[c] = ar[c] * inv; A.mul[c] = mr[c] * inv; A.back[c] = br[c] * inv; }
            store(o, A, cov);
            if (ncav) {
                gCav[o] = 1;
                gOff[o * 2] = (int16_t)lrintf(csx / ncav);
                gOff[o * 2 + 1] = (int16_t)lrintf(csy / ncav);
            } else gCav[o] = 0;
        }
}

// 台に映るガラス。反射光線をもう一度撃つ（空のガラスの色でよい。暗くて滲むので）。
static void bake_table_reflection() {
    if (gbX1 < gbX0) return;
    int y0 = gbY1 - 2, y1 = gbY1 + (int)(0.28f * (gbY1 - gbY0));
    if (y1 > FH - 1) y1 = FH - 1;
    if (y0 < 0) y0 = 0;
    int x0 = gbX0 - 8, x1 = gbX1 + 8;
    if (x0 < 0) x0 = 0; if (x1 > FW - 1) x1 = FW - 1;
    if (y1 <= y0) return;

    const int W = x1 - x0 + 1, H = y1 - y0 + 1;
    std::vector<float> ref((size_t)W * H * 4, 0.0f);     // rgb + weight
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            if (gCov[(size_t)y * FW + x]) continue;      // ガラス本体が写っている所は飛ばす
            float dx, dy, dz; ray_full(x + 0.5f, y + 0.5f, dx, dy, dz);
            if (dy > -1e-5f) continue;
            float t = (G_Y0 - camY) / dy;
            if (t <= 0) continue;
            float hx = camX + dx * t, hz = camZ + dz * t;
            float ex = hx - G_CX, ez = hz - G_CZ;
            if (ex * ex + ez * ez > (BK_R * 0.8f) * (BK_R * 0.8f)) continue;
            GRes R; trace_glass(hx, G_Y0 + 1e-3f, hz, dx, -dy, dz, R);
            if (!R.hit) continue;
            float ct = clampf(-dy, 0, 1);
            float u = 1.0f - ct, u2 = u * u;
            float F = 0.03f + 0.97f * (u2 * u2 * u);
            size_t o = ((size_t)(y - y0) * W + (x - x0)) * 4;
            for (int c = 0; c < 3; ++c) ref[o + c] = R.add[c] + R.mul[c] * R.back[c];
            ref[o + 3] = F * 0.75f;
        }
    // 台はつるつるではないので少しぼかす（縦のほうを強く）
    std::vector<float> tmp(ref.size(), 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        int stride = pass == 0 ? 4 : W * 4;
        int lim = pass == 0 ? W : H;
        int fs = pass == 0 ? 2 : 4;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            size_t o = ((size_t)y * W + x) * 4;
            int idx = pass == 0 ? x : y;
            float s[4] = { ref[o], ref[o+1], ref[o+2], ref[o+3] };
            float wsum = 1.0f;
            for (int t = 1; t <= fs; ++t) {
                float w = 1.0f / (1.0f + t);
                if (idx - t >= 0)   { for (int c = 0; c < 4; ++c) s[c] += w * ref[o - (size_t)t * stride + c]; wsum += w; }
                if (idx + t < lim)  { for (int c = 0; c < 4; ++c) s[c] += w * ref[o + (size_t)t * stride + c]; wsum += w; }
            }
            for (int c = 0; c < 4; ++c) tmp[o + c] = s[c] / wsum;
        }
        ref.swap(tmp);
    }
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
            size_t o = ((size_t)(y - y0) * W + (x - x0)) * 4;
            float w = ref[o + 3];
            if (w < 0.002f) continue;
            size_t d = (size_t)y * FW + x;
            float br, bg, bb; unpackc(bgClean[d], br, bg, bb, 1.0f);
            float r = br * (1 - w) + ref[o] * w;
            float g = bg * (1 - w) + ref[o+1] * w;
            float b = bb * (1 - w) + ref[o+2] * w;
            bgClean[d] = packc(r, g, b, 1.0f);
            int gn = grain_at(x, y);
            bgOut[d] = rgb(cl255(r * 255 + gn), cl255(g * 255 + gn), cl255(b * 255 + gn));
        }
}

static void bake_no_fluid();

static bool bakeDirty = true;
static void bake_all() {
    double t = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
    bake_background();
    bake_glass();
    bake_table_reflection();
    bake_no_fluid();
    tBake = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count() - t;
    bakeDirty = false;
}

// ================================================================ 流体（画面空間）
// 本家 webgpu-ocean の5段そのまま。屈折の行き先だけが「焼いたガラス越しの背景」に変わる。
static std::vector<uint32_t> px;
static std::vector<float> depthBuf, tmpBuf;
static std::vector<float> thickBuf, thickTmp;
static std::vector<float> foamBuf, foamTmp;
static std::vector<float> fMul, fAdd;      // 3 * RW*RH（fMul = 後ろの透け方、fAdd = 反射・泡・鏡面）
static std::vector<int16_t> fOff;          // 2 * RW*RH（屈折で背景をずらす量。full-res 画素）
static const float BIG = 1e9f;

// ★既定は 1/2 解像度。全解像度は depth/filter/shade が 4 倍になる。
static int RS = 2;
static int RW = FW / 2, RH = FH / 2;
static const int TS = 4;
static const int TW = FW / TS, THH = FH / TS;
static inline float rcamF() { return camF / RS; }
static void set_rs(int rs) {
    if (rs < 1) rs = 1; if (rs > 4) rs = 4;
    RS = rs; RW = FW / RS; RH = FH / RS;
}

// ★水の吸収は **実測値** を使う。本家 webgpu-ocean の diffuseColor 方式は
//   「海の色」を作るための係数で、グラス1杯には効きすぎる。
//   水の吸収係数 [1/m] は R(650nm) 0.35 / G(550nm) 0.05 / B(450nm) 0.020。
//   5cm 通っても透過率は 0.983 / 0.998 / 0.999 ＝ **実質無色**。
//   （前は p_absorb=0.32・diffuse 方式で、赤を 60% しか通さず青く染まっていた）
//   1/mm に直して、厚みバッファから出した実際の光路長 [mm] に掛ける。
static const float ABS_MM[3] = { 0.00035f, 0.00005f, 0.00002f };
static float p_absorb = 1.0f;              // 実測値に対する倍率（1.0 = 実物どおり）
static int   p_mode   = 0;                 // 0:水 1:法線 2:深度 3:厚み 4:泡 5:粒子 6:ガラスだけ
static float p_smooth = 1.25f;
static float p_foam   = 0.35f;
static const int   FILT_ITER = 4;
static const int   BLUR_SCALE = 10;
static const int   BLUR_FILTER_SIZE = 12;
static int p_hud = 1;
static long frameNo = 0;

static const int EXPN = 2048;
static float expLut[EXPN + 1];
static const int SQN = 1024;
static float sqLut[SQN + 1];
static void build_luts() {
    for (int i = 0; i <= EXPN; ++i) expLut[i] = expf(-(float)i * (12.0f / EXPN));
    for (int i = 0; i <= SQN; ++i) sqLut[i] = sqrtf(1.0f - (float)i / SQN);
}
static inline float fsq1m(float d2) { return sqLut[(int)(d2 * SQN)]; }
static inline float fexp(float negx) {
    float a = -negx;
    if (a >= 12.0f) return 0.0f;
    return expLut[(int)(a * (EXPN / 12.0f))];
}

static long dbgDrawn = 0;
static int bbX0, bbX1, bbY0, bbY1;

static void pass_depth() {
    std::fill(depthBuf.begin(), depthBuf.begin() + (size_t)RW * RH, BIG);
    std::fill(thickBuf.begin(), thickBuf.end(), 0.0f);
    std::fill(foamBuf.begin(), foamBuf.end(), 0.0f);
    const float rw = p_radius;
    const float fD = camF / RS, fT = camF / TS;
    dbgDrawn = 0;
    bbX0 = RW; bbX1 = -1; bbY0 = RH; bbY1 = -1;
    const int NP = (int)pars.size();
    // 手前から撒くと早期打ち切りがよく効く。粒子はセル順（k が外側）に並んでいる。
    int i0 = 0, i1 = NP, istep = 1;
    if (camZ > tgtZ) { i0 = NP - 1; i1 = -1; istep = -1; }
    for (int ip = i0; ip != i1; ip += istep) {
        const Par& q = pars[ip];
        float sx, sy, dep;
        if (!project(q.x, q.y, q.z, sx, sy, dep)) continue;
        dbgDrawn++;
        {   // 深度
            float cx = sx / RS, cy = sy / RS;
            float rs = fD * rw / dep;
            if (rs < 0.6f) rs = 0.6f;
            int x0 = (int)(cx - rs), x1 = (int)(cx + rs) + 1;
            int y0 = (int)(cy - rs), y1 = (int)(cy + rs) + 1;
            if (!(x1 < 0 || y1 < 0 || x0 >= RW || y0 >= RH)) {
                if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
                if (x1 > RW - 1) x1 = RW - 1; if (y1 > RH - 1) y1 = RH - 1;
                if (x0 < bbX0) bbX0 = x0; if (x1 > bbX1) bbX1 = x1;
                if (y0 < bbY0) bbY0 = y0; if (y1 > bbY1) bbY1 = y1;
                float inv = 1.0f / (rs * rs);
                const float znear = dep - rw;
                for (int y = y0; y <= y1; ++y) {
                    float ddy = y + 0.5f - cy;
                    float* d = &depthBuf[(size_t)y * RW];
                    for (int x = x0; x <= x1; ++x) {
                        if (znear >= d[x]) continue;
                        float ddx = x + 0.5f - cx;
                        float d2 = (ddx * ddx + ddy * ddy) * inv;
                        if (d2 >= 1.0f) continue;
                        float z = dep - rw * fsq1m(d2);
                        if (z < d[x]) d[x] = z;
                    }
                }
            }
        }
        {   // 厚み ＋ 泡（どちらも深度テスト無しで全粒子を加算）
            float cx = sx / TS, cy = sy / TS;
            float rs = fT * rw / dep;
            float amp = 1.0f;
            if (rs < 0.8f) { float s = rs / 0.8f; amp = s * s; rs = 0.8f; }
            int x0 = (int)(cx - rs), x1 = (int)(cx + rs) + 1;
            int y0 = (int)(cy - rs), y1 = (int)(cy + rs) + 1;
            if (x1 < 0 || y1 < 0 || x0 >= TW || y0 >= THH) continue;
            if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
            if (x1 > TW - 1) x1 = TW - 1; if (y1 > THH - 1) y1 = THH - 1;
            float inv = 1.0f / (rs * rs), a = amp * TALPHA;
            float af = a * q.foam;
            for (int y = y0; y <= y1; ++y) {
                float ddy = y + 0.5f - cy;
                float* t = &thickBuf[(size_t)y * TW];
                float* f = &foamBuf[(size_t)y * TW];
                for (int x = x0; x <= x1; ++x) {
                    float ddx = x + 0.5f - cx;
                    float d2 = (ddx * ddx + ddy * ddy) * inv;
                    if (d2 >= 1.0f) continue;
                    float s = fsq1m(d2);
                    t[x] += a * s;
                    if (af > 0.0f) f[x] += af * s;
                }
            }
        }
    }
}

static int filt_size_max = 0;
static void filter_depth() {
    if (bbX1 < bbX0) return;
    const float Kfs = (float)BLUR_FILTER_SIZE * (2.0f * p_radius) * 0.05f
                      * ((float)RH * 0.5f) / TAN_HALF_FOV * p_smooth;
    const int FSCAP = 24;
    const float sigd = (p_radius * BLUR_SCALE) / 3.0f;
    const float two_sigd = 2.0f * sigd * sigd;
    static float wsp[FSCAP + 1][FSCAP + 1];
    for (int fs = 1; fs <= FSCAP; ++fs) {
        float sig = (float)fs / 3.0f, inv2 = 1.0f / (2.0f * sig * sig);
        for (int t = 0; t <= fs; ++t) wsp[fs][t] = expf(-(float)(t * t) * inv2);
    }
    int fy0 = bbY0 - 1, fy1 = bbY1 + 1, fx0 = bbX0 - 1, fx1 = bbX1 + 1;
    if (fy0 < 0) fy0 = 0; if (fx0 < 0) fx0 = 0;
    if (fy1 > RH - 1) fy1 = RH - 1; if (fx1 > RW - 1) fx1 = RW - 1;

    filt_size_max = 0;
    for (int it = 0; it < FILT_ITER; ++it) {
        for (int pass = 0; pass < 2; ++pass) {
            const int stride = pass == 0 ? 1 : RW;
            for (int y = fy0; y <= fy1; ++y) {
                for (int x = fx0; x <= fx1; ++x) {
                    size_t o = (size_t)y * RW + x;
                    float c = depthBuf[o];
                    if (c >= BIG) { tmpBuf[o] = BIG; continue; }
                    int fs = (int)ceilf(Kfs / c);
                    if (fs < 1) fs = 1; if (fs > FSCAP) fs = FSCAP;
                    if (fs > filt_size_max) filt_size_max = fs;
                    const float* wr = wsp[fs];
                    int lim = pass == 0 ? x : y;
                    int ext = pass == 0 ? RW - 1 - x : RH - 1 - y;
                    float sum = c, wsum = 1.0f;
                    for (int t = 1; t <= fs; ++t) {
                        float w = wr[t];
                        for (int s = -1; s <= 1; s += 2) {
                            if (s < 0 ? t > lim : t > ext) continue;
                            float d = depthBuf[o + (size_t)(s * t * stride)];
                            if (d >= BIG) continue;
                            float rd = d - c;
                            float wd = w * fexp(-rd * rd / two_sigd);
                            sum += d * wd; wsum += wd;
                        }
                    }
                    tmpBuf[o] = sum / wsum;
                }
            }
            depthBuf.swap(tmpBuf);
        }
    }
}

static void blur_tw(std::vector<float>& a, std::vector<float>& b, int fs) {
    const float sig = (float)fs / 3.0f, inv_two_sig = 1.0f / (2.0f * sig * sig);
    float w[16];
    for (int i = 0; i <= fs && i < 16; ++i) w[i] = expf(-(float)(i * i) * inv_two_sig);
    for (int pass = 0; pass < 2; ++pass) {
        const int stride = pass == 0 ? 1 : TW;
        for (int y = 0; y < THH; ++y) for (int x = 0; x < TW; ++x) {
            size_t o = (size_t)y * TW + x;
            int lim = pass == 0 ? x : y;
            int ext = pass == 0 ? TW - 1 - x : THH - 1 - y;
            float sum = a[o], wsum = 1.0f;
            for (int t = 1; t <= fs; ++t) {
                if (t <= lim) { sum += w[t] * a[o - (size_t)(t * stride)]; wsum += w[t]; }
                if (t <= ext) { sum += w[t] * a[o + (size_t)(t * stride)]; wsum += w[t]; }
            }
            b[o] = sum / wsum;
        }
        a.swap(b);
    }
}

static inline float samp_tw(const std::vector<float>& t, int x, int y) {
    float fx = ((x + 0.5f) * RS) / TS - 0.5f, fy = ((y + 0.5f) * RS) / TS - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float ax = fx - x0, ay = fy - y0;
    if (x0 < 0) { x0 = 0; ax = 0; } if (x0 > TW - 2) { x0 = TW - 2; ax = 1; }
    if (y0 < 0) { y0 = 0; ay = 0; } if (y0 > THH - 2) { y0 = THH - 2; ay = 1; }
    const float* p = &t[(size_t)y0 * TW + x0];
    return p[0] * (1 - ax) * (1 - ay) + p[1] * ax * (1 - ay)
         + p[TW] * (1 - ax) * ay + p[TW + 1] * ax * ay;
}
static inline void eye_pos(int x, int y, float z, float& ex, float& ey, float& ez) {
    ex = (x + 0.5f - RW * 0.5f) * z / rcamF();
    ey = -(y + 0.5f - RH * 0.5f) * z / rcamF();
    ez = z;
}

// ---- 法線 → Fresnel / Beer / Blinn-Phong ----
// 出すのは色ではなく **(掛ける項, 足す項)**。合成のときに背景が決まるので。
static void shade_fluid() {
    const size_t NRS = (size_t)RW * RH;
    std::fill(fMul.begin(), fMul.begin() + NRS * 3, 1.0f);
    std::fill(fAdd.begin(), fAdd.begin() + NRS * 3, 0.0f);
    std::fill(fOff.begin(), fOff.begin() + NRS * 2, (int16_t)0);
    if (bbX1 < bbX0 || bbY1 < bbY0) return;
    int sy0 = bbY0 - 2, sy1 = bbY1 + 2, sx0 = bbX0 - 2, sx1 = bbX1 + 2;
    if (sy0 < 0) sy0 = 0; if (sx0 < 0) sx0 = 0;
    if (sy1 > RH - 1) sy1 = RH - 1; if (sx1 > RW - 1) sx1 = RW - 1;

    for (int y = sy0; y <= sy1; ++y) {
        for (int x = sx0; x <= sx1; ++x) {
            size_t o = (size_t)y * RW + x;
            float z = depthBuf[o];
            if (z >= BIG) continue;

            float zl = (x > 0)      ? depthBuf[o - 1]  : z;
            float zr = (x < RW - 1) ? depthBuf[o + 1]  : z;
            float zu = (y > 0)      ? depthBuf[o - RW] : z;
            float zd = (y < RH - 1) ? depthBuf[o + RW] : z;
            if (zl >= BIG) zl = z; if (zr >= BIG) zr = z;
            if (zu >= BIG) zu = z; if (zd >= BIG) zd = z;
            float ex, ey, ez, ax, ay, az, bx, by, bz;
            eye_pos(x, y, z, ex, ey, ez);
            float p1x, p1y, p1z, p2x, p2y, p2z;
            // ★左右・上下それぞれ **z の差が小さいほう** を採る（シルエットで法線が寝ないように）
            if (fabsf(zr - z) < fabsf(z - zl)) { eye_pos(x + 1, y, zr, p1x, p1y, p1z); ax = p1x - ex; ay = p1y - ey; az = p1z - ez; }
            else { eye_pos(x - 1, y, zl, p1x, p1y, p1z); ax = ex - p1x; ay = ey - p1y; az = ez - p1z; }
            if (fabsf(zd - z) < fabsf(z - zu)) { eye_pos(x, y + 1, zd, p2x, p2y, p2z); bx = p2x - ex; by = p2y - ey; bz = p2z - ez; }
            else { eye_pos(x, y - 1, zu, p2x, p2y, p2z); bx = ex - p2x; by = ey - p2y; bz = ez - p2z; }
            float nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
            float nl = sqrtf(nx * nx + ny * ny + nz * nz);
            if (nl < 1e-12f) { nx = 0; ny = 0; nz = -1; } else { nx /= nl; ny /= nl; nz /= nl; }
            if (nz > 0) { nx = -nx; ny = -ny; nz = -nz; }

            // 視空間法線 → ワールド
            float wy_ = cpit * ny - spit * nz;
            float cz_ = spit * ny + cpit * nz;
            float wx_ = cyaw * nx + syaw * cz_;
            float wz_ = -syaw * nx + cyaw * cz_;

            if (p_mode == 1) {
                fMul[o*3] = fMul[o*3+1] = fMul[o*3+2] = 0.0f;
                fAdd[o*3] = wx_*0.5f+0.5f; fAdd[o*3+1] = wy_*0.5f+0.5f; fAdd[o*3+2] = wz_*0.5f+0.5f;
                continue;
            }
            if (p_mode == 2) {
                float t = clampf((z - camR * 0.72f) / (camR * 0.5f), 0, 1);
                fMul[o*3] = fMul[o*3+1] = fMul[o*3+2] = 0.0f;
                fAdd[o*3] = fAdd[o*3+1] = fAdd[o*3+2] = 1 - t; continue;
            }
            if (p_mode == 3) {
                float t = clampf(samp_tw(thickBuf, x, y) * 0.5f, 0, 1);
                fMul[o*3] = fMul[o*3+1] = fMul[o*3+2] = 0.0f;
                fAdd[o*3] = t*0.35f; fAdd[o*3+1] = t*0.7f; fAdd[o*3+2] = t; continue;
            }
            if (p_mode == 4) {
                float t = clampf(samp_tw(foamBuf, x, y) * 4.0f, 0, 1);
                fMul[o*3] = fMul[o*3+1] = fMul[o*3+2] = 0.0f;
                fAdd[o*3] = fAdd[o*3+1] = fAdd[o*3+2] = t; continue;
            }

            // 視線（ワールド）と、水面のワールド位置
            float vx, vy, vz, wpx, wpy, wpz;
            {
                float wy2 = cpit * ey - spit * ez;
                float cz2 = spit * ey + cpit * ez;
                float wx2 = cyaw * ex + syaw * cz2;
                float wz2 = -syaw * ex + cyaw * cz2;
                wpx = camX + wx2; wpy = camY + wy2; wpz = camZ + wz2;
                float n2 = 1.0f / sqrtf(wx2 * wx2 + wy2 * wy2 + wz2 * wz2);
                vx = wx2 * n2; vy = wy2 * n2; vz = wz2 * n2;
            }

            float dot = vx * wx_ + vy * wy_ + vz * wz_;
            float ct = clampf(-dot, 0, 1);

            // --- 屈折。★ここが本家との一番の違い。---
            // webgpu-ocean は「屈折の先は真後ろの平らな灰」で済ませている。海面ならそれでいい。
            // ここは **逆光** で、しかも飛沫の面はあらゆる向きを向いている。真後ろを引くと
            // 飛沫まで背景の明るさになって、白いモヤになる。
            //
            // ★一度、屈折方向で手続きの背景を直接引くようにしたら、今度は
            //   **水が白い塊に見えた**。手続きの背景はなめらかなので、どの画素も
            //   だいたい同じ明るさになり、水の向こうに何も見えなくなるからだ。
            //   180cc の水はほとんど透明で、向こう側のガラスや台座が透けて見えるはず。
            //   なので「屈折の向きに **画面をずらして**、焼いてある“水を除いた絵”を引く」。
            //   ずれが小さければガラスの構造がそのまま透け、ずれが大きければ
            //   （＝飛沫のように面が暴れていれば）画面の外れの暗い所を拾って暗くなる。
            float txd, tyd, tzd;
            {
                const float eta = 1.0f / 1.333f;
                float k2 = 1.0f - eta * eta * (1.0f - ct * ct);
                if (k2 < 0.0f) { txd = vx - 2 * dot * wx_; tyd = vy - 2 * dot * wy_; tzd = vz - 2 * dot * wz_; }
                else {
                    float f2 = eta * ct - sqrtf(k2);
                    txd = eta * vx + f2 * wx_; tyd = eta * vy + f2 * wy_; tzd = eta * vz + f2 * wz_;
                }
            }
            // 水の中を進む距離。厚みバッファから逆算する（実測で 1 に対しておよそ 8 マス）。
            float thick = samp_tw(thickBuf, x, y);
            {
                float L = thick * thick2len;
                if (L > 3.0f * G_RMAX) L = 3.0f * G_RMAX;
                float sx2, sy2, dep2, ox2, oy2, od2;
                if (project(wpx + txd * L, wpy + tyd * L, wpz + tzd * L, sx2, sy2, dep2)
                 && project(wpx, wpy, wpz, ox2, oy2, od2)) {
                    int dxp = (int)lrintf(sx2 - ox2), dyp = (int)lrintf(sy2 - oy2);
                    if (dxp < -900) dxp = -900; if (dxp > 900) dxp = 900;
                    if (dyp < -900) dyp = -900; if (dyp > 900) dyp = 900;
                    fOff[o*2] = (int16_t)dxp; fOff[o*2+1] = (int16_t)dyp;
                }
            }

            // --- Beer-Lambert。光路長を **mm に直してから** 実測の吸収係数を掛ける ---
            float pathMM = thick * thick2len * MM_PER_CELL * p_absorb;
            float trR = fexp(-ABS_MM[0] * pathMM);
            float trG = fexp(-ABS_MM[1] * pathMM);
            float trB = fexp(-ABS_MM[2] * pathMM);

            // --- 反射（この場面の「空」は背景そのもの）---
            float rxv = vx - 2 * dot * wx_, ryv = vy - 2 * dot * wy_, rzv = vz - 2 * dot * wz_;
            float sr, sg, sb; scene_color(wpx, wpy, wpz, rxv, ryv, rzv, sr, sg, sb);

            // --- Fresnel（Schlick, F0 = 0.02。本家と同じ）---
            float u = 1.0f - ct, u2 = u * u;
            float F = 0.02f + 0.98f * (u2 * u2 * u);

            // --- 泡。気泡を巻き込んだ所は透過を潰して白く散らす ---
            float fo = clampf(samp_tw(foamBuf, x, y) * 3.4f * p_foam, 0, 1);
            fo *= fo * (3.0f - 2.0f * fo);
            float amb = 0.30f + 0.55f * clampf((sr + sg + sb) * 0.333f, 0, 1);

            // 掛ける項（＝後ろの絵の透け方）と足す項（＝反射・泡・鏡面）に分ける。
            // 輪郭では双一次で fMul→1 / fAdd→0 に落ちて、そのままアルファ合成になる。
            float km = (1 - F) * (1 - fo);
            fMul[o*3+0] = trR * km; fMul[o*3+1] = trG * km; fMul[o*3+2] = trB * km;

            float addR = sr * F + fo * (1 - F) * amb * 0.92f;
            float addG = sg * F + fo * (1 - F) * amb * 0.95f;
            float addB = sb * F + fo * (1 - F) * amb * 1.00f;

            // --- Blinn-Phong。lightDir はワールドの発光方向（＝逆光）---
            float lx = -gsx, ly = -0.25f, lz = -gsz;
            float ll = 1.0f / sqrtf(lx * lx + ly * ly + lz * lz);
            lx *= ll; ly *= ll; lz *= ll;
            float hx2 = lx - vx, hy2 = ly - vy, hz2 = lz - vz;
            float hl = 1.0f / sqrtf(hx2 * hx2 + hy2 * hy2 + hz2 * hz2 + 1e-9f);
            float sp = clampf((hx2 * wx_ + hy2 * wy_ + hz2 * wz_) * hl, 0, 1);
            float s2 = sp * sp; s2 *= s2; s2 *= s2; s2 *= s2;
            s2 *= s2; s2 *= s2; s2 *= s2; s2 *= s2;                  // sp^256
            addR += s2; addG += s2; addB += s2;

            fAdd[o*3+0] = addR; fAdd[o*3+1] = addG; fAdd[o*3+2] = addB;
        }
    }
}

// 流体を full-res 座標で読む。掛ける項・足す項は双一次、深度は最近傍4点の最小。
static inline float fluid_tap(float fx, float fy, float* mul, float* add, int* ox, int* oy) {
    int x0 = (int)floorf(fx - 0.5f), y0 = (int)floorf(fy - 0.5f);
    float ax = fx - 0.5f - x0, ay = fy - 0.5f - y0;
    if (x0 < 0) { x0 = 0; ax = 0; } if (x0 > RW - 2) { x0 = RW - 2; ax = 1; }
    if (y0 < 0) { y0 = 0; ay = 0; } if (y0 > RH - 2) { y0 = RH - 2; ay = 1; }
    size_t i00 = (size_t)y0 * RW + x0, i01 = i00 + 1, i10 = i00 + RW, i11 = i10 + 1;
    float w00 = (1 - ax) * (1 - ay), w01 = ax * (1 - ay), w10 = (1 - ax) * ay, w11 = ax * ay;
    for (int c = 0; c < 3; ++c) {
        mul[c] = fMul[i00*3+c]*w00 + fMul[i01*3+c]*w01 + fMul[i10*3+c]*w10 + fMul[i11*3+c]*w11;
        add[c] = fAdd[i00*3+c]*w00 + fAdd[i01*3+c]*w01 + fAdd[i10*3+c]*w10 + fAdd[i11*3+c]*w11;
    }
    float z = depthBuf[i00];
    if (depthBuf[i01] < z) z = depthBuf[i01];
    if (depthBuf[i10] < z) z = depthBuf[i10];
    if (depthBuf[i11] < z) z = depthBuf[i11];
    size_t nn = (ax < 0.5f ? (ay < 0.5f ? i00 : i10) : (ay < 0.5f ? i01 : i11));
    *ox = fOff[nn*2]; *oy = fOff[nn*2+1];
    return z;
}

// ================================================================ 合成
// 背景とガラスを1枚に焼き込む（＝水を除いた絵）。
// 水の屈折先はこれを画面上でずらして引くので、水の向こうにガラスや台座が透ける。
static void bake_no_fluid() {
    const size_t NP = (size_t)FW * FH;
    noFluid.assign(NP, 0);
    for (int y = 0; y < FH; ++y)
        for (int x = 0; x < FW; ++x) {
            size_t o = (size_t)y * FW + x;
            float br, bg, bb; unpackc(bgClean[o], br, bg, bb, 1.0f);
            int gc = gCov[o];
            if (gc) {
                float ir, ig, ib; unpackc(gBackP[o], ir, ig, ib, BACK_SCALE);
                float ar, ag, ab, mr, mg, mb;
                unpackc(gAddP[o], ar, ag, ab, ADD_SCALE);
                unpackc(gMulP[o], mr, mg, mb, 1.0f);
                float t = gc * (1.0f / 255.0f);
                br += (ar + mr * ir - br) * t;
                bg += (ag + mg * ig - bg) * t;
                bb += (ab + mb * ib - bb) * t;
            }
            noFluid[o] = packc(br, bg, bb, 1.0f);
            int gn = grain_at(x, y);
            bgOut[o] = rgb(cl255(clampf(br, 0, 1) * 255 + gn),
                           cl255(clampf(bg, 0, 1) * 255 + gn),
                           cl255(clampf(bb, 0, 1) * 255 + gn));
        }
}

// 「そこにあるガラス越しの背景」を拾う。ガラスの外なら素の背景。
static inline void sample_behind(int x, int y, float& r, float& g, float& b) {
    if (x < 0) x = 0; if (x > FW - 1) x = FW - 1;
    if (y < 0) y = 0; if (y > FH - 1) y = FH - 1;
    size_t o = (size_t)y * FW + x;
    if (gCov[o]) unpackc(gBackP[o], r, g, b, BACK_SCALE);
    else         unpackc(bgClean[o], r, g, b, 1.0f);
}

// 屈折先を拾う。画面の外に出たら端で止める（＝そこは暗い背景なので都合がよい）。
static inline void sample_no_fluid(int x, int y, float& r, float& g, float& b) {
    if (x < 0) x = 0; if (x > FW - 1) x = FW - 1;
    if (y < 0) y = 0; if (y > FH - 1) y = FH - 1;
    unpackc(noFluid[(size_t)y * FW + x], r, g, b, 1.0f);
}

static void composite() {
    memcpy(px.data(), bgOut.data(), (size_t)FW * FH * 4);
    // 触る必要のある矩形 = ガラス ∪ 流体
    int x0 = FW, x1 = -1, y0 = FH, y1 = -1;
    if (gbX1 >= gbX0) { x0 = gbX0; x1 = gbX1; y0 = gbY0; y1 = gbY1; }
    if (bbX1 >= bbX0) {
        int a0 = bbX0 * RS - RS - 2, a1 = bbX1 * RS + RS + 2;
        int b0 = bbY0 * RS - RS - 2, b1 = bbY1 * RS + RS + 2;
        if (a0 < x0) x0 = a0; if (a1 > x1) x1 = a1;
        if (b0 < y0) y0 = b0; if (b1 > y1) y1 = b1;
    }
    if (x1 < x0) return;
    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
    if (x1 > FW - 1) x1 = FW - 1; if (y1 > FH - 1) y1 = FH - 1;
    const float invRS = 1.0f / RS;
    const bool glassOnly = (p_mode == 6);

    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            size_t o = (size_t)y * FW + x;
            float br, bg, bb; unpackc(bgClean[o], br, bg, bb, 1.0f);
            float baseR = br, baseG = bg, baseB = bb;
            float gd = BIG;
            int gc = gCov[o];
            if (gc) {
                gd = gDep[o];
                float ir, ig, ib; unpackc(gBackP[o], ir, ig, ib, BACK_SCALE);
                // ★キャビティを通らなかった画素（＝台座を抜けた光線）でも、ずらさずに
                //   一度は水を探す。そうしないと、見下ろしたときに台座に重なる部分の
                //   水がごっそり抜けて、底に丸い穴が空いたように見える。
                if (!glassOnly) {
                    int ofx = gCav[o] ? gOff[o*2] : 0, ofy = gCav[o] ? gOff[o*2+1] : 0;
                    float sx = (x + 0.5f + ofx) * invRS, sy = (y + 0.5f + ofy) * invRS;
                    if (sx > 0 && sy > 0 && sx < RW && sy < RH) {
                        float m[3], a[3]; int fx2, fy2;
                        float fz = fluid_tap(sx, sy, m, a, &fx2, &fy2);
                        if (fz < BIG && fz > gd) {
                            // ★水の向こうは「ガラス越しの背景 gBack」を屈折ぶんずらして拾う。
                            //   ここで noFluid（背景＋ガラス）を拾うと、手前のガラスを
                            //   **二重に掛けて** しまって水が白くぼやける。
                            //   手前のガラスはこのあと gAdd/gMul で1回だけ掛かる。
                            float nr, ng, nb;
                            sample_behind(x + ofx + fx2, y + ofy + fy2, nr, ng, nb);
                            ir = a[0] + m[0] * nr; ig = a[1] + m[1] * ng; ib = a[2] + m[2] * nb;
                        }
                    }
                }
                float ar, ag, ab, mr, mg, mb;
                unpackc(gAddP[o], ar, ag, ab, ADD_SCALE);
                unpackc(gMulP[o], mr, mg, mb, 1.0f);
                float cr = ar + mr * ir, cg = ag + mg * ig, cb = ab + mb * ib;
                float t = gc * (1.0f / 255.0f);
                baseR = br + (cr - br) * t; baseG = bg + (cg - bg) * t; baseB = bb + (cb - bb) * t;
            }
            if (!glassOnly) {
                float m[3], a[3]; int fx2, fy2;
                float fz = fluid_tap((x + 0.5f) * invRS, (y + 0.5f) * invRS, m, a, &fx2, &fy2);
                if (fz < BIG && fz < gd) {
                    float nr, ng, nb;
                    if (fx2 | fy2) sample_no_fluid(x + fx2, y + fy2, nr, ng, nb);
                    else { nr = baseR; ng = baseG; nb = baseB; }
                    baseR = a[0] + m[0] * nr; baseG = a[1] + m[1] * ng; baseB = a[2] + m[2] * nb;
                }
            }
            int gn = grain_at(x, y);
            px[o] = rgb(cl255(clampf(baseR, 0, 1) * 255 + gn),
                        cl255(clampf(baseG, 0, 1) * 255 + gn),
                        cl255(clampf(baseB, 0, 1) * 255 + gn));
        }
    }
}

static void draw_points() {
    memcpy(px.data(), bgOut.data(), (size_t)FW * FH * 4);
    for (const Par& q : pars) {
        float sx, sy, dep;
        if (!project(q.x, q.y, q.z, sx, sy, dep)) continue;
        int ix = (int)sx, iy = (int)sy;
        if (ix < 0 || iy < 0 || ix >= FW || iy >= FH) continue;
        float t = clampf(q.foam, 0, 1);
        px[(size_t)iy * FW + ix] = rgb((int)(90 + 165 * t), (int)(150 + 105 * t), 240);
    }
}

static double tSim = 0, tDepth = 0, tFilt = 0, tShade = 0, tComp = 0;
static inline double nowms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}
static void render_frame() {
    if (bakeDirty) bake_all();
    if (p_mode == 5) { draw_points(); return; }
    double a = nowms(); pass_depth();
    double b = nowms(); filter_depth(); blur_tw(thickBuf, thickTmp, 6); blur_tw(foamBuf, foamTmp, 5);
    double c = nowms(); shade_fluid();
    double d = nowms(); composite();
    tDepth += b - a; tFilt += c - b; tShade += d - c; tComp += nowms() - d;
}

// ================================================================ 場面
static void settle(int substeps) {
    float keep = DYN_VISC, keepDT = DT, keepWS = wallWS;
    DYN_VISC = 1.5f;
    DT = stable_dt(0.0f, 0.0f);          // 速度は 0 から始まるので音速だけで決まる
    cDamp = (C_TAU > 0.0f) ? expf(-(DT * MS_PER_TU * 1e-3f) / C_TAU) : 1.0f;
    wallWS = WALL_K * GRAV * DT;
    for (int i = 0; i < substeps; ++i) {
        step_once();
        // 途中で速くなったら刻み直す
        float dtn = stable_dt(sqrtf(vmax2Cur), shearMaxCur);
        if (dtn < DT) { DT = dtn; wallWS = WALL_K * GRAV * DT; }
        vmax2Cur = 0.0f; shearMaxCur = 0.0f;
    }
    DYN_VISC = keep; DT = keepDT; wallWS = keepWS;
    for (Par& q : pars) { q.vx = q.vy = q.vz = 0.0f; q.foam = 0.0f; for (int i = 0; i < 9; ++i) q.C[i] = 0.0f; }
}
// 水位 frac までキャビティを埋める
static void prefill(float frac) {
    pars.clear();
    if (frac <= 0.001f) return;
    float y0 = g_floorY(), yTop = y0 + frac * (g_rimY() - y0);
    for (float j = y0 + 0.4f; j < yTop && (int)pars.size() < maxN; j += SPACING) {
        float R = prof_Ri(j) - 0.6f;
        for (float i = -R; i <= R && (int)pars.size() < maxN; i += SPACING)
            for (float k = -R; k <= R && (int)pars.size() < maxN; k += SPACING) {
                if (i * i + k * k > R * R) continue;
                float jit = SPACING * rnd();
                Par q{};
                q.x = G_CX + i + jit; q.y = j + jit; q.z = G_CZ + k + jit;
                pars.push_back(q);
            }
    }
    settle(400);
}

// ================================================================ ABI
extern "C" {

KEEP void sim_reset();
KEEP int sim_w() { return FW; }
KEEP int sim_h() { return FH; }

static int p_scene = 0;

static void set_level(int lv) {
    if (lv < 0) lv = 0; if (lv > 6) lv = 6;
    p_level = lv;
    G_RMAX = LV_RMAX[lv];
    G_H    = 3.30f * G_RMAX;
    G_INVH = 1.0f / G_H;
    G_WTOP = 0.055f * G_RMAX;
    G_FLOOR= 0.135f * G_H;
    G_Y0   = 2.0f;
    GX = GZ = (int)ceilf(2.0f * G_RMAX) + 5;
    GY = (int)ceilf(G_Y0 + 1.22f * G_H) + 3;
    G_CX = GX * 0.5f; G_CZ = GZ * 0.5f;
    G_YS0 = G_Y0 + G_FLOOR * 0.5f;
    G_YS1 = G_Y0 + G_H - 0.5f * prof_w(G_Y0 + G_H);
    // パント: 高さ 0.42·台座厚、口径 0.74·底半径 の球冠。球の半径は (a²+h²)/(2h)。
    { float a = 0.74f * prof_Ro(G_Y0), h = 0.42f * G_FLOOR;
      PUNT_R = (a * a + h * h) / (2.0f * h); PUNT_CY = G_Y0 - h + PUNT_R; }
    // ★時間刻みも相似則で。長さが s 倍なら速度は √s 倍になるので、
    //   dt をそのままにすると 1 ステップで進むマス数が増えて MPM が破綻する。
    //   dt を 1/√s、サブステップを s 倍にすると、1フレームで進む「見た目の時間」が
    //   どのレベルでも同じになる（＝同じフレーム番号で同じ絵になる）。
    { float T = sqrtf(G_RMAX / 13.5f);
      DT = 0.20f / T;
      SUBSTEP = (int)ceilf(2.0f * T * T); if (SUBSTEP < 1) SUBSTEP = 1; }
    camR  = 3.38f * G_H;
    // 背景シリンダはカメラより外に置く（カメラが中に入っているほうが素直）。
    BK_R  = 4.20f * G_H;
    GLOW_Y = G_Y0 + 0.60f * G_H;
    // ★写真の減り方から逆算した芯の σ（背景シリンダ上の距離に直したもの）。
    // 画面上 350px（960 幅）を、背景シリンダまでの距離 (camR + BK_R) でワールドに直す。
    { float sx = 1.760f * G_H, sy = 1.760f * G_H; GLOW_ISX = 1.0f / (sx * sx); GLOW_ISY = 1.0f / (sy * sy); }
    maxN = (int)(cav_volume_to(g_rimY()) * REST_DENS * 1.06f);
    calc_scale();
}

KEEP void sim_reset() {
    grid.assign((size_t)GX * GY * GZ * 4, 0.0f);
    nrmGrid.assign((size_t)GX * GY * GZ * 4, 0.0f);
    build_wall_lut();
    calc_scale();
    setup_camera();
    pourPhase = 0.0f;
    p_pouring = (p_scene != 2);
    if (p_scene == 1) prefill(p_fill * 0.55f);
    else if (p_scene == 2) prefill(p_fill);
    else pars.clear();
    update_volume();
    bakeDirty = true;
    frameNo = 0;
}

KEEP int sim_init(int seed, int threads) {
    if (seed == 0) {
        uint64_t t = (uint64_t)std::chrono::system_clock::now().time_since_epoch().count();
        seed = (int)(t ^ (t >> 32));
    }
    rng = (uint32_t)seed | 1u;
    for (int i = 0; i < 8; ++i) rnd();
    build_luts();
    build_grain();
    // スレッド数。0 を渡すと自動で決める。
    // ★実測では 3〜4 で頭打ちになる（1粒子あたり 27 節点を触るので帯域律速）。
    //   効率コアまで使っても伸びないし、ブラウザには合成用に1本残したい。
    //   なので「論理コアの半分、上限 4」を既定にする。
    if (threads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        int n = hc ? (int)hc : 1;
        n = n > 2 ? n / 2 : 1;
        if (n > 4) n = 4;
        threads = n;
    }
    par_init(threads);
    px.assign((size_t)FW * FH, 0);
    depthBuf.assign((size_t)FW * FH, BIG);
    tmpBuf.assign((size_t)FW * FH, 0.0f);
    thickBuf.assign((size_t)TW * THH, 0.0f);
    thickTmp.assign((size_t)TW * THH, 0.0f);
    foamBuf.assign((size_t)TW * THH, 0.0f);
    foamTmp.assign((size_t)TW * THH, 0.0f);
    fMul.assign((size_t)FW * FH * 3, 1.0f);
    fAdd.assign((size_t)FW * FH * 3, 0.0f);
    fOff.assign((size_t)FW * FH * 2, 0);
    set_level(p_level);
    sim_reset();
    return 1;
}

KEEP void sim_set(int id, double v) {
    switch (id) {
    case 0: STIFFNESS = (float)v; break;
    case 1: GRAV = (float)v; calc_scale(); break;
    case 2: SUBSTEP = (int)(v + 0.5); break;
    case 3: camAz = (float)v * 0.0174532925f; setup_camera(); bakeDirty = true; break;
    case 4: camEl = (float)v * 0.0174532925f; setup_camera(); bakeDirty = true; break;
    case 5: camR = (float)v; setup_camera(); bakeDirty = true; break;
    case 6: p_radius = (float)v; break;
    case 7: p_absorb = (float)v; break;
    case 8: p_smooth = (float)v; break;
    case 9: p_mode = (int)(v + 0.5); break;
    case 10: { int lv = (int)(v + 0.5); if (lv != p_level) { set_level(lv); sim_reset(); } break; }
    case 11: p_visc = clampf((float)v, 0.0f, 20.0f); calc_scale(); break;
    case 12: p_flow  = clampf((float)v, 1.0f, 300.0f); break;
    case 18: p_spout = clampf((float)v, 0.15f, 4.0f); break;
    case 19: p_tilt  = clampf((float)v, -45.0f, 45.0f); break;
    case 20: p_tension = clampf((float)v, 0.0f, 6.0f); calc_tension(); break;
    case 21: p_wobble  = clampf((float)v, 0.0f, 12.0f); break;
    case 22: p_wallfric = clampf((float)v, 0.0f, 20.0f); calc_scale(); break;
    case 23: break;   // スレッド数は sim_init の第2引数で決める（途中変更は不可）
    case 13: p_hud = v > 0.5 ? 1 : 0; break;
    case 14: set_rs((int)(v + 0.5)); break;
    case 15: p_fill = clampf((float)v, 0.0f, 0.95f); break;
    case 16: p_pouring = v > 0.5; break;
    case 17: p_foam = (float)v; break;
    default: break;
    }
}

KEEP void sim_action(int id) {
    if (id >= 0 && id <= 2) { p_scene = id; sim_reset(); }
    else if (id == 3) { pars.clear(); update_volume(); }        // 空にする
}

KEEP double sim_get(int id) {
    switch (id) {
    case 0: return (double)pars.size();
    case 1: return (double)frameNo;
    case 2: return (double)p_level;
    case 3: return (double)waterLevel;
    case 4: return (double)maxN;
    case 5: return (double)camR;
    case 6: return (double)(p_pouring && waterLevel < p_fill ? 1 : 0);
    case 7: return tBake;
    case 8: return (double)lastNS;
    case 17: return (double)NTHREAD;   // レベルを変えると C 側で引き直すので JS から読み戻す
    // ---- 物理スケール（HUD と自己テスト用）----
    case 9:  return (double)MM_PER_CELL;                       // 1マス [mm]
    case 10: return (double)MS_PER_TU;                         // 1tu [ms]
    case 11: return (double)(GLASS_CC * cav_volume_to(g_floorY() + waterLevel * (g_rimY() - g_floorY()))
                             / cav_volume_to(g_rimY()));       // 入っている水 [cc]
    case 12: return (double)GLASS_CC;                          // グラスの容量 [cc]
    case 13: return (double)(SUBSTEP * DT * MS_PER_TU);        // 1コマで進む物理時間 [ms]
    case 14: return (double)(G_H * MM_PER_CELL);               // グラスの高さ [mm]
    case 15: return (double)(2.0f * G_RMAX * MM_PER_CELL);     // 外径 [mm]
    case 16: return (double)(2.0f * sqrtf(((p_flow*1000.0f)/(p_spout*1000.0f)) / 3.14159265f)); // 注ぎ口の直径 [mm]
    default: return 0;
    }
}

// 画面をクリックしたら、そこの水を叩く。
KEEP void sim_click(double fx, double fy) {
    int x = (int)(fx / RS), y = (int)(fy / RS);
    if (x < 0 || y < 0 || x >= RW || y >= RH) return;
    float z = depthBuf[(size_t)y * RW + x];
    if (z >= BIG) return;
    float ex, ey, ez; eye_pos(x, y, z, ex, ey, ez);
    float wy_ = cpit * ey - spit * ez, cz_ = spit * ey + cpit * ez;
    float wx_ = cyaw * ex + syaw * cz_, wz_ = -syaw * ex + cyaw * cz_;
    float px_ = camX + wx_, py_ = camY + wy_, pz_ = camZ + wz_;
    float dirx, diry, dirz; ray_full((float)fx, (float)fy, dirx, diry, dirz);
    const float R = 0.55f * G_RMAX, S = 7.0f;
    for (Par& q : pars) {
        float dx = q.x - px_, dy = q.y - py_, dz = q.z - pz_;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > R * R) continue;
        float w = 1.0f - sqrtf(d2) / R;
        q.vx += S * w * dirx; q.vy += S * w * diry; q.vz += S * w * dirz;
    }
}

KEEP void sim_step(int n) {
    double a = nowms();
    for (int f = 0; f < n; ++f) {
        if ((frameNo & 7) == 0) sort_particles();

        // ★サブステップの刻み幅を **実際の速度から** 決め直す。
        //   dt を固定にしたまま流量を上げると、着水の衝撃で速度だけが上がって
        //   1サブステップで何マスも飛び、そこから発散する（流量 150 cc/s で
        //   vmax が 34 マス/tu ＝ 8.3 m/s まで飛んで「爆発」した）。
        //   1フレームで進める物理時間 TF は変えずに、刻む回数だけ増やす。
        //   （変形速度 |C| だけで判定したくなるが、移流の縛りを外すと
        //     「粒子が飛ぶ → 変形が増える → もっと刻む」の輪が回って
        //     サブステップが 27 まで膨らんだ。移流の縛りは残す。）
        //     変形     dt·|C|max < 0.60
        //     音速     dt·c      < 0.85 マス
        //     移流     dt·vmax   < 1.5 マス（すり抜け止め）
        //     表面張力 dt        < √(ρ·Δx³/2πγ)
        const float TF = SUBSTEP * DT;
        float dtMax = stable_dt(vmaxLast, shearMaxLast);
        int ns = (int)ceilf(TF / dtMax);
        if (ns < SUBSTEP) ns = SUBSTEP;
        if (ns > 32) ns = 32;
        lastNS = ns;

        const float dtSave = DT;
        DT = TF / ns;
        wallWS    = WALL_K * GRAV * DT;
        foamDecay = expf(-(DT * MS_PER_TU * 1e-3f) / FOAM_TAU);
        { float rate = sqrtf(WATER_NU * (6.2831853f * SLOSH_HZ) * 0.5f) / (MM_PER_CELL * 1e-3f);
          wallFric = 1.0f - expf(-rate * p_wallfric * (DT * MS_PER_TU * 1e-3f)); }
        cDamp = (C_TAU > 0.0f) ? expf(-(DT * MS_PER_TU * 1e-3f) / C_TAU) : 1.0f;
        vmax2Cur = 0.0f; shearMaxCur = 0.0f;
        for (int s = 0; s < ns; ++s) { emit_pour(DT); step_once(); }
        DT = dtSave;
        wallWS    = WALL_K * GRAV * DT;
        foamDecay = expf(-(DT * MS_PER_TU * 1e-3f) / FOAM_TAU);
        vmaxLast = sqrtf(vmax2Cur); shearMaxLast = shearMaxCur;

        if ((frameNo & 3) == 1) reap();
        frameNo++;
    }
    update_volume();
    tSim += nowms() - a;
    render_frame();
}

KEEP uint32_t* sim_render() {
    if (p_hud) {
        char buf[192];
        Olivec_Canvas oc = olivec_canvas(px.data(), FW, FH, FW);
        snprintf(buf, sizeof buf, "GLASS %.0fcc (%.0fx%.0fmm)  water %.0fcc  pour %.0fcc/s %.2fm/s d%.1fmm  1cell=%.2fmm 1frame=%.1fms",
                 GLASS_CC, 2.0f * G_RMAX * MM_PER_CELL, G_H * MM_PER_CELL,
                 (float)sim_get(11), p_flow, p_spout, (float)sim_get(16),
                 MM_PER_CELL, SUBSTEP * DT * MS_PER_TU);
        olivec_text(oc, buf, 14, 12, olivec_default_font, 2, rgb(150, 170, 205));
    }
    return px.data();
}

}  // extern "C"

// ================================================================ ネイティブ自己テスト
#ifndef __EMSCRIPTEN__
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>
int main(int argc, char** argv) {
    int frames = argc > 1 ? atoi(argv[1]) : 200;
    const char* out = argc > 2 ? argv[2] : "glass.png";
    if (const char* e = getenv("LEVEL")) p_level = atoi(e);
    if (const char* e = getenv("SCENE")) p_scene = atoi(e);
    if (const char* e = getenv("FILL"))  p_fill = (float)atof(e);
    { const char* e = getenv("THREADS"); sim_init(12345, e ? atoi(e) : 0); }
    if (const char* e = getenv("SUB"))    sim_set(2, atof(e));
    if (const char* e = getenv("STIFF"))  sim_set(0, atof(e));
    if (const char* e = getenv("FILLV"))  sim_set(15, atof(e));
    if (const char* e = getenv("AZ"))     sim_set(3, atof(e));
    if (const char* e = getenv("EL"))     sim_set(4, atof(e));
    if (const char* e = getenv("DIST"))   sim_set(5, atof(e));
    if (const char* e = getenv("RADIUS")) sim_set(6, atof(e));
    if (const char* e = getenv("ABSORB")) sim_set(7, atof(e));
    if (const char* e = getenv("SMOOTH")) sim_set(8, atof(e));
    if (const char* e = getenv("MODE"))   sim_set(9, atof(e));
    if (const char* e = getenv("VISC"))   sim_set(11, atof(e));
    if (const char* e = getenv("WOB"))    sim_set(21, atof(e));
    if (const char* e = getenv("CFL"))    CFL_ADV = (float)atof(e);
    if (const char* e = getenv("CFLD"))   CFL_DEF = (float)atof(e);
    if (const char* e = getenv("CTAU"))   C_TAU = (float)atof(e);

    if (const char* e = getenv("FLOW"))   sim_set(12, atof(e));
    if (const char* e = getenv("SPOUT"))  sim_set(18, atof(e));
    if (const char* e = getenv("TILT"))   sim_set(19, atof(e));
    if (const char* e = getenv("TENS"))  sim_set(20, atof(e));
    if (const char* e = getenv("RS"))     sim_set(14, atof(e));
    if (const char* e = getenv("FOAM"))   sim_set(17, atof(e));
    if (const char* e = getenv("HUD"))    sim_set(13, atof(e));
    int nstep = 1;
    if (const char* e = getenv("NSTEP")) nstep = atoi(e);
    if (nstep < 1) nstep = 1;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < frames; ++i) sim_step(nstep);
    // 注ぐのをやめてからの静まり方を測る（波が収まるか）
    if (const char* e = getenv("SETTLE")) {
        int ns2 = atoi(e);
        p_pouring = false;
        printf("     --- 注ぐのを止めてからの静まり方 ---\n");
        for (int i = 0; i <= ns2; ++i) {
            if (i) sim_step(1);
            if (i % (ns2 / 8 ? ns2 / 8 : 1) == 0) {
                double sum = 0; for (const Par& q : pars) sum += sqrtf(q.vx*q.vx + q.vy*q.vy + q.vz*q.vz);
                double mean = pars.size() ? sum / pars.size() : 0;
                printf("       t=%5.2f s   平均速度 %6.1f mm/s   最大 %6.1f mm/s\n",
                       i * SUBSTEP * DT * MS_PER_TU * 1e-3, mean * MM_PER_CELL / MS_PER_TU * 1000.0,
                       vmaxLast * MM_PER_CELL / MS_PER_TU * 1000.0);
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = frames ? std::chrono::duration<double, std::milli>(t1 - t0).count() / frames : 0;
    sim_render();
    std::vector<uint8_t> b((size_t)FW * FH * 3);
    for (int i = 0; i < FW * FH; ++i) {
        uint32_t c = px[i];
        b[(size_t)i*3+0] = c & 0xFF; b[(size_t)i*3+1] = (c >> 8) & 0xFF; b[(size_t)i*3+2] = (c >> 16) & 0xFF;
    }
    stbi_write_png(out, FW, FH, 3, b.data(), FW * 3);
    par_shutdown();
    double ds = 0, dmin = 1e9, dmax = -1e9, vmax = 0, fmax = 0;
    for (const Par& q : pars) {
        ds += q.dens; if (q.dens < dmin) dmin = q.dens; if (q.dens > dmax) dmax = q.dens;
        float v = sqrtf(q.vx*q.vx + q.vy*q.vy + q.vz*q.vz); if (v > vmax) vmax = v;
        if (q.foam > fmax) fmax = q.foam;
    }
    size_t n = pars.size() ? pars.size() : 1;
    printf("%s  particles=%zu/%d  %.1f ms/frame (%d substeps, vmax %.1f)  grid %dx%dx%d\n",
           out, pars.size(), maxN, ms, lastNS, vmaxLast, GX, GY, GZ);
    printf("     glass: %.0f cc  %.0f x %.0f mm  |  1cell = %.3f mm   1tu = %.2f ms   1substep = %.2f ms   1frame = %.2f ms\n",
           GLASS_CC, 2.0f * G_RMAX * MM_PER_CELL, G_H * MM_PER_CELL,
           MM_PER_CELL, MS_PER_TU, DT * MS_PER_TU, SUBSTEP * DT * MS_PER_TU);
    float convNu = (MM_PER_CELL*1e-3f)*(MM_PER_CELL*1e-3f)/(MS_PER_TU*1e-3f);
    printf("     water: nu=%.3e m2/s (real 1.004e-6)  sigma -> capillary %.2f cells (%.2f mm)  gamma=%.2f\n",
           (DYN_VISC/REST_DENS)*convNu, sqrtf(WATER_SIGMA/(WATER_RHO*G_MS2))*1000.0f/MM_PER_CELL,
           sqrtf(WATER_SIGMA/(WATER_RHO*G_MS2))*1000.0f, gammaSim);
    printf("     cfl  : vmax %.2f  shearmax %.2f  -> substeps %d\n", vmaxLast, shearMaxLast, lastNS);
    printf("     misc : sound %.2f m/s (real 1480)  foam>%.0f 1/s tau=%.2fs  wall %.2f  thick->len x%.2f\n",
           sqrtf(5.0f*STIFFNESS/REST_DENS)*MM_PER_CELL/MS_PER_TU, foamShear/(MS_PER_TU*1e-3f),
           FOAM_TAU, wallWS, thick2len);
    printf("     pour : %.0f cc/s  %.2f m/s  spout d=%.1f mm  |  water %.0f cc  (%.0f%% of height)  |  sim %.2f s\n",
           p_flow, p_spout, (float)sim_get(16), (float)sim_get(11), waterLevel * 100.0f,
           frames * SUBSTEP * DT * MS_PER_TU * 0.001f);
    printf("     density mean=%.2f min=%.2f max=%.2f (rest %.1f) | vmax=%.2f foammax=%.2f | water %.0f%% | filt<=%d px\n",
           ds / n, dmin, dmax, REST_DENS, vmax, fmax, waterLevel * 100.0f, filt_size_max);
    printf("     naiwake/frame: MPM %.1f  depth %.1f  filter %.1f  shade %.1f  composite %.1f ms  drawn %ld\n",
           tSim / (frames?frames:1), tDepth / (frames?frames:1), tFilt / (frames?frames:1),
           tShade / (frames?frames:1), tComp / (frames?frames:1), dbgDrawn);
    return 0;
}
#endif
