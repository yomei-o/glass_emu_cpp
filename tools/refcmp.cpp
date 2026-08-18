// refcmp — 目標写真と自分のレンダリングを、同じ点で **数値で** 比べる。
//
// 背景を「それっぽい青紫」で置くのはやめて、写真の画素を読んで合わせるための道具。
// これが無いと目で見て調整することになり、まず合わない（実際に一度、
// ガラス越しの画素を背景だと思って混ぜて、発光の当てはめを間違えた）。
//
//   clang++ -O2 -std=c++17 -I. tools/refcmp.cpp -o /tmp/refcmp
//   ./glass_test 1 /tmp/mine.png                    # MODE=6 でも可
//   /tmp/refcmp assets/ref_photo.jpg /tmp/mine.png [/tmp/side.png]
//
// 出すもの:
//   1) 標本点の比較表と平均絶対差   ← 調整のたびにこの1数字を見る
//   2) 発光の減り方（横・縦の断面） ← σ と振幅を当てはめるための生データ
//   3) 上下に並べた比較画像（任意） ← 数字で見えない歪みはこれで
//
// ★標本点は **すべてグラスの外側**。ガラス越しの画素を混ぜてはいけない。
//   ガラスは光を散らすので、そこだけ見ると「広い裾がある」ように見えて、
//   正規分布1本で足りるところを2本だと誤診する。
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

struct Img {
    int w = 0, h = 0;
    std::vector<unsigned char> p;      // RGB
    bool load(const char* f) {
        int n; unsigned char* d = stbi_load(f, &w, &h, &n, 3);
        if (!d) { fprintf(stderr, "refcmp: %s を読めない\n", f); return false; }
        p.assign(d, d + (size_t)w * h * 3); stbi_image_free(d); return true;
    }
    // 双一次で読む（写真とレンダリングで大きさが違うため）
    void at(float fx, float fy, float* o) const {
        if (fx < 0) fx = 0; if (fy < 0) fy = 0;
        if (fx > w - 1.001f) fx = w - 1.001f;
        if (fy > h - 1.001f) fy = h - 1.001f;
        int x0 = (int)fx, y0 = (int)fy;
        float ax = fx - x0, ay = fy - y0;
        for (int c = 0; c < 3; ++c) {
            const unsigned char* q = &p[((size_t)y0 * w + x0) * 3 + c];
            o[c] = q[0] * (1 - ax) * (1 - ay) + q[3] * ax * (1 - ay)
                 + q[(size_t)w * 3] * (1 - ax) * ay + q[(size_t)w * 3 + 3] * ax * ay;
        }
    }
};

// 写真 (768x432) の座標。★どれもグラスの外。
// グラスは x=268..492 / y=38..400 を占めるので、そこは絶対に踏まない。
struct Pt { int x, y; const char* name; };
static const Pt PTS[] = {
    {   8,   8, "四隅 左上" },      { 759,   8, "四隅 右上" },
    { 200,   5, "左 上端" },        { 200,  95, "左 上" },
    { 200, 185, "左 発光の高さ" },  { 200, 275, "左 下" },
    { 200, 365, "左 下端" },
    {   5, 216, "左端 中央" },      { 725, 150, "右端" },
    {  65, 150, "左 d=320" },       { 125, 150, "左 d=260" },
    { 185, 150, "左 d=200" },       { 245, 150, "左 d=140" },
    { 545, 150, "右 d=160" },       { 605, 150, "右 d=220" },
    { 665, 150, "右 d=280" },
    { 120, 412, "台 左" },          { 650, 412, "台 右" },
    { 200, 425, "台 左手前" },      { 384, 428, "台 中央手前" },
};

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: refcmp <ref.jpg> <mine.png> [side.png]\n"); return 1; }
    Img ref, mine;
    if (!ref.load(argv[1]) || !mine.load(argv[2])) return 1;
    const float sx = (float)mine.w / ref.w, sy = (float)mine.h / ref.h;
    printf("ref %dx%d   mine %dx%d   scale %.3f x %.3f\n\n", ref.w, ref.h, mine.w, mine.h, sx, sy);

    printf("%-16s %-9s %-16s %-16s %s\n", "点", "写真座標", "これ", "写真", "差");
    double tot = 0; int n = 0;
    for (const Pt& q : PTS) {
        float a[3], b[3];
        mine.at((q.x + 0.5f) * sx, (q.y + 0.5f) * sy, a);
        ref.at(q.x + 0.5f, q.y + 0.5f, b);
        double d = (fabs(a[0]-b[0]) + fabs(a[1]-b[1]) + fabs(a[2]-b[2])) / 3.0;
        tot += d; n++;
        printf("%-16s (%3d,%3d)  (%3.0f,%3.0f,%3.0f)    (%3.0f,%3.0f,%3.0f)    %5.1f\n",
               q.name, q.x, q.y, a[0], a[1], a[2], b[0], b[1], b[2], d);
    }
    printf("\n★ 平均絶対差 %.1f / 255\n\n", tot / n);

    // 発光の減り方。σ と振幅を当てはめるための生データ。
    // 芯は写真で (380,190) あたり。グラスの内側 (268..492) は飛ばす。
    const int GX0 = 262, GX1 = 498, GY0 = 32, GY1 = 406;
    printf("発光の減り方（G 成分 / 255）— 芯 (380,190) からの距離つき\n");
    printf("  横 y=150 :");
    for (int x = 5; x < ref.w; x += 60) {
        if (x > GX0 && x < GX1) continue;
        float a[3], b[3];
        mine.at((x + 0.5f) * sx, 150.5f * sy, a); ref.at(x + 0.5f, 150.5f, b);
        int d = (int)hypotf((float)(x - 380), 40.0f);
        printf("  d=%3d %.2f/%.2f", d, a[1] / 255.0f, b[1] / 255.0f);
    }
    printf("\n  縦 x=200 :");
    for (int y = 5; y < ref.h; y += 60) {
        if (y > GY0 && y < GY1 && 200 > GX0 && 200 < GX1) continue;   // x=200 は外なので通る
        float a[3], b[3];
        mine.at(200.5f * sx, (y + 0.5f) * sy, a); ref.at(200.5f, y + 0.5f, b);
        int d = (int)hypotf(180.0f, (float)(y - 190));
        printf("  d=%3d %.2f/%.2f", d, a[1] / 255.0f, b[1] / 255.0f);
    }
    printf("\n  （左が これ / 右が 写真）\n");

    // 上下に並べた比較画像
    if (argc > 3) {
        const int W = mine.w, H1 = mine.h, H2 = (int)(ref.h * sx);
        std::vector<unsigned char> out((size_t)W * (H1 + H2) * 3, 0);
        for (int y = 0; y < H1; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c)
                    out[((size_t)y * W + x) * 3 + c] = mine.p[((size_t)y * W + x) * 3 + c];
        for (int y = 0; y < H2; ++y)
            for (int x = 0; x < W; ++x) {
                float v[3]; ref.at((x + 0.5f) / sx, (y + 0.5f) / sx, v);
                for (int c = 0; c < 3; ++c) out[((size_t)(H1 + y) * W + x) * 3 + c] = (unsigned char)(v[c] + 0.5f);
            }
        stbi_write_png(argv[3], W, H1 + H2, 3, out.data(), W * 3);
        printf("\n上=これ / 下=写真 を %s に書いた\n", argv[3]);
    }
    return 0;
}
