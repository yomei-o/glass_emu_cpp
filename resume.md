# resume.md — 次に触るときの覚書

最終更新: 2026-08-18（初版）

作りは兄弟の [suisou_emu_cpp](https://github.com/yomei-o/suisou_emu_cpp) /
[hanabi_emu_cpp](https://github.com/yomei-o/hanabi_emu_cpp) と同じ ABI・同じハーネス。
`assets/` に元画像、`tools/*.cpp` に使い捨ての道具、というのも同じ。

## いまどうなっているか

グラスに水を注ぐシミュレータ。[umi_emu_cpp](https://github.com/yomei-o/umi_emu_cpp)
（= [webgpu-ocean](https://github.com/matsuoka-601/webgpu-ocean) を GPU 無しで写経したもの）の続き。
MLS-MPM ＋ 画面空間の流体レンダリング ＋ **ガラスの SDF レイマーチ**。

合わせにいった写真は `assets/ref_photo.jpg`（768×432）。背景の一致は画素の平均絶対差 **10.6/255**。

- GitHub: https://github.com/yomei-o/glass_emu_cpp
- デモ: https://yomei-o.github.io/glass_emu_cpp/wasmdist/glass_os/
- 土台: `git clone --depth 1 https://github.com/yomei-o/umi_emu_cpp`

## すぐ動かす

```sh
# WASM
./build.sh glass_os                            # emsdk は $HOME/emsdk
cd wasmdist && python3 -m http.server 8765     # -> http://localhost:8765/glass_os/

# ブラウザを開かずに WASM の速度を測る（emsdk 同梱の node を使う）
export EMSDK=$HOME/emsdk EM_CONFIG=$EMSDK/.emscripten
export PATH="$EMSDK/upstream/emscripten:$EMSDK/upstream/bin:$PATH"
em++ -O3 -std=c++17 -msimd128 -I. src/glass_os.cpp -sMODULARIZE=1 -sEXPORT_NAME=createSim \
  -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH=1 -sEXPORTED_RUNTIME_METHODS=cwrap \
  -sEXPORTED_FUNCTIONS=_sim_init,_sim_step,_sim_set,_sim_get -o /tmp/wbench/sim.js
$EMSDK/node/*/bin/node /tmp/wbench/run.js 3 1 260    # lv / RS / frames

# ネイティブ自己テスト（PNG＋毎段の時間。目視確認はこれが速い）
clang++ -O3 -std=c++17 -I. -o glass_test src/glass_os.cpp
./glass_test 260 out.png
LEVEL=5 RS=1 ./glass_test 200 out.png         # 細かいやつ（絵を作るとき）
MODE=6 ./glass_test 1 glass.png               # ガラスだけ（形と背景の確認）
MODE=4 ./glass_test 200 foam.png              # 泡だけ
```

## 写真と突き合わせる（`tools/refcmp.cpp`）

背景をいじったら必ずこれを回す。**平均絶対差の1数字**を見て良し悪しを決める。

```sh
clang++ -O2 -std=c++17 -I. tools/refcmp.cpp -o /tmp/refcmp
MODE=6 ./glass_test 1 /tmp/mine.png           # ガラスだけ（水が邪魔しない）
/tmp/refcmp assets/ref_photo.jpg /tmp/mine.png /tmp/side.png
```

出るもの: 標本点の比較表と平均絶対差、発光の減り方（横・縦の断面）、上下に並べた比較画像。
いまの値は **10.6 / 255**。

**標本点は必ずガラスの外だけ**にすること。ガラス越しの画素を背景だと思って混ぜると、
散乱のせいで「広い裾がある」ように見えて当てはめを間違える（実際に一度間違えて、
正規分布1本で足りるところを2本にしていた）。

> 最初 `sips` で BMP に落として素の Python で読んでいた（このMacに PIL が無いため）。
> 兄弟プロジェクトが `stb_image.h` と `tools/*.cpp` を持っているのに気づいて、
> そちらの作法に寄せた。リポジトリの中で再現できるほうが良い。

## ファイルの地図

`src/glass_os.cpp` 一本。上から順に:

| だいたいの位置 | 中身 |
|---|---|
| `tools/refcmp.cpp` | 写真との数値比較（これだけ別ビルド） |
| 冒頭 | 画面サイズ・色の詰め方（G バッファを 8bit に詰めている） |
| グラスの形 | `prof_Ro/w/Rm/Ri` と `sd_glass`（シェル＋台座＋パント） |
| 格子・粒子 | `grid`（vx,vy,vz,m の4つ組）、`Par`（64B＋泡で 68B） |
| MLS-MPM | `step_once`（P2G1 / P2G2 / updateGrid / G2P） |
| 注ぐ | `emit_pour`（相似則で書いてある）、`reap`、`update_volume` |
| カメラ | `setup_camera` / `project` / `ray_full` |
| 背景 | `backdrop_color` / `cyl_backdrop` / `scene_color` |
| ガラス | `bound_cyl` / `march_surface` / `trace_glass` |
| 焼き | `bake_background` / `bake_glass` / `bake_table_reflection` |
| 流体 | `pass_depth` / `filter_depth` / `shade_fluid` |
| 合成 | `composite` |
| ABI | `sim_*` |

## 気をつける所（詰まった順）

1. **屈折の行き先**。本家の「真後ろの平らな灰」は逆光では成立しない。
   `shade_fluid` で屈折方向を出して `scene_color` を引き直している。ここを戻すと白いモヤになる。
2. **格子の壁の帯は半マス**。厚くすると水がグラスに触らなくなる（`updateGrid` の `lo/hi/nearFloor`）。
3. **相似則**。レベルを変えたら `v0 ∝ √Rmax`、`dt ∝ 1/√Rmax`、`substep ∝ Rmax`。
   `set_level` と `emit_pour` の両方に入っている。片方だけ直すと縄が散る。
4. **泡は C（速度勾配）で判定**。速さで判定すると落下中の縄が真っ白になる。
5. **水位は断面の充填率で測る**。上位◯% だと落下中の水流を水面と誤認する。
6. **床は無限平面 + 「軸から奥へ何マス」でフェード**。有限円盤にすると外周が楕円の線で出る。
   `backdrop_color` の先頭で高さを床に頭打ちにするのも必須。

## まだ手を付けていない

- **表面張力**。糸がちぎれて球になる挙動が出ない。写真との一番大きな差。
  MLS-MPM に表面張力を足すなら、密度勾配から曲率を出して法線方向の応力を足す形。
- **ガラス⇔水の界面**。焼くときはガラス⇔空気で近似している。水位の線がやや弱い。
  やるなら焼いた `gOff` の所で水位を見て相対屈折率を切り替える。
- **分散**。波長ごとに屈折率を変えれば縁に色が出る。焼きが3倍になる。
- **焼きの高速化**。0.6 秒。視点を回すたびに止まる。`march_surface` の 192 反復と
  `needAA` の 2×2 が主。粗く焼いて後から詰める段階式にすれば体感は消せる。
- **スレッド**。GitHub Pages では COOP/COEP が無いので SharedArrayBuffer が使えない。
  ネイティブなら P2G を分割すれば MPM は素直に並列化できる（lv5 の 25ms がそのまま効く）。
