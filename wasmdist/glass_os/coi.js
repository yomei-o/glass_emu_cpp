// coi.js — SharedArrayBuffer を GitHub Pages で使えるようにする。
//
// WASM のスレッド（pthread = Web Worker + SharedArrayBuffer）を使うには、
// ページが **cross-origin isolated** でなければならない。そのためには
// サーバが次の2つのヘッダを返す必要がある。
//
//     Cross-Origin-Opener-Policy:   same-origin
//     Cross-Origin-Embedder-Policy: require-corp
//
// ところが **GitHub Pages は独自ヘッダを付けられない**。
// そこで、自分自身をサービスワーカとして登録し、fetch を横取りして
// ヘッダを付け直したレスポンスに差し替える。初回だけ1度リロードが要る。
//
// 対応: Chrome / Edge / Firefox / Safari 16.4+。
// 使えない場合は crossOriginIsolated が false のままなので、
// index.html 側が **1スレッド版の wasm** に切り替える。
"use strict";

if (typeof window === "undefined") {
  // ---------------- サービスワーカ側 ----------------
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
  self.addEventListener("fetch", (e) => {
    const req = e.request;
    // 明示的に「キャッシュにあるものだけ」と言われたものは触らない
    if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
    e.respondWith(
      fetch(req)
        .then((res) => {
          if (res.status === 0) return res;               // opaque はそのまま
          const h = new Headers(res.headers);
          h.set("Cross-Origin-Embedder-Policy", "require-corp");
          h.set("Cross-Origin-Opener-Policy", "same-origin");
          h.set("Cross-Origin-Resource-Policy", "cross-origin");
          return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
        })
        .catch((err) => { console.error("coi.js:", err); throw err; })
    );
  });
} else {
  // ---------------- ページ側 ----------------
  const src = document.currentScript && document.currentScript.src;   // 非同期の前に取る
  (async () => {
    if (window.crossOriginIsolated) return;          // もう分離できている
    if (!window.isSecureContext) return;             // http:// では登録できない
    if (!navigator.serviceWorker || !src) return;
    try {
      const reg = await navigator.serviceWorker.register(src, { scope: "./" });
      if (reg.active && !navigator.serviceWorker.controller) {
        // 登録は済んだがまだ効いていない → 1度だけ読み直す
        window.location.reload();
      }
      reg.addEventListener("updatefound", () => window.location.reload());
    } catch (e) {
      console.warn("coi.js: サービスワーカを登録できませんでした（1スレッドで動きます）", e);
    }
  })();
}
