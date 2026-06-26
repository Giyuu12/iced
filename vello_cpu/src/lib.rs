#![allow(missing_docs)]
#![allow(dead_code)]

use iced_graphics as graphics;
use iced_graphics::core;

mod layer;
mod text;

#[cfg(feature = "image")]
mod raster;

#[cfg(feature = "svg")]
mod vector;

#[cfg(feature = "geometry")]
mod geometry;

use crate::core::backend;
use crate::core::border;
use crate::core::image;
use crate::core::renderer;
use crate::core::{Background, Color, Font, Gradient, Pixels, Rectangle, Size, Transformation};
use crate::graphics::compositor;
use crate::graphics::mesh;
use crate::graphics::text::{Editor, Paragraph};
use crate::graphics::{Shell, Text, Viewport};

use std::num::NonZeroU32;

// ============================================================
// Spica パッチ: MT実行時トグル＋毎フレーム区間計測
// ============================================================
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// env `SPICA_VELLO_THREADS` で vello_cpu のワーカースレッド数。
/// 既定＝`available_parallelism().min(8)`（自コア数・上限8）でMTラスタライズ。
/// 影は fill_blurred_rounded_rect（通常fill経路＝MT安全）に変更済みなのでMT既定で安全。
/// env で上書き可（0=単スレッドに戻す）。
fn spica_vello_threads() -> u16 {
    static N: OnceLock<u16> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SPICA_VELLO_THREADS")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or_else(|| {
                // 既定＝自コア数（上限8）でMTラスタライズ。影は fill_blurred_rounded_rect
                // （通常fill経路＝MT安全）に変更済みなので既定ONにできる。
                // env で明示すれば上書き（SPICA_VELLO_THREADS=0 で単スレッドに戻せる）。
                std::thread::available_parallelism()
                    .map(|n| n.get().min(8) as u16)
                    .unwrap_or(1)
            })
    })
}

/// env 指定のスレッド数で RenderContext を作る（num_threads 以外は既定）。
fn spica_make_context(width: u16, height: u16) -> vello_cpu::RenderContext {
    let settings = vello_cpu::RenderSettings {
        num_threads: spica_vello_threads(),
        ..Default::default()
    };
    vello_cpu::RenderContext::new_with(width, height, settings)
}

/// env `SPICA_VELLO_PERF` で毎フレーム区間計測ON。
fn spica_perf_enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var_os("SPICA_VELLO_PERF").is_some())
}

// === パフォーマンス計測：常時更新のEMAスナップショット＋実fps ===
// 別プロセスのモニタが agent API（`perf`）経由でこれを読む。アプリ内HUDは廃止
// （別窓はフォーカス奪取＋2窓目でメイン窓再描画が止まり、計測自体を乱したため）。
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// 計測ON。present毎に区間計測＋fps＋スナップショット更新。agent API の `perf` で立てる
/// （env SPICA_VELLO_PERF でも有効＝そちらはログも出す）。OFF時は計測オーバーヘッドゼロ。
static RECORD: AtomicBool = AtomicBool::new(false);
pub fn spica_set_record(on: bool) {
    RECORD.store(on, Ordering::Relaxed);
}
fn spica_recording() -> bool {
    spica_perf_enabled() || RECORD.load(Ordering::Relaxed)
}
/// ダメージ矩形の赤枠可視化（paint flashing）。agent API `flash` / F12 でトグル。計測とは独立。
static FLASH: AtomicBool = AtomicBool::new(false);
pub fn spica_set_flash(on: bool) {
    FLASH.store(on, Ordering::Relaxed);
}
pub fn spica_flash() -> bool {
    FLASH.load(Ordering::Relaxed)
}
/// vello_cpu（CPU描画）の present が一度でも走ったか＝CPU描画モードか（GPU時は false）。
static CPU_ACTIVE: AtomicBool = AtomicBool::new(false);
pub fn spica_is_cpu() -> bool {
    CPU_ACTIVE.load(Ordering::Relaxed)
}

// ============================================================
// Spica: scroll-copy（スクロール高速化。env SPICA_SCROLLCOPY=1 で有効・既定OFF）
// ============================================================
// アプリ（albums-grid の on_scroll）が毎フレームの offset(論理px) と viewport矩形(論理px) を渡す。
// present が前フレーム差 dy から「viewport矩形を dy ぶん行シフト（softbuffer 直 blit）＋新出帯だけ
// 再ラスタ」を行う＝raster/draw/present 全部に効く（[[spica-cpu-parallel-plan]] の設計）。
/// 新出帯を描くスクラッチの最大高さ（物理px）。1フレームの |dy| がこれ未満のときだけ
/// scroll-copy が効く（超える高速スクロールは通常のフル/ダメージ経路へフォールバック）。
const STRIP_H: u16 = 256;

static SCROLL_Y_BITS: AtomicU32 = AtomicU32::new(0);
static SCROLL_VP_X: AtomicU32 = AtomicU32::new(0);
static SCROLL_VP_Y: AtomicU32 = AtomicU32::new(0);
static SCROLL_VP_W: AtomicU32 = AtomicU32::new(0);
static SCROLL_VP_H: AtomicU32 = AtomicU32::new(0);

/// アプリが毎フレームのスクロール offset(論理px) と viewport矩形(論理px) を渡す。
/// scroll-copy 有効時、backend が前フレーム差 dy から viewport 矩形を blit ＋新出帯だけ再ラスタ
/// する。OFF時・GPU時はただのアトミック保存で無害（読まれない）。
pub fn set_scroll_state(offset_y: f32, vp_x: f32, vp_y: f32, vp_w: f32, vp_h: f32) {
    SCROLL_Y_BITS.store(offset_y.to_bits(), Ordering::Relaxed);
    SCROLL_VP_X.store(vp_x.to_bits(), Ordering::Relaxed);
    SCROLL_VP_Y.store(vp_y.to_bits(), Ordering::Relaxed);
    SCROLL_VP_W.store(vp_w.to_bits(), Ordering::Relaxed);
    SCROLL_VP_H.store(vp_h.to_bits(), Ordering::Relaxed);
}
fn spica_scroll_y() -> f32 {
    f32::from_bits(SCROLL_Y_BITS.load(Ordering::Relaxed))
}
fn spica_scroll_vp() -> (f32, f32, f32, f32) {
    (
        f32::from_bits(SCROLL_VP_X.load(Ordering::Relaxed)),
        f32::from_bits(SCROLL_VP_Y.load(Ordering::Relaxed)),
        f32::from_bits(SCROLL_VP_W.load(Ordering::Relaxed)),
        f32::from_bits(SCROLL_VP_H.load(Ordering::Relaxed)),
    )
}
/// scroll-copy の有効化。**既定ON**（CPU描画backend内なのでGPU時は present 自体が呼ばれず無影響）。
/// env `SPICA_SCROLLCOPY=0` で無効化（切り分け用）。
fn spica_scrollcopy() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| {
        std::env::var("SPICA_SCROLLCOPY")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

// primitive culling（補正ダメージ描画用）: 補正ダメージ矩形(論理screen)の外にある quad/image/text を
// 記録＝ラスタごと飛ばす。スクロール内容（ダメージ外＝blitが処理）を再描画しない＝draw/raster を
// 激減（特に重いアートのラスタを丸ごと省く）。render_off を廃止したので画面座標で素直に重なり判定
// でき、旧 cull の誤配置不具合は無い。
static CULL_RECTS: Mutex<Vec<Rectangle>> = Mutex::new(Vec::new());
fn set_cull_rects(rects: &[Rectangle]) {
    let mut g = CULL_RECTS.lock().unwrap();
    g.clear();
    g.extend_from_slice(rects);
}
fn clear_cull_rects() {
    CULL_RECTS.lock().unwrap().clear();
}
/// b（論理screen矩形）が補正ダメージ矩形のどれかと重なるか。cull 無設定時は常に true。
fn cull_keep_rect(b: Rectangle) -> bool {
    let g = CULL_RECTS.lock().unwrap();
    if g.is_empty() {
        return true;
    }
    g.iter().any(|r| {
        b.x < r.x + r.width && b.x + b.width > r.x && b.y < r.y + r.height && b.y + b.height > r.y
    })
}
// 帯を「帯サイズの小さな scratch」へ描くためのオフセット（物理y）。draw 内の各 set_transform に
// 掛けて、screen-y=offset の内容を scratch の row0 へ写す＝全面クリアを避ける。
static OFFSET_Y: AtomicU32 = AtomicU32::new(0);
static OFFSET_ON: AtomicBool = AtomicBool::new(false);
fn set_offset_y(y: Option<f32>) {
    match y {
        Some(v) => {
            OFFSET_Y.store(v.to_bits(), Ordering::Relaxed);
            OFFSET_ON.store(true, Ordering::Relaxed);
        }
        None => OFFSET_ON.store(false, Ordering::Relaxed),
    }
}
/// 現在のレンダーオフセット Affine（無効時は恒等）。draw の各 set_transform に左から掛ける。
pub(crate) fn render_off() -> vello_cpu::kurbo::Affine {
    if OFFSET_ON.load(Ordering::Relaxed) {
        let off = f32::from_bits(OFFSET_Y.load(Ordering::Relaxed));
        vello_cpu::kurbo::Affine::translate((0.0, -f64::from(off)))
    } else {
        vello_cpu::kurbo::Affine::IDENTITY
    }
}

static SNAP_DRAW: AtomicU32 = AtomicU32::new(0);
static SNAP_RASTER: AtomicU32 = AtomicU32::new(0);
static SNAP_PRESENT: AtomicU32 = AtomicU32::new(0);
static SNAP_FPS: AtomicU32 = AtomicU32::new(0);
/// 計測開始基準時刻。fps を present 間隔から出すために使う。
static PERF_START: OnceLock<Instant> = OnceLock::new();
/// 前回 present の経過ns（PERF_START 基準）。
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
fn snap_update(slot: &AtomicU32, v_ms: f64) {
    let prev = f32::from_bits(slot.load(Ordering::Relaxed));
    // 指数移動平均（α=0.12）でリアルタイムかつ滑らかに。初回は素の値。
    let next = if prev <= 0.0 {
        v_ms as f32
    } else {
        prev * 0.88 + v_ms as f32 * 0.12
    };
    slot.store(next.to_bits(), Ordering::Relaxed);
}
/// present 間隔から実fps（モニターの実リフレッシュレート基準）をEMA更新。
/// アイドル間隔（>200ms）は混ぜず直前値を保持＝「動かした時の実フレームレート」を出す。
fn fps_update(now_ns: u64) {
    let prev = LAST_PRESENT_NS.swap(now_ns, Ordering::Relaxed);
    if prev == 0 || now_ns <= prev {
        return;
    }
    let dt_ns = now_ns - prev;
    if dt_ns > 200_000_000 {
        return;
    }
    let inst = 1.0e9 / dt_ns as f32;
    let prevf = f32::from_bits(SNAP_FPS.load(Ordering::Relaxed));
    let next = if prevf <= 0.0 {
        inst
    } else {
        prevf * 0.9 + inst * 0.1
    };
    SNAP_FPS.store(next.to_bits(), Ordering::Relaxed);
}
/// 直近の (fps, draw, raster, present)。fps=メイン窓 present 間隔の実測EMA、ms3つはEMA。
pub fn spica_perf_snapshot() -> (f64, f64, f64, f64) {
    (
        f64::from(f32::from_bits(SNAP_FPS.load(Ordering::Relaxed))),
        f64::from(f32::from_bits(SNAP_DRAW.load(Ordering::Relaxed))),
        f64::from(f32::from_bits(SNAP_RASTER.load(Ordering::Relaxed))),
        f64::from(f32::from_bits(SNAP_PRESENT.load(Ordering::Relaxed))),
    )
}

#[derive(Default)]
struct SpicaPerf {
    draw_us: f64,
    draw_max: f64,
    raster_us: f64,
    raster_max: f64,
    present_us: f64,
    present_max: f64,
    // draw の内訳（quads / geometry(canvas) / images / text）
    quad_us: f64,
    geom_us: f64,
    img_us: f64,
    text_us: f64,
    // text の内訳：pre(呼び出し前処理=lock+Paragraph照合) / swash(SwashCache::new) /
    // physical計算 / glyphキャッシュ参照+ラスタライズ / vello記録(set_paint+fill_rect)
    tpre_us: f64,
    tswash_us: f64,
    tphys_us: f64,
    tlook_us: f64,
    trec_us: f64,
    tdraw_us: f64,
    nglyph: u64,
    n: u32,
}

/// text.rs draw() から呼ぶ内訳の加算（μs）。tdraw=draw()本体全体, nglyph=処理グリフ数。
pub(crate) fn spica_text_add(
    swash_us: f64,
    phys_us: f64,
    look_us: f64,
    rec_us: f64,
    tdraw_us: f64,
    nglyph: u64,
) {
    if !spica_perf_enabled() {
        return;
    }
    let mut p = SPICA_PERF.lock().unwrap();
    p.tswash_us += swash_us;
    p.tphys_us += phys_us;
    p.tlook_us += look_us;
    p.trec_us += rec_us;
    p.tdraw_us += tdraw_us;
    p.nglyph += nglyph;
}

/// draw_paragraph/draw_cached の呼び出し前処理（lock取得＋Paragraphキャッシュ照合）の加算（μs）。
pub(crate) fn spica_text_add_pre(pre_us: f64) {
    if !spica_perf_enabled() {
        return;
    }
    SPICA_PERF.lock().unwrap().tpre_us += pre_us;
}

/// 計測有効か（text.rs から参照）。
pub(crate) fn spica_perf_on() -> bool {
    spica_perf_enabled()
}

/// env `SPICA_NOCLIP=1` でテキストitemのクリップを全省略（計測・実験用）。
pub(crate) fn spica_noclip() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var_os("SPICA_NOCLIP").is_some())
}
static SPICA_PERF: Mutex<SpicaPerf> = Mutex::new(SpicaPerf {
    draw_us: 0.0,
    draw_max: 0.0,
    raster_us: 0.0,
    raster_max: 0.0,
    present_us: 0.0,
    present_max: 0.0,
    quad_us: 0.0,
    geom_us: 0.0,
    img_us: 0.0,
    text_us: 0.0,
    tpre_us: 0.0,
    tswash_us: 0.0,
    tphys_us: 0.0,
    tlook_us: 0.0,
    trec_us: 0.0,
    tdraw_us: 0.0,
    nglyph: 0,
    n: 0,
});

/// draw 内の区間内訳（μs）を加算（n は増やさない＝present 側で増やす）。
fn spica_perf_add_sections(quad_us: f64, geom_us: f64, img_us: f64, text_us: f64) {
    if !spica_perf_enabled() {
        return;
    }
    let mut p = SPICA_PERF.lock().unwrap();
    p.quad_us += quad_us;
    p.geom_us += geom_us;
    p.img_us += img_us;
    p.text_us += text_us;
}

/// 1フレームの区間時間を記録。60フレームごとに平均/最大を stderr へ出す。
fn spica_perf_record(draw_us: f64, raster_us: f64, present_us: f64) {
    // HUD用スナップショットを毎フレームEMA更新（env無し＝PERF_WANTED時もここを通る）。
    snap_update(&SNAP_DRAW, draw_us / 1000.0);
    snap_update(&SNAP_RASTER, raster_us / 1000.0);
    snap_update(&SNAP_PRESENT, present_us / 1000.0);

    let mut p = SPICA_PERF.lock().unwrap();
    p.draw_us += draw_us;
    p.draw_max = p.draw_max.max(draw_us);
    p.raster_us += raster_us;
    p.raster_max = p.raster_max.max(raster_us);
    p.present_us += present_us;
    p.present_max = p.present_max.max(present_us);
    p.n += 1;
    if p.n >= 60 {
        let n = p.n as f64;
        let da = p.draw_us / n / 1000.0;
        let ra = p.raster_us / n / 1000.0;
        let pa = p.present_us / n / 1000.0;
        eprintln!(
            "[vello_perf threads={}] draw avg={:.2}ms(max{:.2}) [quad={:.2} canvas={:.2} img={:.2} text={:.2}(pre={:.2} swash={:.2} tdraw={:.2} phys={:.2} look={:.2} rec={:.2} nglyph={})] raster avg={:.2}ms(max{:.2}) present avg={:.2}ms | frame avg={:.2}ms",
            spica_vello_threads(),
            da, p.draw_max / 1000.0,
            p.quad_us / n / 1000.0,
            p.geom_us / n / 1000.0,
            p.img_us / n / 1000.0,
            p.text_us / n / 1000.0,
            p.tpre_us / n / 1000.0,
            p.tswash_us / n / 1000.0,
            p.tdraw_us / n / 1000.0,
            p.tphys_us / n / 1000.0,
            p.tlook_us / n / 1000.0,
            p.trec_us / n / 1000.0,
            p.nglyph / n as u64,
            ra, p.raster_max / 1000.0,
            pa,
            da + ra + pa,
        );
        *p = SpicaPerf::default();
    }
}

pub(crate) const ACCURACY: f64 = 0.1;

pub struct Renderer {
    settings: renderer::Settings,
    layers: layer::Stack,
    text: text::Pipeline,
    #[cfg(feature = "image")]
    raster: raster::Pipeline,
    #[cfg(feature = "svg")]
    vector: vector::Pipeline,
    scale_factor: Option<f32>,
}

impl Renderer {
    pub fn new(settings: renderer::Settings) -> Self {
        Self {
            settings,
            layers: layer::Stack::new(),
            text: text::Pipeline::new(),
            #[cfg(feature = "image")]
            raster: raster::Pipeline::new(),
            #[cfg(feature = "svg")]
            vector: vector::Pipeline::new(),
            scale_factor: None,
        }
    }

    /// 確定したレイヤー列（ダメージ計算用）。draw 前にこれを呼んで merge を済ませる。
    pub fn layers(&mut self) -> &[layer::Layer] {
        self.layers.merge();
        self.layers.as_slice()
    }

    pub fn draw(
        &mut self,
        renderer: &mut vello_cpu::RenderContext,
        viewport: &Viewport,
        background_color: Color,
    ) {
        use vello_cpu::kurbo::Shape;

        let scale = vello_cpu::kurbo::Affine::scale(f64::from(viewport.scale_factor()));

        renderer.set_transform(render_off() * scale);
        renderer.set_paint(into_color(background_color));
        renderer.fill_rect(&into_rect(Rectangle::with_size(viewport.logical_size())));

        // merge は呼び出し側（present/screenshot）が layers() で済ませてある前提。

        // Spica計測: draw内訳（quads/geometry/images/text）の累積μs。
        let (mut quad_d, mut geom_d, mut img_d, mut text_d) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for layer in self.layers.iter() {
            renderer.set_transform(render_off() * scale);
            renderer.push_clip_path(&into_rect(layer.bounds).to_path(ACCURACY));

            let __t = Instant::now();
            for (quad, background) in &layer.quads {
                if !cull_keep_rect(quad.bounds) {
                    continue;
                }
                let shadow = quad.shadow;

                // ドロップシャドウ＝角丸矩形のぼかしを quad の手前に直接塗る。フィルタ効果
                // (set_filter_effect)は vello_cpu の MT で未実装＝影付き要素でクラッシュするため、
                // MT安全な fill_blurred_rounded_rect（通常のfill経路）で描く。見た目は box-shadow の
                // 解析解そのもので従来と同等。
                if shadow.color.a > 0.0 {
                    let shadow_rect = Rectangle {
                        x: quad.bounds.x + shadow.offset.x,
                        y: quad.bounds.y + shadow.offset.y,
                        width: quad.bounds.width,
                        height: quad.bounds.height,
                    };
                    // 角の丸み（uniform前提・非uniformは top_left で近似）。
                    let radius = quad.border.radius.top_left;
                    renderer.set_paint(into_color(shadow.color));
                    renderer.fill_blurred_rounded_rect(
                        &into_rect(shadow_rect),
                        radius,
                        shadow.blur_radius,
                    );
                }

                renderer.set_paint(into_background(background, quad.bounds));

                if quad.border.radius == border::Radius::default() {
                    renderer.fill_rect(&into_rect(quad.bounds));

                    if quad.border.width > 0.0 && quad.border.color.a > 0.0 {
                        renderer.set_paint(into_color(quad.border.color));
                        renderer.set_stroke(vello_cpu::kurbo::Stroke::new(f64::from(
                            quad.border.width,
                        )));

                        renderer
                            .stroke_rect(&into_rect(quad.bounds.shrink(quad.border.width / 2.0)));
                    }
                } else {
                    renderer.fill_path(&into_rounded_rect(quad.bounds, quad.border.radius));

                    if quad.border.width > 0.0 && quad.border.color.a > 0.0 {
                        renderer.set_paint(into_color(quad.border.color));
                        renderer.set_stroke(vello_cpu::kurbo::Stroke::new(f64::from(
                            quad.border.width,
                        )));

                        let border_rect = into_rounded_rect(
                            quad.bounds.shrink(quad.border.width / 2.0),
                            quad.border.radius,
                        );

                        renderer.stroke_path(&border_rect);
                    }
                }
            }
            quad_d += __t.elapsed().as_nanos() as f64 / 1000.0;

            renderer.reset_transform();

            let __t = Instant::now();
            #[cfg(feature = "geometry")]
            for group in &layer.primitives {
                use vello_cpu::kurbo;

                let Some(clip_bounds) = group.clip_bounds().intersection(&layer.bounds) else {
                    continue;
                };

                renderer.push_clip_path(
                    &into_rect(clip_bounds * viewport.scale_factor()).to_path(ACCURACY),
                );
                renderer.set_transform(
                    kurbo::Affine::scale(f64::from(viewport.scale_factor())).pre_translate(
                        kurbo::Vec2 {
                            x: f64::from(clip_bounds.x),
                            y: f64::from(clip_bounds.y),
                        },
                    ),
                );

                for primitive in group.as_slice() {
                    match primitive {
                        geometry::Primitive::Fill { path, paint, rule } => {
                            renderer.set_paint(paint.clone());
                            renderer.set_fill_rule(*rule);
                            renderer.fill_path(path);
                        }
                        geometry::Primitive::Stroke {
                            path,
                            paint,
                            stroke,
                        } => {
                            renderer.set_paint(paint.clone());
                            renderer.set_stroke(stroke.clone());
                            renderer.stroke_path(path);
                        }
                    }
                }

                renderer.reset_transform();
                renderer.pop_clip_path();
            }
            geom_d += __t.elapsed().as_nanos() as f64 / 1000.0;

            let __t = Instant::now();
            for image in &layer.images {
                match image {
                    #[cfg(feature = "image")]
                    iced_graphics::Image::Raster {
                        image,
                        bounds,
                        clip_bounds,
                    } => {
                        // ダメージ外のアートは記録しない＝重いラスタを丸ごと省く（blitが処理）。
                        if !cull_keep_rect(*bounds) {
                            continue;
                        }
                        // クリップ前に transform を恒等へ（render_off は廃止＝恒等）。
                        renderer.set_transform(render_off());
                        renderer.push_clip_path(&into_rounded_rect(
                            *clip_bounds * viewport.scale_factor(),
                            image.border_radius * viewport.scale_factor(),
                        ));

                        self.raster
                            .draw(image, *bounds, renderer, viewport.scale_factor());

                        renderer.pop_clip_path();
                    }
                    #[cfg(feature = "svg")]
                    iced_graphics::Image::Vector {
                        svg,
                        bounds,
                        clip_bounds,
                    } => {
                        renderer.push_clip_path(
                            &into_rect(*clip_bounds * viewport.scale_factor()).to_path(ACCURACY),
                        );

                        self.vector
                            .draw(svg, *bounds, renderer, viewport.scale_factor());

                        renderer.pop_clip_path();
                    }
                    #[cfg(not(feature = "image"))]
                    iced_graphics::Image::Raster { .. } => {}
                    #[cfg(not(feature = "svg"))]
                    iced_graphics::Image::Vector { .. } => {}
                }
            }
            img_d += __t.elapsed().as_nanos() as f64 / 1000.0;

            let __t = Instant::now();
            for item in &layer.text {
                // テキストは Item の transformation（スクロール変換）が乗る空間。cull は
                // screen-logical で比較するため item_tf / Paragraph 自身の変換で screen y を得る。
                let item_tf = item.transformation();
                // cull するのは Live テキスト（＝スクロールするカード文字）だけ。canvas の
                // fill_text は Text::Cached（bounds高さ=INFINITY）として Group で入るため、無限
                // bounds で cull 誤判定し「ジャンプレール等が消える」。Group/Cached は cull しない。
                let cullable = matches!(item, layer::Item::Live(_));
                for text in item.as_slice() {
                    // ダメージ外のテキストは記録しない＝glyph 処理を丸ごと省く（Layer::damage と同じ
                    // 画面bounds＝visible_bounds*item_tf で判定）。スクロール内容は blit が処理する。
                    if cullable
                        && let Some(vb) = Text::visible_bounds(text)
                        && !cull_keep_rect(vb * item_tf)
                    {
                        continue;
                    }
                    match text {
                        Text::Paragraph {
                            paragraph,
                            position,
                            color,
                            clip_bounds,
                            transformation,
                        } => {
                            let transformation =
                                Transformation::scale(viewport.scale_factor()) * *transformation;

                            // クリップは draw_paragraph 内で「溢れる時だけ」張る。
                            self.text.draw_paragraph(
                                paragraph,
                                *position,
                                *color,
                                *clip_bounds,
                                renderer,
                                transformation,
                            );
                        }
                        Text::Editor {
                            editor,
                            position,
                            color,
                            clip_bounds,
                            transformation,
                        } => {
                            let transformation =
                                Transformation::scale(viewport.scale_factor()) * *transformation;

                            let __clip = !spica_noclip();
                            if __clip {
                                renderer.push_clip_path(
                                    &into_rect(*clip_bounds * transformation).to_path(ACCURACY),
                                );
                            }

                            self.text.draw_editor(
                                editor,
                                *position,
                                *color,
                                renderer,
                                transformation,
                            );

                            if __clip {
                                renderer.pop_clip_path();
                            }
                        }
                        Text::Cached {
                            content,
                            bounds,
                            color,
                            size,
                            line_height,
                            font,
                            align_x,
                            align_y,
                            shaping,
                            wrapping,
                            ellipsis,
                            clip_bounds,
                        } => {
                            let transformation = Transformation::scale(viewport.scale_factor())
                                * item.transformation();

                            let Some(clip_bounds) = (*clip_bounds * transformation)
                                .intersection(&(layer.bounds * transformation))
                            else {
                                continue;
                            };

                            // クリップは draw_cached 内で「テキストが境界を溢れる時だけ」張る。
                            self.text.draw_cached(
                                content,
                                *bounds,
                                *color,
                                *size,
                                *line_height,
                                *font,
                                *align_x,
                                *align_y,
                                *shaping,
                                *wrapping,
                                *ellipsis,
                                clip_bounds,
                                renderer,
                                transformation,
                            );
                        }
                        Text::Raw {
                            raw,
                            transformation,
                        } => {
                            // 弱参照が切れていてもこの文字だけ飛ばす（draw 全体は中断しない）。
                            // 旧 return は1つの失敗で以降の描画を全部止めていた＝間欠的な消えの一因。
                            let Some(buffer) = raw.buffer.upgrade() else {
                                continue;
                            };

                            let transformation =
                                Transformation::scale(viewport.scale_factor()) * *transformation;

                            let (width, height) = buffer.size();

                            let clip_bounds = Rectangle::new(
                                raw.position,
                                Size::new(
                                    width.unwrap_or(layer.bounds.width),
                                    height.unwrap_or(layer.bounds.height),
                                ),
                            );

                            let __clip = !spica_noclip();
                            if __clip {
                                renderer.push_clip_path(
                                    &into_rect(clip_bounds * transformation).to_path(ACCURACY),
                                );
                            }

                            self.text.draw_raw(
                                &buffer,
                                raw.position,
                                raw.color,
                                renderer,
                                transformation,
                            );

                            if __clip {
                                renderer.pop_clip_path();
                            }
                        }
                    }
                }
            }
            text_d += __t.elapsed().as_nanos() as f64 / 1000.0;

            renderer.pop_clip_path();
        }
        spica_perf_add_sections(quad_d, geom_d, img_d, text_d);

        self.text.trim_cache();
    }
}

fn into_color(Color { r, g, b, a }: Color) -> vello_cpu::color::AlphaColor<vello_cpu::color::Srgb> {
    vello_cpu::color::AlphaColor::<vello_cpu::color::Srgb>::new([b, g, r, a])
}

fn into_background(background: &Background, bounds: Rectangle) -> vello_cpu::PaintType {
    match background {
        Background::Color(color) => vello_cpu::PaintType::Solid(into_color(*color)),
        Background::Gradient(gradient) => vello_cpu::PaintType::Gradient(match gradient {
            Gradient::Linear(gradient) => {
                let (start, end) = gradient.angle.to_distance(&bounds);

                vello_cpu::peniko::Gradient {
                    kind: vello_cpu::peniko::GradientKind::Linear(
                        vello_cpu::peniko::LinearGradientPosition::new(
                            (start.x, start.y),
                            (end.x, end.y),
                        ),
                    ),
                    stops: vello_cpu::peniko::ColorStops(
                        gradient
                            .stops
                            .into_iter()
                            .filter_map(|stop| {
                                let stop = stop?;

                                Some(vello_cpu::peniko::ColorStop {
                                    offset: stop.offset,
                                    color: vello_cpu::color::DynamicColor {
                                        cs: vello_cpu::color::ColorSpaceTag::Srgb,
                                        flags: vello_cpu::color::Flags::default(),
                                        components: [
                                            stop.color.b,
                                            stop.color.g,
                                            stop.color.r,
                                            stop.color.a,
                                        ],
                                    },
                                })
                            })
                            .collect(),
                    ),
                    ..vello_cpu::peniko::Gradient::default()
                }
            }
        }),
    }
}

pub(crate) fn into_rect(rectangle: Rectangle) -> vello_cpu::kurbo::Rect {
    vello_cpu::kurbo::Rect {
        x0: f64::from(rectangle.x),
        y0: f64::from(rectangle.y),
        x1: f64::from(rectangle.x + rectangle.width),
        y1: f64::from(rectangle.y + rectangle.height),
    }
}

fn into_rounded_rect(rectangle: Rectangle, radius: border::Radius) -> vello_cpu::kurbo::BezPath {
    use vello_cpu::kurbo::Shape;

    into_rect(rectangle)
        .to_rounded_rect((
            f64::from(radius.top_left),
            f64::from(radius.top_right),
            f64::from(radius.bottom_right),
            f64::from(radius.bottom_left),
        ))
        .to_path(ACCURACY)
}

impl core::Renderer for Renderer {
    fn start_layer(&mut self, bounds: Rectangle) {
        self.layers.push_clip(bounds);
    }

    fn end_layer(&mut self) {
        self.layers.pop_clip();
    }

    fn start_transformation(&mut self, transformation: Transformation) {
        self.layers.push_transformation(transformation);
    }

    fn end_transformation(&mut self) {
        self.layers.pop_transformation();
    }

    fn fill_quad(&mut self, quad: renderer::Quad, background: impl Into<Background>) {
        let (layer, transformation) = self.layers.current_mut();
        layer.draw_quad(quad, background.into(), transformation);
    }

    fn allocate_image(
        &mut self,
        _handle: &image::Handle,
        _callback: impl FnOnce(Result<image::Allocation, image::Error>) + Send + 'static,
    ) {
        // TODO: Concurrency
        #[cfg(feature = "image")]
        _callback(self.raster.load(_handle));
    }

    fn hint(&mut self, scale_factor: f32) {
        self.scale_factor = Some(scale_factor);
    }

    fn scale_factor(&self) -> Option<f32> {
        self.scale_factor
    }

    fn reset(&mut self, new_bounds: Rectangle) {
        self.layers.reset(new_bounds);
    }
}

impl core::text::Renderer for Renderer {
    type Font = Font;
    type Paragraph = Paragraph;
    type Editor = Editor;

    const ICON_FONT: Font = Font::new("Iced-Icons");
    const CHECKMARK_ICON: char = '\u{f00c}';
    const ARROW_DOWN_ICON: char = '\u{e800}';
    const ICED_LOGO: char = '\u{e801}';
    const SCROLL_UP_ICON: char = '\u{e802}';
    const SCROLL_DOWN_ICON: char = '\u{e803}';
    const SCROLL_LEFT_ICON: char = '\u{e804}';
    const SCROLL_RIGHT_ICON: char = '\u{e805}';

    fn default_font(&self) -> Font {
        self.settings.default_font
    }

    fn default_size(&self) -> Pixels {
        self.settings.default_text_size
    }

    fn fill_paragraph(
        &mut self,
        paragraph: &Self::Paragraph,
        position: core::Point,
        color: core::Color,
        clip_bounds: Rectangle,
    ) {
        let (layer, transformation) = self.layers.current_mut();
        layer.draw_paragraph(paragraph, position, color, clip_bounds, transformation);
    }

    fn fill_editor(
        &mut self,
        editor: &Self::Editor,
        position: core::Point,
        color: core::Color,
        clip_bounds: Rectangle,
    ) {
        let (layer, transformation) = self.layers.current_mut();
        layer.draw_editor(editor, position, color, clip_bounds, transformation);
    }

    fn fill_text(
        &mut self,
        text: core::Text<String, Self::Font>,
        position: core::Point,
        color: core::Color,
        clip_bounds: Rectangle,
    ) {
        let (layer, transformation) = self.layers.current_mut();
        layer.draw_text(text, position, color, clip_bounds, transformation);
    }
}

#[cfg(feature = "geometry")]
impl graphics::geometry::Renderer for Renderer {
    type Geometry = geometry::Geometry;
    type Frame = geometry::Frame;

    fn new_frame(&self, bounds: Rectangle) -> Self::Frame {
        geometry::Frame::new(bounds)
    }

    fn draw_geometry(&mut self, geometry: Self::Geometry) {
        pub use geometry::Geometry;

        let (layer, transformation) = self.layers.current_mut();

        match geometry {
            Geometry::Live {
                primitives,
                images,
                text,
                clip_bounds,
            } => {
                layer.draw_primitive_group(primitives, clip_bounds, transformation);

                for image in images {
                    layer.draw_image(image, transformation);
                }

                layer.draw_text_group(text, clip_bounds, transformation);
            }
            Geometry::Cache(cache) => {
                layer.draw_primitive_cache(cache.primitives, cache.clip_bounds, transformation);

                for image in cache.images.iter() {
                    layer.draw_image(image.clone(), transformation);
                }

                layer.draw_text_cache(cache.text, cache.clip_bounds, transformation);
            }
        }
    }
}

#[cfg(feature = "image")]
impl image::Renderer for Renderer {
    type Handle = image::Handle;

    fn load_image(&self, handle: &image::Handle) -> Result<image::Allocation, image::Error> {
        self.raster.load(handle)
    }

    fn measure_image(&self, handle: &image::Handle) -> Option<core::Size<u32>> {
        self.raster.dimensions(handle)
    }

    fn draw_image(&mut self, image: core::Image, bounds: Rectangle, clip_bounds: Rectangle) {
        let (layer, transformation) = self.layers.current_mut();
        layer.draw_raster(image, bounds, clip_bounds, transformation);
    }
}

#[cfg(feature = "svg")]
impl core::svg::Renderer for Renderer {
    fn measure_svg(&self, handle: &core::svg::Handle) -> core::Size<u32> {
        self.vector.viewport_dimensions(handle)
    }

    fn draw_svg(&mut self, svg: core::Svg, bounds: Rectangle, clip_bounds: Rectangle) {
        let (layer, transformation) = self.layers.current_mut();
        layer.draw_svg(svg, bounds, clip_bounds, transformation);
    }
}

impl mesh::Renderer for Renderer {
    fn draw_mesh(&mut self, _mesh: mesh::Mesh) {
        log::warn!("iced_vello_cpu does not support drawing meshes");
    }

    fn draw_mesh_cache(&mut self, _cache: mesh::Cache) {
        log::warn!("iced_vello_cpu does not support drawing meshes");
    }
}

impl compositor::Default for Renderer {
    type Compositor = Compositor;
}

pub struct Compositor {
    context: softbuffer::Context<Box<dyn compositor::Display>>,
    settings: backend::Settings,
}

pub struct Surface {
    window: softbuffer::Surface<Box<dyn compositor::Display>, Box<dyn compositor::Window>>,
    renderer: vello_cpu::RenderContext,
    resources: vello_cpu::Resources,
    // ダメージ領域描画用の永続フレームバッファ（常に最新フレーム全体を保持）。
    framebuffer: vello_cpu::Pixmap,
    // 部分ダメージのレンダー先（render_to_pixmap でクリア＋描画＝replace。ここからダメージ
    // 領域だけ framebuffer へコピーする。composite_to_pixmap_at_offset はソリッド塗りを
    // 正しく合成しないため使わない）。
    scratch: vello_cpu::Pixmap,
    // 前フレームの確定layers（差分計算用）。
    prev_layers: Option<Vec<layer::Layer>>,
    prev_bg: Color,
    // framebuffer が有効な全体フレームを保持しているか（初回/リサイズで false）。
    fb_valid: bool,
    // scroll-copy: 前 present 時の scroll offset（dy 基準）。
    last_scroll_y: f32,
    // 直前フレームが scroll-copy 経路だったか（true→通常経路に戻る初回は framebuffer が古いので
    // フル描画でやり直す）。
    prev_was_scrollcopy: bool,
}

impl graphics::Compositor for Compositor {
    type Renderer = Renderer;
    type Surface = Surface;

    async fn new(
        settings: backend::Settings,
        display: impl compositor::Display + Clone,
        _compatible_window: impl compositor::Window + Clone,
        _shell: Shell,
    ) -> Result<Self, backend::Error> {
        if !settings.backend.is_software() && !settings.backend.matches("vello-cpu") {
            return Err(backend::Error::GraphicsAdapterNotFound {
                backend: "vello-cpu",
                reason: backend::Reason::DidNotMatch {
                    preferred_backend: settings.backend,
                },
            });
        }

        #[allow(unsafe_code)]
        let context =
            softbuffer::Context::new(Box::new(display) as _).expect("Create softbuffer context");

        Ok(Self { context, settings })
    }

    fn create_renderer(&self, settings: renderer::Settings) -> Renderer {
        Renderer::new(settings)
    }

    fn create_surface(
        &mut self,
        window: impl compositor::Window + Clone,
        width: u32,
        height: u32,
    ) -> Self::Surface {
        let window = softbuffer::Surface::new(&self.context, Box::new(window.clone()) as _)
            .expect("Create softbuffer surface for window");

        let mut surface = Surface {
            window,
            renderer: spica_make_context(1, 1),
            resources: vello_cpu::Resources::new(),
            framebuffer: vello_cpu::Pixmap::new(1, 1),
            scratch: vello_cpu::Pixmap::new(1, 1),
            prev_layers: None,
            prev_bg: Color::TRANSPARENT,
            fb_valid: false,
            last_scroll_y: 0.0,
            prev_was_scrollcopy: false,
        };

        if width > 0 && height > 0 {
            self.configure_surface(&mut surface, width, height);
        }

        surface
    }

    fn configure_surface(&mut self, surface: &mut Self::Surface, width: u32, height: u32) {
        surface
            .window
            .resize(
                NonZeroU32::new(width).expect("Non-zero width"),
                NonZeroU32::new(height).expect("Non-zero height"),
            )
            .expect("Resize surface");

        surface.renderer = spica_make_context(width as u16, height as u16);
        surface.framebuffer = vello_cpu::Pixmap::new(width as u16, height as u16);
        surface.scratch = vello_cpu::Pixmap::new(width as u16, height as u16);
        surface.prev_layers = None;
        surface.fb_valid = false;
        surface.last_scroll_y = spica_scroll_y();
        surface.prev_was_scrollcopy = false;
    }

    fn information(&self) -> compositor::Information {
        compositor::Information {
            adapter: String::from("CPU"),
            backend: String::from("vello-cpu"),
        }
    }

    fn present(
        &mut self,
        renderer: &mut Self::Renderer,
        surface: &mut Self::Surface,
        viewport: &iced_graphics::Viewport,
        background_color: core::Color,
        on_pre_present: impl FnOnce(),
    ) -> Result<(), compositor::SurfaceError> {
        let mut buffer = surface
            .window
            .buffer_mut()
            .map_err(|_| compositor::SurfaceError::Lost)?;
        CPU_ACTIVE.store(true, Ordering::Relaxed); // CPU描画モードであることの印

        let perf = spica_recording();
        let t0 = perf.then(Instant::now);

        // === scroll-copy（env SPICA_SCROLLCOPY=1）===
        // スクロール中は viewport 矩形を前フレーム差 dy ぶん softbuffer 上で直接行シフトし、新出帯
        // だけ再ラスタ＝draw/raster/present 全部を削る。direct-softbuffer は age==1（softbuffer が
        // 前フレーム内容を保持）が前提。ダメージ計算より前で判定し、効けば早期 return。
        let sc_buf_age = buffer.age();
        if spica_scrollcopy() && surface.fb_valid {
            let sf = viewport.scale_factor();
            let fb_w = surface.framebuffer.width();
            let fb_h = surface.framebuffer.height();
            // 描画translationは scrollable が物理pxへ丸める（scrollable.rs `(translation*sf).round()/sf`）。
            // blit をその丸めに一致させる＝dyi は round(scroll*sf) の差。これでスクロール内容と blit が
            // サブピクセルずれず継ぎ目が出ない。静止物（レール/scrollbar）は viewport 外に出した前提
            // なので blit が触らず自動で静止＝補正(shifted-diff)は不要。
            let snap_now = (spica_scroll_y() * sf).round();
            let snap_last = (surface.last_scroll_y * sf).round();
            let dyi = (snap_now - snap_last) as i32;
            let ady = dyi.unsigned_abs();
            // viewport 矩形（論理px）を物理pxへクランプ。
            let (vx, vy, vw, vh) = spica_scroll_vp();
            let px0 = ((vx * sf).floor().max(0.0) as u32).min(u32::from(fb_w)) as u16;
            let py0 = ((vy * sf).floor().max(0.0) as u32).min(u32::from(fb_h)) as u16;
            let px1 = (((vx + vw) * sf).ceil().max(0.0) as u32).clamp(u32::from(px0), u32::from(fb_w))
                as u16;
            let py1 = (((vy + vh) * sf).ceil().max(0.0) as u32).clamp(u32::from(py0), u32::from(fb_h))
                as u16;
            let strip_h = ady as u16;
            let vp_h_px = py1.saturating_sub(py0);
            let vp_ok = vw > 0.0 && vh > 0.0 && px1 > px0 && vp_h_px > 0;
            // |dy| が viewport 高さ未満かつ STRIP_H 未満で age==1 のときだけ scroll-copy（高速
            // スクロール/多重バッファは通常のフル/ダメージ経路へフォールバック＝無回帰）。
            let trig =
                sc_buf_age == 1 && vp_ok && dyi != 0 && ady < u32::from(STRIP_H) && strip_h < vp_h_px;
            // スクロール中（dy≠0）の全フレームを出す＝age=1/2 の交互（フル描画との混在）を可視化。
            if dyi != 0 && std::env::var_os("SPICA_SC_DEBUG").is_some() {
                eprintln!(
                    "[sc] age={sc_buf_age} dy={dyi} ady={ady} trig={trig} vp_ok={vp_ok} h={vp_h_px}"
                );
            }
            if trig {
                // 新出帯の物理y範囲（viewport内）。dy>0=下スクロール(内容上)→下帯 / dy<0→上帯。
                let (sy0, sy1) = if dyi > 0 {
                    (py1 - strip_h, py1)
                } else {
                    (py0, py0 + strip_h)
                };
                // 再描画＝新出帯(viewport内)＋右ガター(viewport右のレール/scrollbar＝blit が触らない)。
                // ガターを毎フレ描き直す＝外部スクロールバーのつまみがスクロール中も追従する
                // （レールは静止だが薄いので一緒に描き直しても安い）。
                let gx0 = px1;
                let gx1 = fb_w;
                let mut redraw: Vec<(u16, u16, u16, u16)> = vec![(px0, sy0, px1, sy1)];
                if gx1 > gx0 {
                    redraw.push((gx0, py0, gx1, py1));
                }
                let _ = renderer.layers(); // merge（draw は merge 済み前提）
                surface.renderer.reset();
                {
                    use vello_cpu::kurbo::{BezPath, Point as KPoint};
                    let mut path = BezPath::new();
                    for &(x0, y0, x1, y1) in &redraw {
                        path.move_to(KPoint::new(f64::from(x0), f64::from(y0)));
                        path.line_to(KPoint::new(f64::from(x1), f64::from(y0)));
                        path.line_to(KPoint::new(f64::from(x1), f64::from(y1)));
                        path.line_to(KPoint::new(f64::from(x0), f64::from(y1)));
                        path.close_path();
                    }
                    surface.renderer.push_clip_path(&path);
                }
                let cull: Vec<Rectangle> = redraw
                    .iter()
                    .map(|&(x0, y0, x1, y1)| Rectangle {
                        x: f32::from(x0) / sf,
                        y: f32::from(y0) / sf,
                        width: f32::from(x1 - x0) / sf,
                        height: f32::from(y1 - y0) / sf,
                    })
                    .collect();
                set_cull_rects(&cull);
                renderer.draw(&mut surface.renderer, viewport, background_color);
                surface.renderer.flush();
                clear_cull_rects();
                let t1 = perf.then(Instant::now);
                surface
                    .renderer
                    .render_to_pixmap(&mut surface.resources, &mut surface.scratch);
                // softbuffer の viewport 列スパンを dy ぶん行シフト（age==1＝前フレーム内容）。
                // viewport外（サイドバー/タイトル/プレイバー/レール/scrollbar）は触らず保持＝静止。
                let w = fb_w as usize;
                let c0v = px0 as usize;
                let spanv = (px1 - px0) as usize;
                let d = ady as usize;
                if dyi > 0 {
                    for y in (py0 as usize)..((py1 - strip_h) as usize) {
                        let src = (y + d) * w + c0v;
                        buffer.copy_within(src..src + spanv, y * w + c0v);
                    }
                } else {
                    for y in (((py0 as usize) + d)..(py1 as usize)).rev() {
                        let src = (y - d) * w + c0v;
                        buffer.copy_within(src..src + spanv, y * w + c0v);
                    }
                }
                // scratch の各再描画矩形（新出帯＋ガター）を softbuffer の同位置へコピー。
                {
                    let srcb = surface.scratch.data_as_u8_slice();
                    let dstb: &mut [u8] = bytemuck::cast_slice_mut(&mut buffer);
                    let rb = w * 4;
                    for &(x0, y0, x1, y1) in &redraw {
                        let co = x0 as usize * 4;
                        let len = (x1 - x0) as usize * 4;
                        for y in (y0 as usize)..(y1 as usize) {
                            let off = y * rb + co;
                            dstb[off..off + len].copy_from_slice(&srcb[off..off + len]);
                        }
                    }
                }
                let t2 = perf.then(Instant::now);
                // 静止へ戻る最初のフレームはフル描画でやり直す（framebuffer は scroll-copy 中に古い）。
                surface.prev_layers = None;
                surface.fb_valid = true;
                surface.last_scroll_y = spica_scroll_y();
                on_pre_present();
                let result = buffer.present().map_err(|_| compositor::SurfaceError::Lost);
                if perf {
                    let t4 = Instant::now();
                    let now_ns = PERF_START.get_or_init(Instant::now).elapsed().as_nanos() as u64;
                    fps_update(now_ns);
                    spica_perf_record(
                        (t1.unwrap() - t0.unwrap()).as_micros() as f64,
                        (t2.unwrap() - t1.unwrap()).as_micros() as f64,
                        (t4 - t2.unwrap()).as_micros() as f64,
                    );
                }
                return result;
            }
        }

        let full_viewport = Rectangle::with_size(viewport.logical_size());

        // 1. 現フレームの確定layers（merge込み）。
        let current_layers: Vec<layer::Layer> = renderer.layers().to_vec();

        // 2. ダメージ計算。初回・背景変化時はフル描画。
        // ※ダメージ部分描画は render_to_pixmap＋行コピー（旧 composite は廃止）＝MT安全なので
        //   MT時もダメージ経路を使える＝アイドル時は実変化領域だけを並列ラスタ。
        let damage: Vec<Rectangle> = if surface.fb_valid
            && surface.prev_bg == background_color
            && surface.prev_layers.is_some()
        {
            graphics::damage::group(
                graphics::damage::diff(
                    surface.prev_layers.as_ref().unwrap(),
                    &current_layers,
                    |layer: &layer::Layer| vec![layer.bounds],
                    layer::Layer::damage,
                ),
                full_viewport,
            )
        } else {
            vec![full_viewport]
        };

        let fb_w = surface.framebuffer.width();
        let fb_h = surface.framebuffer.height();

        // ダメージを「物理px・整数・framebuffer内クランプ」した矩形リストに（外接矩形に
        // まとめず個別保持）。離れた2変化（例：右上HUD＋下のシークバー）でも外接矩形が膨らんで
        // フル描画に落ちる問題を避ける＝実変化分だけを描く。
        let sf = viewport.scale_factor();
        let rects: Vec<(u16, u16, u16, u16)> = damage
            .iter()
            .map(|&u| {
                let phys = u * sf;
                let x0 = ((phys.x.floor() - 1.0).max(0.0) as u32).min(u32::from(fb_w));
                let y0 = ((phys.y.floor() - 1.0).max(0.0) as u32).min(u32::from(fb_h));
                let x1 = (((phys.x + phys.width).ceil() + 1.0).max(0.0) as u32)
                    .clamp(x0, u32::from(fb_w));
                let y1 = (((phys.y + phys.height).ceil() + 1.0).max(0.0) as u32)
                    .clamp(y0, u32::from(fb_h));
                (x0 as u16, y0 as u16, x1 as u16, y1 as u16)
            })
            .filter(|&(x0, y0, x1, y1)| x1 > x0 && y1 > y0)
            .collect();

        let full_area = f64::from(fb_w) * f64::from(fb_h);
        // 実ダメージ面積の合計（外接矩形ではなく各矩形の和）。
        let dmg_area: f64 = rects
            .iter()
            .map(|&(x0, y0, x1, y1)| f64::from(x1 - x0) * f64::from(y1 - y0))
            .sum();
        // scroll-copy から通常経路へ戻る初回は framebuffer が古い（scroll-copy は softbuffer 直書き）
        // ので必ずフル描画でやり直して framebuffer を再構築する。
        let force_full = surface.prev_was_scrollcopy;
        let nothing_changed = surface.fb_valid && rects.is_empty() && !force_full;
        // フル判定：初回/scroll-copy復帰/面積が半分超/矩形が多すぎ（クリップパス肥大回避）なら全描画。
        let is_full =
            !surface.fb_valid || force_full || dmg_area >= full_area * 0.5 || rects.len() > 16;

        if std::env::var_os("SPICA_DMG").is_some() {
            static N: AtomicU32 = AtomicU32::new(0);
            let c = N.fetch_add(1, Ordering::Relaxed);
            if c % 30 == 0 {
                eprintln!(
                    "[dmg] nothing={nothing_changed} full={is_full} rects={} area={:.0}%",
                    rects.len(),
                    dmg_area / full_area * 100.0
                );
            }
        }

        surface.renderer.reset();

        if !nothing_changed {
            if !is_full {
                // 複数ダメージ矩形を1つのクリップパス（各矩形=subpath）に。非重複なので
                // 塗り＝矩形の和集合＝実変化領域だけがラスタライズされる。
                use vello_cpu::kurbo::{BezPath, Point as KPoint};
                let mut path = BezPath::new();
                for &(x0, y0, x1, y1) in &rects {
                    path.move_to(KPoint::new(f64::from(x0), f64::from(y0)));
                    path.line_to(KPoint::new(f64::from(x1), f64::from(y0)));
                    path.line_to(KPoint::new(f64::from(x1), f64::from(y1)));
                    path.line_to(KPoint::new(f64::from(x0), f64::from(y1)));
                    path.close_path();
                }
                surface.renderer.push_clip_path(&path);
            }
            renderer.draw(&mut surface.renderer, viewport, background_color);
            surface.renderer.flush();
        }

        let t1 = perf.then(Instant::now);

        if !nothing_changed {
            if is_full {
                // フル: framebuffer を置換（render_to_pixmap がクリア＋全描画）。
                surface
                    .renderer
                    .render_to_pixmap(&mut surface.resources, &mut surface.framebuffer);
            } else {
                // ダメージ領域だけ scratch へ描き（clipで領域外は描かれない）、各矩形の行を
                // framebuffer へコピー（外側は不変）。外接矩形ではなく実矩形ごとに写す。
                surface
                    .renderer
                    .render_to_pixmap(&mut surface.resources, &mut surface.scratch);
                let w = fb_w as usize;
                let src = surface.scratch.data();
                let dst = surface.framebuffer.data_mut();
                for &(x0, y0, x1, y1) in &rects {
                    for y in (y0 as usize)..(y1 as usize) {
                        let span = (y * w + x0 as usize)..(y * w + x1 as usize);
                        dst[span.clone()].copy_from_slice(&src[span]);
                    }
                }
            }
        }

        let t2 = perf.then(Instant::now);

        // 3. framebuffer → softbuffer へコピー（全面）。render_to_pixmap は内部で
        // render_to_buffer を呼ぶだけ＝framebufferのバイト列はsoftbufferが受け取る形と同一。
        // よってスワップ不要の1:1バイトコピー（速い）。
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut buffer);
        dst.copy_from_slice(surface.framebuffer.data_as_u8_slice());

        // ダメージ矩形の可視化（DevToolsのpaint flashing相当）。flashトグルON時だけ softbuffer へ
        // 赤枠を直接描く。framebuffer には描かないので次フレームの全面コピーで消える＝点滅する。
        if spica_flash() {
            let w = fb_w as usize;
            let h = fb_h as usize;
            const RED: u32 = 0x00FF_0000;
            const TH: usize = 3;
            let px = &mut buffer[..];
            for &(x0, y0, x1, y1) in &rects {
                let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                for t in 0..TH {
                    if y0 + t < h {
                        for x in x0..x1 {
                            px[(y0 + t) * w + x] = RED;
                        }
                    }
                    if y1 > t {
                        let yy = y1 - 1 - t;
                        for x in x0..x1 {
                            px[yy * w + x] = RED;
                        }
                    }
                }
                for t in 0..TH {
                    if x0 + t < w {
                        for y in y0..y1 {
                            px[y * w + x0 + t] = RED;
                        }
                    }
                    if x1 > t {
                        let xx = x1 - 1 - t;
                        for y in y0..y1 {
                            px[y * w + xx] = RED;
                        }
                    }
                }
            }
        }

        surface.prev_layers = Some(current_layers);
        surface.prev_bg = background_color;
        surface.fb_valid = true;
        // scroll-copy の dy 基準（次に scroll-copy が効く時の前フレーム offset）。
        surface.last_scroll_y = spica_scroll_y();
        surface.prev_was_scrollcopy = false;

        let t3i = perf.then(Instant::now);

        on_pre_present();
        let result = buffer.present().map_err(|_| compositor::SurfaceError::Lost);

        // 計測ON時のみ記録。アプリ内HUDは廃止＝窓は1枚なので窓サイズの区別は不要。
        if perf {
            let t4 = Instant::now();
            // 実fps＝present間隔（PERF_START基準ns）。draw=iced→vello変換 /
            // raster=ダメージ領域ラスタライズ＋framebuffer合成 /
            // present=framebuffer→softbufferコピー＋赤枠＋提示（t2以降を全部含む＝正直な値）。
            let _ = t3i;
            // 実描画したフレームだけ fps に数える＝アイドル(中身変化なし・コピーのみ)の
            // Tick由来presentで実fpsが薄まらない。動かした時の実フレームレートが出る。
            if !nothing_changed {
                let now_ns = PERF_START.get_or_init(Instant::now).elapsed().as_nanos() as u64;
                fps_update(now_ns);
            }
            spica_perf_record(
                (t1.unwrap() - t0.unwrap()).as_micros() as f64,
                (t2.unwrap() - t1.unwrap()).as_micros() as f64,
                (t4 - t2.unwrap()).as_micros() as f64,
            );
        }

        result
    }

    fn screenshot(
        &mut self,
        renderer: &mut Self::Renderer,
        viewport: &iced_graphics::Viewport,
        background_color: core::Color,
    ) -> Vec<u8> {
        screenshot(renderer, viewport, background_color)
    }
}

impl renderer::Headless for Renderer {
    async fn new(settings: renderer::Settings, backend: Option<&str>) -> Option<Self>
    where
        Self: Sized,
    {
        if backend.is_some_and(|backend| !["vello-cpu", "vello_cpu", "software"].contains(&backend))
        {
            return None;
        }

        Some(Self::new(settings))
    }

    fn name(&self) -> String {
        "vello_cpu".to_owned()
    }

    fn screenshot(
        &mut self,
        size: core::Size<u32>,
        scale_factor: f32,
        background_color: core::Color,
    ) -> Vec<u8> {
        screenshot(
            self,
            &Viewport::with_physical_size(size, scale_factor),
            background_color,
        )
    }
}

fn screenshot(renderer: &mut Renderer, viewport: &Viewport, background_color: Color) -> Vec<u8> {
    let mut vello = vello_cpu::RenderContext::new(
        viewport.physical_width() as u16,
        viewport.physical_height() as u16,
    );

    let _ = renderer.layers(); // merge してから描く（draw は merge しない）
    renderer.draw(&mut vello, viewport, background_color);
    vello.flush();

    let mut screenshot =
        vec![0; (viewport.physical_width() * viewport.physical_height()) as usize * 4];

    vello.render_to_buffer(
        &mut vello_cpu::Resources::new(),
        &mut screenshot,
        viewport.physical_width() as u16,
        viewport.physical_height() as u16,
        vello_cpu::RenderMode::OptimizeQuality,
    );

    for i in 0..screenshot.len() / 4 {
        screenshot.swap(i * 4, i * 4 + 2);
    }

    screenshot
}
