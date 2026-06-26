use crate::core::renderer::Quad;
use crate::core::{self, Background, Color, Point, Rectangle, Svg, Transformation};
use crate::graphics::layer;
use crate::graphics::text::{Editor, Paragraph, Text};
use crate::graphics::{self, Image};

#[cfg(feature = "geometry")]
use crate::geometry;

use std::sync::Arc;

pub type Stack = layer::Stack<Layer>;

#[derive(Debug, Clone)]
pub struct Layer {
    pub bounds: Rectangle,
    pub quads: Vec<(Quad, Background)>,
    #[cfg(feature = "geometry")]
    pub primitives: Vec<Item<geometry::Primitive>>,
    pub images: Vec<Image>,
    pub text: Vec<Item<Text>>,
}

impl Layer {
    pub fn draw_quad(
        &mut self,
        mut quad: Quad,
        background: Background,
        transformation: Transformation,
    ) {
        quad.bounds = quad.bounds * transformation;
        self.quads.push((quad, background));
    }

    pub fn draw_paragraph(
        &mut self,
        paragraph: &Paragraph,
        position: Point,
        color: Color,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        let paragraph = Text::Paragraph {
            paragraph: paragraph.downgrade(),
            position,
            color,
            clip_bounds,
            transformation,
        };

        self.text.push(Item::Live(paragraph));
    }

    pub fn draw_editor(
        &mut self,
        editor: &Editor,
        position: Point,
        color: Color,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        let editor = Text::Editor {
            editor: editor.downgrade(),
            position,
            color,
            clip_bounds,
            transformation,
        };

        self.text.push(Item::Live(editor));
    }

    pub fn draw_text(
        &mut self,
        text: core::Text,
        position: Point,
        color: Color,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        let text = Text::Cached {
            content: text.content,
            bounds: Rectangle::new(position, text.bounds) * transformation,
            color,
            size: text.size * transformation.scale_factor(),
            line_height: text.line_height.to_absolute(text.size) * transformation.scale_factor(),
            font: text.font,
            align_x: text.align_x,
            align_y: text.align_y,
            shaping: text.shaping,
            wrapping: text.wrapping,
            ellipsis: text.ellipsis,
            clip_bounds: clip_bounds * transformation,
        };

        self.text.push(Item::Live(text));
    }

    pub fn draw_text_raw(&mut self, raw: graphics::text::Raw, transformation: Transformation) {
        let raw = Text::Raw {
            raw,
            transformation,
        };

        self.text.push(Item::Live(raw));
    }

    pub fn draw_text_group(
        &mut self,
        text: Vec<Text>,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        self.text
            .push(Item::Group(text, clip_bounds, transformation));
    }

    pub fn draw_text_cache(
        &mut self,
        text: Arc<[Text]>,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        self.text
            .push(Item::Cached(text, clip_bounds, transformation));
    }

    pub fn draw_image(&mut self, image: Image, transformation: Transformation) {
        match image {
            Image::Raster {
                image,
                bounds,
                clip_bounds,
            } => {
                self.draw_raster(image, bounds, clip_bounds, transformation);
            }
            Image::Vector {
                svg,
                bounds,
                clip_bounds,
            } => {
                self.draw_svg(svg, bounds, clip_bounds, transformation);
            }
        }
    }

    pub fn draw_raster(
        &mut self,
        image: core::Image,
        bounds: Rectangle,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        let image = Image::Raster {
            image: core::Image {
                border_radius: image.border_radius * transformation.scale_factor(),
                ..image
            },
            bounds: bounds * transformation,
            clip_bounds: clip_bounds * transformation,
        };

        self.images.push(image);
    }

    pub fn draw_svg(
        &mut self,
        svg: Svg,
        bounds: Rectangle,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        let svg = Image::Vector {
            svg,
            bounds: bounds * transformation,
            clip_bounds: clip_bounds * transformation,
        };

        self.images.push(svg);
    }

    #[cfg(feature = "geometry")]
    pub fn draw_primitive_group(
        &mut self,
        primitives: Vec<geometry::Primitive>,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        self.primitives.push(Item::Group(
            primitives,
            clip_bounds * transformation,
            transformation,
        ));
    }

    #[cfg(feature = "geometry")]
    pub fn draw_primitive_cache(
        &mut self,
        primitives: Arc<[geometry::Primitive]>,
        clip_bounds: Rectangle,
        transformation: Transformation,
    ) {
        self.primitives.push(Item::Cached(
            primitives,
            clip_bounds * transformation,
            transformation,
        ));
    }

    /// 前フレームと今フレームの差分（変化した矩形）を返す（旧 iced_tiny_skia から移植）。
    /// 静止画面で一部だけ動く時（シークバー/マーキー/ホバー）に小さな差分を返す。
    /// スクロール時は中身が全部動くので実質フルダメージになる。
    pub fn damage(previous: &Self, current: &Self) -> Vec<Rectangle> {
        if previous.bounds != current.bounds {
            return vec![previous.bounds, current.bounds];
        }

        // quad の可視範囲はドロップシャドウ（fill_blurred_rounded_rect）で bounds の外側
        // （offset＋ぼかし）まで広がる。ダメージにその広がりを含めないと影の残像が残る。
        let quad_bounds = |quad: &Quad| -> Rectangle {
            let mut b = quad.bounds;
            let s = quad.shadow;
            if s.color.a > 0.0 {
                // fill_blurred_rounded_rect は std_dev*2.5 だけ外へ広がる（kernel_size）。
                let ext = 2.5 * s.blur_radius + 1.0;
                let x0 = (quad.bounds.x + s.offset.x - ext).min(b.x);
                let y0 = (quad.bounds.y + s.offset.y - ext).min(b.y);
                let x1 = (quad.bounds.x + s.offset.x + quad.bounds.width + ext).max(b.x + b.width);
                let y1 =
                    (quad.bounds.y + s.offset.y + quad.bounds.height + ext).max(b.y + b.height);
                b = Rectangle {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                };
            }
            b
        };

        // 位置ベースの damage::list/diff だと、hoverでアイコン/下線/ツールチップ等が増減した時に
        // ズレた以降の同一要素まで「変化」と誤判定して周囲を巻き込む。共通prefix/suffix差分にして
        // 中央（実際に増減/変化した分）だけをダメージにする。
        let mut damage = diff_ps(
            &previous.quads,
            &current.quads,
            |(quad_a, bg_a), (quad_b, bg_b)| quad_a == quad_b && bg_a == bg_b,
            |(quad, _)| {
                quad_bounds(quad)
                    .expand(1.0)
                    .intersection(&current.bounds)
                    .into_iter()
                    .collect()
            },
        );

        let text = diff_ps(
            &previous.text,
            &current.text,
            item_eq,
            |item| {
                item.as_slice()
                    .iter()
                    .filter_map(Text::visible_bounds)
                    .map(|bounds| bounds * item.transformation())
                    .collect()
            },
        );

        let images = diff_ps(
            &previous.images,
            &current.images,
            |a, b| Image::eq(a, b),
            |image| vec![image.bounds().expand(1.0)],
        );

        damage.extend(text);
        damage.extend(images);

        #[cfg(feature = "geometry")]
        {
            let primitives = diff_ps(
                &previous.primitives,
                &current.primitives,
                prim_item_eq,
                |item| match item {
                    Item::Live(primitive) => vec![primitive.visible_bounds()],
                    // Group（非キャッシュcanvas＝JumpRail等）はプリミティブ個別ではなく canvas 全体
                    // (group_bounds)をダメージにする。各図形範囲だけだと透明な余白（中央寄せ文字の
                    // 左右マージン等）が取りこぼされ、scroll-copy の blit で動いてしまうため。
                    Item::Group(_, group_bounds, _) => vec![*group_bounds],
                    // Cached の bounds は格納時に既に clip_bounds*transformation（＝画面座標）。
                    // ここで再度 transformation を掛けると二重適用で矩形が画面外を指し、
                    // 再生中にシークバーだけ変化した時にダメージが実領域を外す（＝動かない）。
                    Item::Cached(_, bounds, _) => vec![*bounds],
                },
            );
            damage.extend(primitives);
        }

        damage
    }
}

/// 共通prefix/suffix差分。前後で一致する両端を除き、中央（挿入/削除/変更）の要素の bounds だけを
/// 返す。位置(index)ベースの差分と違い、中央で要素が増減してもズレた以降の同一要素を巻き込まない。
/// `eq` は「見た目が同一なら true」（保守的＝取りこぼし＝描き残しは起きない）。O(n)。
fn diff_ps<T>(
    prev: &[T],
    cur: &[T],
    eq: impl Fn(&T, &T) -> bool,
    bounds: impl Fn(&T) -> Vec<Rectangle>,
) -> Vec<Rectangle> {
    let (pn, cn) = (prev.len(), cur.len());
    let mut pre = 0;
    while pre < pn && pre < cn && eq(&prev[pre], &cur[pre]) {
        pre += 1;
    }
    let mut suf = 0;
    while suf < pn - pre && suf < cn - pre && eq(&prev[pn - 1 - suf], &cur[cn - 1 - suf]) {
        suf += 1;
    }
    let mut out = Vec::new();
    for t in &prev[pre..pn - suf] {
        out.extend(bounds(t));
    }
    for t in &cur[pre..cn - suf] {
        out.extend(bounds(t));
    }
    out
}

/// Item<T> の見た目同一判定（T: PartialEq 用＝text）。
fn item_eq<T: PartialEq>(a: &Item<T>, b: &Item<T>) -> bool {
    match (a, b) {
        (Item::Live(x), Item::Live(y)) => x == y,
        (Item::Cached(c1, b1, t1), Item::Cached(c2, b2, t2)) => {
            Arc::ptr_eq(c1, c2) && b1 == b2 && t1 == t2
        }
        (Item::Group(g1, b1, t1), Item::Group(g2, b2, t2)) => g1 == g2 && b1 == b2 && t1 == t2,
        _ => false,
    }
}

/// Item<T> の同一判定（T: PartialEq 不要＝geometry::Primitive 用。Cachedのみ Arc 比較、他は変化扱い）。
#[cfg(feature = "geometry")]
fn prim_item_eq<T>(a: &Item<T>, b: &Item<T>) -> bool {
    match (a, b) {
        (Item::Cached(c1, b1, t1), Item::Cached(c2, b2, t2)) => {
            Arc::ptr_eq(c1, c2) && b1 == b2 && t1 == t2
        }
        _ => false,
    }
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            bounds: Rectangle::INFINITE,
            quads: Vec::new(),
            #[cfg(feature = "geometry")]
            primitives: Vec::new(),
            text: Vec::new(),
            images: Vec::new(),
        }
    }
}

impl graphics::Layer for Layer {
    fn with_bounds(bounds: Rectangle) -> Self {
        Self {
            bounds,
            ..Self::default()
        }
    }

    fn bounds(&self) -> Rectangle {
        self.bounds
    }

    fn flush(&mut self) {}

    fn resize(&mut self, bounds: Rectangle) {
        self.bounds = bounds;
    }

    fn reset(&mut self) {
        self.bounds = Rectangle::INFINITE;

        self.quads.clear();
        #[cfg(feature = "geometry")]
        self.primitives.clear();
        self.text.clear();
        self.images.clear();
    }

    fn start(&self) -> usize {
        if !self.quads.is_empty() {
            return 1;
        }

        #[cfg(feature = "geometry")]
        if !self.primitives.is_empty() {
            return 2;
        }

        if !self.images.is_empty() {
            return 3;
        }

        if !self.text.is_empty() {
            return 4;
        }

        usize::MAX
    }

    fn end(&self) -> usize {
        if !self.text.is_empty() {
            return 4;
        }

        if !self.images.is_empty() {
            return 3;
        }

        #[cfg(feature = "geometry")]
        if !self.primitives.is_empty() {
            return 2;
        }

        if !self.quads.is_empty() {
            return 1;
        }

        0
    }

    fn merge(&mut self, layer: &mut Self) {
        self.quads.append(&mut layer.quads);
        #[cfg(feature = "geometry")]
        self.primitives.append(&mut layer.primitives);
        self.text.append(&mut layer.text);
        self.images.append(&mut layer.images);
    }
}

#[derive(Debug, Clone)]
pub enum Item<T> {
    Live(T),
    Group(Vec<T>, Rectangle, Transformation),
    Cached(Arc<[T]>, Rectangle, Transformation),
}

impl<T> Item<T> {
    pub fn transformation(&self) -> Transformation {
        match self {
            Item::Live(_) => Transformation::IDENTITY,
            Item::Group(_, _, transformation) | Item::Cached(_, _, transformation) => {
                *transformation
            }
        }
    }

    pub fn clip_bounds(&self) -> Rectangle {
        match self {
            Item::Live(_) => Rectangle::INFINITE,
            Item::Group(_, clip_bounds, _) | Item::Cached(_, clip_bounds, _) => *clip_bounds,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        match self {
            Item::Live(item) => std::slice::from_ref(item),
            Item::Group(group, _, _) => group.as_slice(),
            Item::Cached(cache, _, _) => cache,
        }
    }
}
