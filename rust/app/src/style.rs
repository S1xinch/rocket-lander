//! Fonts and egui widget colours from the theme (the Python app drew its own buttons with the same tokens).

use crate::theme::Theme;
use eframe::egui::{self, Context, CornerRadius, FontData, FontDefinitions, FontFamily, Stroke};
use std::sync::Arc;

/// Inter for text, Inter Display for big numbers, JetBrains Mono for figures, as in assets/fonts.
pub fn fonts(ctx: &Context) {
    let mut f = FontDefinitions::default();
    for (name, bytes) in [
        ("regular", &include_bytes!("../../../assets/fonts/Inter-Regular.otf")[..]),
        ("semibold", &include_bytes!("../../../assets/fonts/Inter-SemiBold.otf")[..]),
        ("display", &include_bytes!("../../../assets/fonts/InterDisplay-Bold.otf")[..]),
        ("mono", &include_bytes!("../../../assets/fonts/JetBrainsMono-Bold.ttf")[..]),
    ] {
        f.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
        f.families.insert(FontFamily::Name(name.into()), vec![name.into()]);
    }
    f.families.entry(FontFamily::Proportional).or_default().insert(0, "regular".into());
    ctx.set_fonts(f);
}

pub fn apply(ctx: &Context, t: &Theme) {
    let mut v = if t.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    let r = CornerRadius::same(3);
    v.override_text_color = Some(t.ink);
    v.panel_fill = t.panel;
    v.window_fill = t.panel;
    v.selection.bg_fill = t.btn_on;
    v.selection.stroke = Stroke::new(1.0, t.btn_on_text);
    for (w, fill) in [
        (&mut v.widgets.inactive, t.btn),
        (&mut v.widgets.hovered, t.btn_hover),
        (&mut v.widgets.active, t.btn_hover),
        (&mut v.widgets.open, t.btn_hover),
    ] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::new(1.0, t.btn_line);
        w.fg_stroke = Stroke::new(1.0, t.ink);
        w.corner_radius = r;
    }
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, t.ink);
    ctx.set_visuals(v);
    ctx.all_styles_mut(|s| {
        s.text_styles.insert(egui::TextStyle::Body, egui::FontId::new(14.0, FontFamily::Proportional));
        s.text_styles.insert(egui::TextStyle::Button, egui::FontId::new(14.0, FontFamily::Proportional));
    });
}
