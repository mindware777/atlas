//! Developer panel, for development builds (`AppDesc::dev_tools`).
//!
//! F12 cycles: off → stats (frame rate and timings in a corner, the game
//! keeps its input) → panel (stats, renderer counters, live render options
//! and rows the game adds in [`Game::dev`](crate::Game::dev); the panel
//! takes the keyboard) → off.
//!
//! Panel keys: Up/Down select, Left/Right change, Enter/Space toggle or
//! press, Escape closes.
//!
//! `ATLAS_DEV=1` turns the panel on in any build; `stats` or `panel`
//! also opens it in that mode at startup.
//!
//! Render options apply at once and last until exit; "save" writes the ones
//! that are settings into the settings file (shadow resolution applies
//! after a restart).

use atlas_platform::Key;
use atlas_render::{Color, DebugView, Quality, UiList};

use crate::{Engine, Input, Settings};

/// Immediate-mode rows: call the widget functions every frame, in the same
/// order. Widgets edit the value in place and return true when it changed
/// this frame (buttons: when pressed).
pub struct DevUi<'a> {
    rows: &'a mut Vec<Row>,
    sel: usize,
    action: Action,
    items: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    None,
    Left,
    Right,
    Activate,
}

enum Row {
    Section(String),
    Text { name: String, value: String },
    Item { name: String, value: String, selected: bool },
    Graph,
}

impl DevUi<'_> {
    pub fn section(&mut self, title: &str) {
        self.rows.push(Row::Section(title.to_owned()));
    }

    /// A read-only name/value line.
    pub fn text(&mut self, name: &str, value: impl std::fmt::Display) {
        self.rows.push(Row::Text { name: name.to_owned(), value: value.to_string() });
    }

    /// Next selectable row; the action applies if it is the selected one.
    fn item(&mut self) -> (bool, Action) {
        let i = self.items;
        self.items += 1;
        let selected = i == self.sel;
        (selected, if selected { self.action } else { Action::None })
    }

    fn push(&mut self, name: &str, value: String, selected: bool) {
        self.rows.push(Row::Item { name: name.to_owned(), value, selected });
    }

    pub fn toggle(&mut self, name: &str, value: &mut bool) -> bool {
        let (selected, action) = self.item();
        let changed = action != Action::None;
        if changed {
            *value = !*value;
        }
        self.push(name, (if *value { "on" } else { "off" }).into(), selected);
        changed
    }

    /// Left/Right step by `step` within `min..=max`.
    pub fn slider(&mut self, name: &str, value: &mut f32, min: f32, max: f32, step: f32) -> bool {
        let (selected, action) = self.item();
        let old = *value;
        match action {
            Action::Left => *value = (*value - step).max(min),
            Action::Right => *value = (*value + step).min(max),
            _ => {}
        }
        // Snap so repeated steps don't drift.
        if *value != old {
            *value = ((*value - min) / step).round() * step + min;
        }
        let digits = if step.fract() == 0.0 { 0 } else { 2 };
        self.push(name, format!("{value:.digits$}"), selected);
        *value != old
    }

    /// Left/Right (and Enter, wrapping) pick one of `options`.
    pub fn choice(&mut self, name: &str, index: &mut usize, options: &[&str]) -> bool {
        let (selected, action) = self.item();
        let n = options.len().max(1);
        let old = *index;
        match action {
            Action::Left => *index = index.saturating_sub(1),
            Action::Right => *index = (*index + 1).min(n - 1),
            Action::Activate => *index = (*index + 1) % n,
            Action::None => {}
        }
        let label = options.get(*index).copied().unwrap_or("?");
        self.push(name, format!("< {label} >"), selected);
        *index != old
    }

    pub fn button(&mut self, name: &str) -> bool {
        let (selected, action) = self.item();
        self.push(name, String::new(), selected);
        action == Action::Activate
    }

    fn graph(&mut self) {
        self.rows.push(Row::Graph);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Stats,
    Panel,
}

const HISTORY: usize = 240;
const SHADOW_SIZES: [u32; 4] = [1024, 2048, 4096, 8192];
const FILTERS: [&str; 4] = ["hard", "3x3", "5x5", "7x7"];

pub(crate) struct DevPanel {
    mode: Mode,
    sel: usize,
    items: usize,
    action: Action,
    /// Raw frame times, milliseconds (ring).
    history: [f32; HISTORY],
    head: usize,
    gpu_ms: f32,
    rows: Vec<Row>,
    /// Shadow resolution to save (applies after a restart).
    shadow_res: u32,
    /// Message after saving, with its remaining time.
    note: Option<(String, f32)>,
}

impl DevPanel {
    /// `open`: start in the stats (`"stats"`) or panel (`"panel"`) mode.
    pub(crate) fn new(settings: &Settings, open: &str) -> Self {
        Self {
            mode: match open {
                "stats" => Mode::Stats,
                "panel" => Mode::Panel,
                _ => Mode::Off,
            },
            sel: 0,
            items: 0,
            action: Action::None,
            history: [0.0; HISTORY],
            head: 0,
            gpu_ms: 0.0,
            rows: Vec::new(),
            shadow_res: settings.shadow_resolution,
            note: None,
        }
    }

    /// Handles the panel keys. Returns true if the game must not see this
    /// frame's input (panel open, or closed by this frame's Escape).
    pub(crate) fn input(&mut self, input: &Input) -> bool {
        if input.was_pressed(Key::F12) {
            self.mode = match self.mode {
                Mode::Off => Mode::Stats,
                Mode::Stats => Mode::Panel,
                Mode::Panel => Mode::Off,
            };
            return true;
        }
        self.action = Action::None;
        if self.mode != Mode::Panel {
            return false;
        }
        if input.was_pressed(Key::Escape) {
            self.mode = Mode::Off;
            return true;
        }
        let n = self.items.max(1);
        if input.was_pressed(Key::Up) {
            self.sel = (self.sel + n - 1) % n;
        }
        if input.was_pressed(Key::Down) {
            self.sel = (self.sel + 1) % n;
        }
        self.action = if input.was_pressed(Key::Left) {
            Action::Left
        } else if input.was_pressed(Key::Right) {
            Action::Right
        } else if input.was_pressed(Key::Enter) || input.was_pressed(Key::Space) {
            Action::Activate
        } else {
            Action::None
        };
        true
    }

    pub(crate) fn record(&mut self, frame_ms: f32, gpu_ms: Option<f32>) {
        self.history[self.head] = frame_ms;
        self.head = (self.head + 1) % HISTORY;
        if let Some(g) = gpu_ms {
            self.gpu_ms += (g - self.gpu_ms) * 0.05;
        }
    }

    /// Builds and draws the overlay. `game_rows` adds the game's rows.
    pub(crate) fn frame(&mut self, engine: &mut Engine, dt: f32, game_rows: impl FnOnce(&mut Engine, &mut DevUi<'_>)) {
        if let Some((_, t)) = &mut self.note {
            *t -= dt;
            if *t <= 0.0 {
                self.note = None;
            }
        }
        if self.mode == Mode::Off {
            return;
        }
        let mut rows = std::mem::take(&mut self.rows);
        rows.clear();
        let mut ui = DevUi { rows: &mut rows, sel: self.sel, action: self.action, items: 0 };
        self.stats_rows(engine, &mut ui);
        if self.mode == Mode::Panel {
            self.render_rows(engine, &mut ui);
            game_rows(engine, &mut ui);
        }
        self.items = ui.items;
        self.sel = self.sel.min(self.items.saturating_sub(1));
        self.draw(engine.renderer().ui(), &rows);
        self.rows = rows;
    }

    fn stats_rows(&self, engine: &mut Engine, ui: &mut DevUi<'_>) {
        let ft = engine.frame_time().max(1e-6);
        let samples: Vec<f32> = self.history.iter().copied().filter(|&v| v > 0.0).collect();
        let max = samples.iter().copied().fold(0.0f32, f32::max);
        let min = samples.iter().copied().fold(f32::INFINITY, f32::min);
        ui.text("fps", format!("{:.0}  ({:.2} ms)", 1.0 / ft, ft * 1000.0));
        if !samples.is_empty() {
            ui.text("min / max", format!("{min:.1} / {max:.1} ms"));
        }
        let t = engine.timings();
        ui.text("cpu", format!("wait {:.1}  game {:.1}  render {:.1}", t.wait, t.update, t.render));
        let gpu = engine.renderer.gpu_time_ms().map_or("n/a".into(), |_| format!("{:.2} ms", self.gpu_ms));
        ui.text("gpu", gpu);
        ui.graph();
    }

    fn render_rows(&mut self, engine: &mut Engine, ui: &mut DevUi<'_>) {
        let r = &mut engine.renderer;
        let s = r.stats();
        let (w, h) = r.render_extent();
        ui.section("scene");
        ui.text("draws", format!("{} submitted, {} visible", s.submitted, s.visible));
        ui.text("calls", format!("{} (+{} shadow instances)", s.draw_calls, s.shadow_instances));
        ui.text("triangles", format_count(s.triangles));
        ui.text("resolution", format!("{w}x{h}, shadow {}", r.shadow_resolution()));

        ui.section("render");
        let mut q = *r.quality();
        let mut view = DebugView::ALL.iter().position(|&v| v == q.view).unwrap_or(0);
        let names = DebugView::ALL.map(DebugView::name);
        if ui.choice("view", &mut view, &names) {
            q.view = DebugView::ALL[view];
        }
        ui.toggle("shadows", &mut q.shadows);
        let mut filter = q.shadow_filter as usize;
        if ui.choice("shadow filter", &mut filter, &FILTERS) {
            q.shadow_filter = filter as u32;
        }
        ui.toggle("local lights", &mut q.local_lights);
        let mut lights = q.max_lights as f32;
        if ui.slider("max lights", &mut lights, 1.0, 16.0, 1.0) {
            q.max_lights = lights as u32;
        }
        ui.toggle("fog", &mut q.fog);
        ui.slider("draw distance", &mut q.draw_distance, 0.25, 4.0, 0.25);
        ui.slider("exposure", &mut q.exposure, 0.25, 4.0, 0.25);
        if q != *r.quality() {
            r.set_quality(q);
        }
        let mut vsync = r.vsync();
        if ui.toggle("vsync", &mut vsync) {
            r.set_vsync(vsync);
        }
        let mut size = SHADOW_SIZES.iter().position(|&v| v == self.shadow_res).unwrap_or(1);
        let labels = SHADOW_SIZES.map(|v| if v == r.shadow_resolution() { format!("{v}") } else { format!("{v} (restart)") });
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        if ui.choice("shadow map", &mut size, &labels) {
            self.shadow_res = SHADOW_SIZES[size];
        }
        if ui.button("reset") {
            r.set_quality(Quality::default());
        }
        if ui.button("save to settings") {
            self.note = Some((save(engine, self.shadow_res), 3.0));
        }
        if let Some((note, _)) = &self.note {
            ui.text("", note);
        }
    }

    fn draw(&self, ui: &mut UiList, rows: &[Row]) {
        let (_, h) = ui.size();
        let s = (h / 540.0).round().max(1.0);
        let line = UiList::line_height(s);
        let pad = 6.0 * s;
        let col = 20.0 * 6.0 * s;
        let width = 54.0 * 6.0 * s;
        let graph_h = 30.0 * s;
        let height = rows.iter().map(|r| if matches!(r, Row::Graph) { graph_h + 4.0 * s } else { line }).sum::<f32>() + pad * 2.0;
        let (x0, y0) = (pad, pad);
        ui.rect(x0, y0, width, height, Color::rgba(10, 12, 16, 210));
        let mut y = y0 + pad;
        let x = x0 + pad;
        for row in rows {
            match row {
                Row::Section(t) => {
                    ui.rect(x, y + line - 3.0 * s, width - pad * 2.0, s, Color::rgba(255, 170, 60, 90));
                    ui.text(x, y, s, Color::rgba(255, 170, 60, 255), &t.to_uppercase());
                }
                Row::Text { name, value } => {
                    ui.text(x, y, s, Color::rgba(150, 156, 166, 255), name);
                    ui.text(x + col, y, s, Color::WHITE, value);
                }
                Row::Item { name, value, selected } => {
                    if *selected {
                        ui.rect(x - 2.0 * s, y - s, width - pad * 2.0 + 4.0 * s, line, Color::rgba(255, 170, 60, 60));
                        ui.text(x - 2.0 * s - 6.0 * s, y, s, Color::rgba(255, 170, 60, 255), ">");
                    }
                    ui.text(x, y, s, Color::rgba(200, 204, 210, 255), name);
                    ui.text(x + col, y, s, Color::WHITE, value);
                }
                Row::Graph => {
                    self.draw_graph(ui, x, y, width - pad * 2.0, graph_h);
                    y += graph_h + 4.0 * s - line;
                }
            }
            y += line;
        }
    }

    /// Frame times, oldest left; the lines mark 60 and 30 fps.
    fn draw_graph(&self, ui: &mut UiList, x: f32, y: f32, w: f32, h: f32) {
        ui.rect(x, y, w, h, Color::rgba(0, 0, 0, 120));
        let top = 50.0; // ms at the top edge
        let bar = w / HISTORY as f32;
        for i in 0..HISTORY {
            let ms = self.history[(self.head + i) % HISTORY];
            if ms <= 0.0 {
                continue;
            }
            let bh = (ms / top).min(1.0) * h;
            let c = if ms <= 17.5 {
                Color::rgba(90, 200, 110, 230)
            } else if ms <= 34.0 {
                Color::rgba(230, 190, 60, 230)
            } else {
                Color::rgba(230, 70, 60, 230)
            };
            ui.rect(x + i as f32 * bar, y + h - bh, bar.max(1.0), bh, c);
        }
        for ms in [1000.0 / 60.0, 1000.0 / 30.0] {
            ui.rect(x, y + h - ms / top * h, w, 1.0, Color::rgba(255, 255, 255, 70));
        }
    }
}

fn format_count(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}k", n as f64 / 1e3),
        _ => format!("{:.2}M", n as f64 / 1e6),
    }
}

/// Writes the render settings into the settings file, keeping whatever
/// else it holds (the game may have changed other settings for the next
/// start). Returns a message for the panel.
fn save(engine: &Engine, shadow_res: u32) -> String {
    let path = &engine.settings_path;
    let mut s = match Settings::load_or_create(path) {
        Ok(s) => s,
        Err(e) => return format!("not saved: {e}"),
    };
    let q = engine.renderer.quality();
    s.shadow_resolution = shadow_res;
    s.shadow_filter = q.shadow_filter;
    s.draw_distance = q.draw_distance;
    s.vsync = engine.renderer.vsync();
    match s.save(path) {
        Ok(()) => "saved".into(),
        Err(e) => format!("not saved: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs one frame of rows with `sel` selected and `action` applied.
    fn frame<R>(sel: usize, action: Action, f: impl FnOnce(&mut DevUi<'_>) -> R) -> usize {
        let mut rows = Vec::new();
        let mut ui = DevUi { rows: &mut rows, sel, action, items: 0 };
        f(&mut ui);
        ui.items
    }

    #[test]
    fn only_the_selected_row_changes() {
        let (mut a, mut b) = (false, false);
        let n = frame(1, Action::Activate, |ui| {
            ui.text("info", 1);
            ui.toggle("a", &mut a);
            ui.toggle("b", &mut b);
        });
        assert_eq!(n, 2, "text rows are not selectable");
        assert!(!a && b);
    }

    #[test]
    fn slider_steps_and_clamps() {
        let mut v = 1.0;
        frame(0, Action::Right, |ui| assert!(ui.slider("v", &mut v, 0.25, 1.5, 0.25)));
        assert_eq!(v, 1.25);
        frame(0, Action::Right, |ui| ui.slider("v", &mut v, 0.25, 1.5, 0.25));
        frame(0, Action::Right, |ui| ui.slider("v", &mut v, 0.25, 1.5, 0.25));
        assert_eq!(v, 1.5);
        frame(0, Action::Left, |ui| ui.slider("v", &mut v, 0.25, 1.5, 0.25));
        assert_eq!(v, 1.25);
    }

    #[test]
    fn choice_moves_and_wraps_on_enter() {
        let mut i = 0;
        frame(0, Action::Left, |ui| assert!(!ui.choice("c", &mut i, &["a", "b", "c"])));
        frame(0, Action::Right, |ui| ui.choice("c", &mut i, &["a", "b", "c"]));
        assert_eq!(i, 1);
        frame(0, Action::Activate, |ui| ui.choice("c", &mut i, &["a", "b", "c"]));
        frame(0, Action::Activate, |ui| ui.choice("c", &mut i, &["a", "b", "c"]));
        assert_eq!(i, 0);
    }

    #[test]
    fn button_fires_on_activate_only() {
        frame(0, Action::Right, |ui| assert!(!ui.button("b")));
        frame(0, Action::Activate, |ui| assert!(ui.button("b")));
    }

    #[test]
    fn f12_cycles_and_the_panel_takes_input() {
        let mut p = DevPanel::new(&Settings::default(), "");
        let mut input = Input::new();
        let mut press = |p: &mut DevPanel, k: Key| {
            input.begin_frame();
            input.key_down(k);
            let captured = p.input(&input);
            input.key_up(k);
            captured
        };
        assert!(!press(&mut p, Key::W), "closed: the game keeps its keys");
        assert!(press(&mut p, Key::F12));
        assert!(p.mode == Mode::Stats);
        assert!(!press(&mut p, Key::W), "stats only: the game keeps its keys");
        assert!(press(&mut p, Key::F12));
        assert!(p.mode == Mode::Panel);
        p.items = 3;
        assert!(press(&mut p, Key::W), "panel open: keys are taken");
        assert!(press(&mut p, Key::Up));
        assert_eq!(p.sel, 2, "up from the top wraps");
        assert!(press(&mut p, Key::Escape), "the closing Escape is not passed on");
        assert!(p.mode == Mode::Off);
    }
}
