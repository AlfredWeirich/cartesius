# Kritisches Code-Review: `cartesius` (`tiny_plot_lib` v0.2.1)

**Datum:** 2026-12-10  
**Scope:** Vollständiges Review von `Cargo.toml`, `src/lib.rs`, den Binaries (`src/main.rs`, `src/simplest.rs`, `src/scatter.rs`, `src/scatter_3d.rs`, `src/scatter3d_rotate.rs`), `Readme.md` sowie der Repository-Struktur (`.gitignore`).

---

## 1. Executive Summary & Status der Qualitätsprüfung

### Projektprofil
`cartesius` (v0.2.1, Rust Edition 2024) stellt ein Multi-Chart-Grid-Widget auf Basis von `iced 0.13.1`, `plotters 0.3.7`, `plotters-iced 0.11.0` und `image 0.25` bereit. Ziel ist ein einfaches, cache-gestütztes Raster für 2D-Linien-/Scatter-Plots, 3D-Scatter-/Linien-Plots und rohe RGB-Bilder.

### Stärken des aktuellen Entwurfs
- **Klare Grundabstraktion:** Die Vereinheitlichung über `GridItem` (`Chart`, `Chart3D`, `Image`) ermöglicht heterogene Dashboards mit minimalem UI-Boilerplate.
- **Sinnvolle Basisstrukturen:** Der Einsatz von `VecDeque` für Sliding-Window-Zeitreihen in `Series` und die Integration von `iced::widget::canvas::Cache` adressieren typische Echtzeit-Anforderungen.
- **Ergonomische Einstiegspunkte:** Builder-Methoden (`SingleChart::new(...).series(...)`) und `run_static` senken die Einstiegshürde für Prototypen.

### Automatisierte Qualitätsprüfung (Ist-Zustand)

| Prüfung | Ergebnis | Details |
| :--- | :--- | :--- |
| `cargo check --tests` | **Kompiliert mit Warnungen** | 3× `unused_imports` in `src/scatter3d_rotate.rs` (`subscription`, `run_static`, `PointData`/`RawImage`/`Series`/`SingleChart`) sowie transitive Future-Incompatibility-Warnung (`block v0.1.6`). |
| `cargo clippy --all-targets -- -D warnings` | **Fehlgeschlagen (Exit-Code 101)** | **10 Fehler** in `src/lib.rs` (4× `collapsible_if`, 4× `unnecessary_cast`, 2× `manual_clamp`) sowie **5 Warnungen** in den Binaries (3× `unused_imports` in `src/scatter3d_rotate.rs`, 2× `vec_init_then_push` in `src/main.rs` und `src/scatter.rs`). |
| `cargo test` | **0 Tests** | 0 Unit-Tests, 0 Integrationstests, 0 Doc-Tests. |

### Übersicht aller Findings (F-01 bis F-17)

| ID | Schweregrad | Kategorie | Ort | Kurzbeschreibung |
| :--- | :--- | :--- | :--- | :--- |
| **F-01** | Kritisch | Korrektheit / Rendering | `src/lib.rs:720-733` | Y-Clipping-Toleranz aus X-Spanne berechnet; Liniensegmente werden beim Clippen durch falsche Sekanten verbunden. |
| **F-02** | Kritisch | Korrektheit / Numerik | `src/lib.rs:434, 722-747, 800, 911-941` | IEEE-754 `NaN`-Werte passieren Rendering-Filter in 2D und 3D ungehindert. |
| **F-03** | Kritisch | Korrektheit / Log-Achsen | `src/lib.rs:448-456, 497-560, 616-626` | Lineares 5%-Padding, `0.0`-Defaults und ungefilterte Werte `<= 0.0` brechen `log_scale`. |
| **F-04** | Kritisch | Korrektheit / 3D | `src/lib.rs:275-297, 847-852` | `Chart3D::default()` setzt `scale = 0.0` und kollabiert die 3D-Projektion auf einen Punkt. |
| **F-05** | Hoch | Stabilität / Panics | `src/lib.rs:535-979` | 12 ungeschützte `.unwrap()`-Aufrufe im Renderpfad; fehlende Pro-Kachel-Größenprüfung und `0×0`-Image-Panic. |
| **F-06** | Hoch | Sicherheit / Panics | `src/lib.rs:28-36, 408`, `src/simplest.rs:176-188` | `u32`-Overflow bei Pixelpuffer-Berechnung; fehlende Puffer-Validierung; `u8`-Overflow in `simplest.rs`. |
| **F-07** | Hoch | API / Cache-Konsistenz | `src/lib.rs:324, 352-373`, `src/main.rs:75` | Öffentliche Felder und nackte `*_mut`-Getter umgehen `cache.clear()`; Read-Only-Getter fehlen. |
| **F-08** | Mittel | Korrektheit / Speicher | `src/lib.rs:158-216, 396-403` | Sliding-Window nutzt `if` statt `while`; Magic-Value `0`; `set_series_data` & `Series3D` ohne Windowing. |
| **F-09** | Mittel | Fehlerbehandlung | `src/lib.rs:376-413` | Mutationen schlucken Fehler still (`()`); kein `thiserror`-Fehler-Enum (`CartesiusError`). |
| **F-10** | Mittel | API-Ergonomie / Typen | `src/lib.rs:40-316, 688-696, 926-964, 1025` | Fehlende Traits (`Debug`, `Clone`, `PartialEq`, `Default`); `i32` für Radien/Abstände; inkonsistente Builder & Legenden. |
| **F-11** | Hoch | Performance / Rendering | `src/lib.rs:967-1018` | Bis zu 90.000 Canvas-Rechtecke + Pixel-Clone pro Redraw; Pixelverlust durch `i32`-Truncation beim Upscaling. |
| **F-12** | Hoch | Performance / Caching | `src/lib.rs:323, 380, 400, 410, 574` | Ein einziger globaler `Cache` invalidiert bei jedem Update alle statischen Kacheln im Grid. |
| **F-13** | Mittel | Performance / Allokationen | `src/lib.rs:425-457, 527-551, 615-626, 876-885, 947` | Redundante Bounds-Scans bei fixen Achsen; `.clone()` und `vec!`/`format!`-Heap-Allokationen im Render-Loop. |
| **F-14** | Mittel | 3D-Qualität / UX / Theme | `src/lib.rs:470-486, 663, 857, 909-924`, `src/scatter3d_rotate.rs` | Keine Tiefensortierung in 3D, ungeclamptes `pitch`, globale Maus-Events, unsichtbares 2D-Gitter (`WHITE.mix(0.3)`). |
| **F-15** | Hoch | Packaging / `Cargo.toml` | `Cargo.toml:1-42` | Demos als `[[bin]]` statt `examples/`; `tokio`/`debug`/`rand`/`spline-approx` als Pflicht-Deps; fehlende Lizenzen & `exclude`. |
| **F-16** | Hoch | Qualitätssicherung / Tests | Alle Dateien | 0 % Testabdeckung, 15 Clippy-/Compiler-Meldungen, Dead State `redraw_count` in `RefCell`. |
| **F-17** | Mittel | Doku / Wartbarkeit | `Readme.md`, `src/lib.rs`, `src/*.rs` | Veraltetes Readme (`tiny_plot_lib v0.1.0`), 1.049-Zeilen-Monolith, fehlende `///`-Docs, Debug-/Chat-Reste. |

---

## 2. Kritische Bugs & Laufzeitrisiken (Priorität P0)

### F-01 [Kritisch] – Falsche Y-Clipping-Toleranz & verfälschte Linienverbindungen bei gezoomten 2D-Achsen
- **Ort:** `src/lib.rs:720-733` (`MultiChart::draw_series_impl`)
- **Befund:**
  1. In der `filter_map`-Closure von `SeriesStyle::Line` wird `let tolerance = (xmax - xmin) * 0.1;` bei **jedem einzelnen Punkt** neu berechnet und ausschließlich aus der **X-Spanne** abgeleitet, jedoch auf **beide** Achsen (`ymin - tolerance` / `ymax + tolerance`) angewendet. Bei unterschiedlichen Achsenskalen (z. B. `x ∈ [0, 10_000]`, `y ∈ [0, 1]` mit `with_y_range(0.0, 1.0)`) beträgt die Y-Toleranz `1000.0`, sodass Ausreißer weit über den Plotbereich hinaus in Achsen und Titel zeichnen. Im umgekehrten Fall (`x ∈ [0, 1]`, `y ∈ [0, 10_000]`) schrumpft die Y-Toleranz faktisch auf null.
  2. Da Punkte außerhalb des Toleranzbereichs per `filter_map` schlicht verworfen werden (`return None`), verbindet `plotters::series::LineSeries` den letzten gültigen Punkt *vor* dem Ausreißer direkt mit dem ersten gültigen Punkt *nach* dem Ausreißer. Dadurch entsteht eine **falsche Sekante quer durch das Diagramm** statt eines sauber am Rand abgeschnittenen Liniensegments.

- **Umsetzungsmaßnahme:**
  1. Getrennte Toleranzen `tol_x` und `tol_y` **einmal vor dem Iterator** berechnen.
  2. Für gezoomte Linienserien (`with_x_range` / `with_y_range`) Polylinien an Lücken auftrennen und Segmente mittels **Liang-Barsky-Clipping** gegen das Rechteck `[xmin, xmax] × [ymin, ymax]` schneiden, sodass Linien exakt am Plotrand enden und wieder eintreten.

```rust
// Vorher (src/lib.rs:720-731):
series.points.iter().filter_map(|p| {
    let tolerance = (xmax - xmin) * 0.1;
    if p.x < xmin - tolerance
        || p.x > xmax + tolerance
        || p.y < ymin - tolerance
        || p.y > ymax + tolerance
    {
        return None;
    }
    let c: CTX::From = (p.x, p.y).into();
    Some(c)
})

// Nachher: Korrektes Segment-Splitting + Liang-Barsky-Clipping
fn clip_segment_to_rect(
    p0: (f32, f32),
    p1: (f32, f32),
    bounds: (f32, f32, f32, f32),
) -> Option<((f32, f32), (f32, f32))> {
    let (xmin, xmax, ymin, ymax) = bounds;
    let (dx, dy) = (p1.0 - p0.0, p1.1 - p0.1);
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;

    for (p, q) in [
        (-dx, p0.0 - xmin),
        (dx, xmax - p0.0),
        (-dy, p0.1 - ymin),
        (dy, ymax - p0.1),
    ] {
        if p.abs() < f32::EPSILON {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 { return None; }
                t0 = t0.max(r);
            } else {
                if r < t0 { return None; }
                t1 = t1.min(r);
            }
        }
    }
    Some((
        (p0.0 + t0 * dx, p0.1 + t0 * dy),
        (p0.0 + t1 * dx, p0.1 + t1 * dy),
    ))
}
```

---

### F-02 [Kritisch] – IEEE-754 `NaN`-Werte passieren ungehindert die Rendering-Filter in 2D und 3D
- **Ort:** `src/lib.rs:434, 722-728, 745-747, 800, 911-923, 938-941`
- **Befund:** `bounds_for_chart` (`src/lib.rs:434`) und die 3D-Bounds-Berechnung (`src/lib.rs:800`) filtern explizit über `.is_finite()`, die Library rechnet also mit nicht-finiten Werten in Datensätzen. Beim anschließenden Zeichnen in `draw_series_impl` lautet der Check jedoch `if p.x < xmin || p.x > xmax || p.y < ymin || p.y > ymax { return None; }`. Nach IEEE-754 liefert **jeder Vergleich mit `NaN` das Ergebnis `false`** (`f32::NAN < xmin` ist `false`, `f32::NAN > xmax` ist `false`). `NaN`-Punkte passieren daher beide 2D-Filter ungehindert. In `draw_single_chart_3d` (`src/lib.rs:911, 939`) fehlt sogar jegliche Filterung. Die Weitergabe an `plotters` erzeugt korrupte Pixelkoordinaten oder Panics im Backend.
- **Umsetzungsmaßnahme:** Vor jeder Transformation in 2D und 3D zwingend `is_finite()` prüfen; in `LineSeries` müssen `NaN`/`±Inf`-Werte die Linie zusätzlich in getrennte Teilpolylinien unterbrechen, statt Nachbarpunkte zu überbrücken.

```rust
// In 2D Scatter:
if !p.x.is_finite() || !p.y.is_finite() || p.x < xmin || p.x > xmax || p.y < ymin || p.y > ymax {
    return None;
}

// In 3D Scatter:
series.points.iter().filter_map(|p| {
    if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
        return None;
    }
    // ...
})
```

---

### F-03 [Kritisch] – Logarithmische Achsen (`log_scale`) brechen durch additives 5%-Padding, `0.0`-Defaults und Werte `<= 0.0`
- **Ort:** `src/lib.rs:448-456, 497-519, 524-560, 616-626` (`bounds_for_chart`, `default_log_keys_f32`, `with_chart_ctx!`, `draw_single_chart`)
- **Befund:**
  1. `bounds_for_chart` kennt die Flags `chart.log_x` und `chart.log_y` nicht und subtrahiert stets ein **lineares** 5%-Padding (`min - (max - min) * 0.05`, bzw. `min - 1.0` bei konstanten Werten). Liegen alle Messwerte gültig im positiven Bereich `[0.01, 100.0]`, ergibt das Padding `ymin = 0.01 - 4.9995 = -4.9895`. Damit liefert `default_log_keys_f32` wegen `min <= 0.0` einen leeren Vektor und `(ymin..ymax).log_scale()` erhält eine negative Untergrenze (`ln(-4.98) = NaN`). In `src/simplest.rs:88, 114, 134` mussten deshalb künstliche Offsets (`+ 2.0`, `+ 5.0`) ergänzt werden, um das Problem zu kaschieren.
  2. Ist ein Log-Chart leer, fällt `draw_single_chart` (`src/lib.rs:617`) auf `((0.0, 1.0), (0.0, 1.0))` zurück – `0.0` ist im Logarithmus undefiniert (`-∞`).
  3. Punkte `<= 0.0` werden bei aktivem `log_x`/`log_y` weder in `bounds_for_chart` noch in `draw_series_impl` herausgefiltert.
  4. In `default_log_keys_f32` (`src/lib.rs:502-509`) kann `10f32.powi(e)` bei sehr großen Werten (`e >= 39`) zu `f32::INFINITY` überlaufen oder bei Subnormals (`e <= -45`) auf `0.0` unterlaufen.

- **Umsetzungsmaßnahme:**
  - `bounds_for_chart` log-sensitiv gestalten: für Log-Achsen nur Punkte `> 0.0` berücksichtigen, Padding multiplikativ im Log10-Raum berechnen und bei leeren Log-Achsen auf `(0.1, 10.0)` zurückfallen.
  - Vor `with_chart_ctx!` manuelle Limits (`with_x_range` / `with_y_range`) für Log-Achsen auf `> 0.0` validieren und in `default_log_keys_f32` den Exponenten auf `(-37..=38)` begrenzen bzw. in `f64` rechnen.

```rust
fn pad_axis(min: f32, max: f32, is_log: bool) -> (f32, f32) {
    if is_log {
        let lmin = min.log10();
        let lmax = max.log10();
        let span = lmax - lmin;
        let pad = if span.abs() < f32::EPSILON { 0.5 } else { span * 0.05 };
        (10f32.powf(lmin - pad), 10f32.powf(lmax + pad))
    } else if (max - min).abs() < f32::EPSILON {
        (min - 1.0, max + 1.0)
    } else {
        let p = (max - min) * 0.05;
        (min - p, max + p)
    }
}
```

---

### F-04 [Kritisch] – `Chart3D::default()` setzt `scale = 0.0` und kollabiert die 3D-Projektion
- **Ort:** `src/lib.rs:275-297, 847-852` (`Chart3D`, `draw_single_chart_3d`)
- **Befund:** `Chart3D` leitet `#[derive(Default)]` ab. Dadurch werden `pitch = 0.0`, `yaw = 0.0` und vor allem **`scale = 0.0`** initialisiert, während `Chart3D::new` sinnvolle Werte (`pitch: 0.5, yaw: 0.5, scale: 0.7`) setzt. Ruft ein Nutzer `Chart3D::default()` (oder `Chart3D { title: ..., ..Default::default() }`) auf, skaliert `pb.scale = chart.scale` (`0.0`) die gesamte 3D-Szene auf einen einzelnen Punkt.
- **Umsetzungsmaßnahme:** `#[derive(Default)]` entfernen und `Default` manuell mit identischen Projektionswerten wie `Chart3D::new("")` implementieren.

```rust
impl Default for Chart3D {
    fn default() -> Self {
        Self {
            title: String::new(),
            series: Vec::new(),
            x_label: None,
            y_label: None,
            z_label: None,
            pitch: 0.5,
            yaw: 0.5,
            scale: 0.7,
        }
    }
}
```

---

### F-05 [Hoch] – 12 ungeschützte `.unwrap()`-Aufrufe im Rendering-Code & fehlender Kachel-Mindestgrößen-Check
- **Ort:** `src/lib.rs:535, 544, 553, 557, 581, 665, 734, 764, 845, 870, 924, 942, 979`
- **Befund:** Im Bibliothekscode verstoßen 12 `.unwrap()`-Aufrufe direkt gegen die Rust-Richtlinien (`AGENTS.md` §3: keine unbedachten `.unwrap()`/`expect()`). Während an 4 Stellen `.ok()` genutzt wird, führen die `.unwrap()`-Stellen bei folgenden realistischen Eingaben sofort zum Programmabbruch:
  1. Ungültige manuelle Achsenbereiche wie `with_x_range(5.0, 5.0)` oder `with_x_range(10.0, 0.0)` (`min >= max`).
  2. Ein `RawImage` mit `width == 0` oder `height == 0`: In `draw_grid_image` (`src/lib.rs:978-981`) wird `cb.build_cartesian_2d(0..(raw_img.width as i32), 0..(raw_img.height as i32)).unwrap()` **vor** dem Leer-Check `if raw_img.pixels.is_empty()` ausgeführt.
  3. `draw_chart` (`src/lib.rs:581`) prüft `w < 50 || h < 50` nur für das **Gesamtfenster**, nicht pro Kachel nach `split_evenly((rows, cols))` und `.margin(...)`. Bei z. B. 9 Charts in einem 120×120-Fenster bleiben pro Kachel nur 40×40 px, nach `space_x = 15` und `margin(30)` in `Chart3D` kollabiert die Zeichenfläche.
- **Umsetzungsmaßnahme:**
  - Alle `.unwrap()` im Renderpfad entfernen; Fehler sauber mit `if let Ok(...)` bzw. Early-Return behandeln und über `tracing::warn!` protokollieren.
  - Nach `area.margin(...)` die tatsächlichen Pixeldimensionen `(tw, th) = padded.dim_in_pixel()` prüfen (`if tw < 60 || th < 60 { continue; }`).
  - In `draw_grid_image` `if raw_img.width == 0 || raw_img.height == 0 || raw_img.pixels.is_empty() { return; }` an den Funktionsanfang ziehen.
  - `xmin < xmax` und `ymin < ymax` vor `build_cartesian_2d` sicherstellen.

---

### F-06 [Hoch] – Integer-Overflow (`u32`) bei Bildpuffer-Größenprüfung & fehlende Konstruktor-Validierung
- **Ort:** `src/lib.rs:28-36, 408`, `src/main.rs:121, 132`, `src/scatter.rs:160, 169`, `src/simplest.rs:176-188`
- **Befund:**
  1. In `set_image_data` (`src/lib.rs:408`) wird `(img.width * img.height * 3) as usize` zuerst in **`u32`** multipliziert und erst danach in `usize` konvertiert. Ab z. B. `40_000 × 40_000` Pixeln tritt im Debug-Modus eine Overflow-Panic auf; im Release-Modus wrappt das Produkt auf einen zu kleinen Wert und akzeptiert korrupte Puffer. Dasselbe Muster findet sich in `src/main.rs` und `src/scatter.rs`.
  2. `RawImage::new` prüft die Pufferlänge nicht gegen `width * height * 3`. Ungültige Puffer werden erst beim Rendern stillschweigend durch `RgbImage::from_raw(...) == None` verworfen.
  3. In `src/simplest.rs:176-186` wird `let mut i = 0;` über `25 * i` als `u8` inferiert; bereits ab 11 Punkten (`25 * 11 = 275 > 255`) panict das Beispiel mit Arithmetic Overflow.
- **Umsetzungsmaßnahme:** Sichere Hilfsfunktion `expected_rgb_len` mittels `checked_mul` auf `usize` einführen und einen validierenden Konstruktor `RawImage::try_new` bereitstellen; in `simplest.rs` `i` explizit als `usize` führen und Sättigung/Modulo beim Farbwert verwenden.

```rust
pub fn expected_rgb_len(width: u32, height: u32) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)
}
```

---

## 3. API-Design, Kapselung & Cache-Konsistenz (Priorität P1)

### F-07 [Hoch] – Cache-Invalidierung wird durch öffentliche Felder und `*_mut`-Getter unterlaufen; Read-Only-Getter fehlen
- **Ort:** `src/lib.rs:324, 352-373`, `src/main.rs:75`, `src/scatter.rs:78`
- **Befund:** `MultiChart::items` sowie fast alle Felder von `SingleChart`, `Chart3D`, `Series`, `Series3D` und `RawImage` sind `pub`. Zusätzlich liefern `chart_mut`, `chart3d_mut` und `image_mut` ungeschützte `&mut`-Referenzen, **ohne** `self.cache.clear()` aufzurufen. Jede Änderung über diese Pfade lässt den `canvas::Cache` veraltet (**Stale UI**). Gleichzeitig fehlen nicht-mutierende Getter (`chart(&self, idx)`, `chart3d(&self, idx)`, `image(&self, idx)`), sodass selbst reiner Lesezugriff (wie in `src/main.rs:75` und `src/scatter.rs:78` beim Auslesen des letzten Punktes) gezwungen ist, `chart_mut(0)` aufzurufen.
- **Umsetzungsmaßnahme:**
  1. Read-Only-Getter `items(&self) -> &[GridItem]`, `chart(&self, idx: usize) -> Option<&SingleChart>`, `chart3d(&self, idx: usize) -> Option<&Chart3D>` und `image(&self, idx: usize) -> Option<&RawImage>` ergänzen.
  2. `items` kapseln und statt nackter `*_mut`-Getter Closure-basierte Mutatoren anbieten, die den Cache nach der Änderung garantiert invalidieren:

```rust
/// Read-only access to a 2D chart at `idx`.
pub fn chart(&self, idx: usize) -> Option<&SingleChart> {
    match self.items.get(idx) {
        Some(GridItem::Chart(c)) => Some(c),
        _ => None,
    }
}

/// Mutates a 2D chart and invalidates the rendering cache automatically.
pub fn update_chart<R>(
    &mut self,
    idx: usize,
    f: impl FnOnce(&mut SingleChart) -> R,
) -> Result<R, CartesiusError> {
    let chart = match self.items.get_mut(idx) {
        Some(GridItem::Chart(c)) => c,
        Some(_) => return Err(CartesiusError::WrongItemKind { idx, expected: "Chart" }),
        None => return Err(CartesiusError::IndexOutOfBounds { idx, len: self.items.len() }),
    };
    let res = f(chart);
    self.cache.clear();
    Ok(res)
}
```

---

### F-08 [Mittel] – Sliding-Window-Defekt (`if` statt `while`), Magic-Value `window_len = 0` & fehlendes Windowing in `Series3D`
- **Ort:** `src/lib.rs:158-216, 396-403`
- **Befund:**
  1. `Series::push_point` prüft `if self.window_len > 0 && self.points.len() > self.window_len { self.points.pop_front(); }`. Enthält `points` bereits mehr Elemente als `window_len` (z. B. nach `set_series_data` oder nachträglicher Verkleinerung von `window_len`), entfernt `push_point` pro Aufruf nur 1 Element und schrumpft die Serie **niemals** auf `window_len`.
  2. `set_series_data` (`src/lib.rs:396`) überschreibt `s.points` vollständig und ignoriert `s.window_len`.
  3. `window_len: 0` als Sentinel-Wert für „unbegrenzt" ist undokumentiert und fehleranfällig (`Option<NonZeroUsize>` macht die Semantik im Typ sichtbar).
  4. `Series3D` verwendet `Vec<Point3D>` ohne Sliding-Window und ohne `with_color`-Builder; bei Live-Streams über `push_to_series_3d` wächst der Speicher unbegrenzt (OOM-Risiko), und es fehlt ein Pendant `set_series_data_3d`.
- **Umsetzungsmaßnahme:** `while`-Schleife bzw. `self.points.drain(..excess)` in `push_point` und `set_series_data` einsetzen, `window_len: Option<NonZeroUsize>` (mit kompatiblem Builder) einführen und `Series3D` analog auf `VecDeque<Point3D>` mit optionalem Sliding-Window umstellen.

---

### F-09 [Mittel] – Stilles Verschlucken von Fehlern statt domänenspezifischer Fehler (`thiserror`)
- **Ort:** `src/lib.rs:376-413` (`push_to_series`, `push_to_series_3d`, `set_series_data`, `set_image_data`)
- **Befund:** Alle Mutationsmethoden geben `()` zurück. Bei falschem Chart-Index, Typ-Mismatch (z. B. `push_to_series` auf ein `GridItem::Image`), fehlender Serie oder inkonsistenter Pixelpuffer-Länge geschieht kommentarlos nichts. Gemäß `AGENTS.md` §3 ist in Bibliotheken `thiserror` für domänenspezifische Fehler-Enums einzusetzen.
- **Umsetzungsmaßnahme:** `thiserror` hinzufügen und ein öffentliches Fehler-Enum `CartesiusError` einführen, das von Konstruktoren (`RawImage::try_new`) und Mutatoren (`Result<(), CartesiusError>`) zurückgegeben wird:

```rust
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CartesiusError {
    #[error("grid item index {idx} out of bounds (len: {len})")]
    IndexOutOfBounds { idx: usize, len: usize },

    #[error("grid item at index {idx} has unexpected kind (expected {expected})")]
    WrongItemKind { idx: usize, expected: &'static str },

    #[error("series index {series_idx} not found in chart {chart_idx}")]
    SeriesNotFound { chart_idx: usize, series_idx: usize },

    #[error("invalid RGB image buffer length: expected {expected} bytes for {width}x{height}, got {actual}")]
    InvalidImageBuffer {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },

    #[error("invalid axis range [{min}, {max}]")]
    InvalidAxisRange { min: f32, max: f32 },
}
```

---

### F-10 [Mittel] – Fehlende Standard-Traits, Typ-Inkonsistenzen & Legenden-Mängel
- **Ort:** `src/lib.rs:40-316, 688-696, 926-964, 1025`
- **Befund:**
  - `SingleChart`, `Chart3D` und `GridItem` implementieren weder `Debug` noch `Clone`; `MultiChart` implementiert weder `Debug` noch `Default`; `PointData`, `Point3D` und `SeriesStyle` implementieren kein `PartialEq`.
  - Radien (`PointData::radius`, `SeriesStyle::Scatter::radius`) und Abstände (`space_x`, `space_y`) sind vorzeichenbehaftetes `i32` statt `u32` (negative Radien sind semantisch sinnlos).
  - `Chart3D::labels(&str, &str, &str)` akzeptiert nur `&str` statt `impl Into<String>` (im Gegensatz zu `SingleChart::x_label`), und `Chart3D` fehlt ein `.with_scale(f64)`-Builder.
  - `SingleChart` speichert `x_min`/`x_max` getrennt als `Option<f32>`, erlaubt über `with_x_range(min, max)` aber keine einseitig offenen Grenzen (z. B. nur `x_min = 0.0`).
  - `run_static(title: &'static str, ...)` erzwingt unnötigerweise `'static` für den Fenstertitel statt `impl Into<String>`.
  - Serien mit leerem Label (`""`) erzeugen dennoch sichtbare leere Legenden-Einträge/Boxen; in 3D werden Legenden mit festem Radius `5` und `UpperLeft` gezeichnet statt konsistent mit 2D (`def_radius`, konfigurierbare `SeriesLabelPosition`).
- **Umsetzungsmaßnahme:** Standard-Traits (`Debug`, `Clone`, `PartialEq`, `Default`) ergänzen, Radien/Abstände auf `u32` umstellen, Builder vereinheitlichen (`impl Into<String>`, `with_scale`, einseitige Bounds), und Legendenboxen nur rendern, wenn mindestens eine Serie ein nicht-leeres Label besitzt.

---

## 4. Performance- & Rendering-Optimierungen (Priorität P1/P2)

### F-11 [Hoch] – Massiver CPU-/Speicher-Overhead & Skalierungsartefakte in `draw_grid_image`
- **Ort:** `src/lib.rs:967-1018`
- **Befund:**
  1. **Dreifache Allokation pro Redraw:** `raw_img.pixels.clone()` kopiert den gesamten Puffer auf den Heap, `DynamicImage::resize_exact` und `.to_rgb8()` allokieren zwei weitere Puffer.
  2. **CPU-Tessellation von bis zu 90.000 Rechtecken:** Jedes Pixel des herunterskalierten Bildes (bis `300 × 300`) wird als einzelnes `plotters::element::Rectangle` gezeichnet, was `iced::widget::canvas` auf der CPU in bis zu 180.000 Dreiecke zerlegt – obwohl `iced` native GPU-Texturen unterstützt.
  3. **Pixelverlust durch `i32`-Truncation beim Upscaling:** Ist das Quellbild kleiner als `target_w` (z. B. `100 × 100` in `src/main.rs:25` bei `target_w = 300`), ergibt `scale_x = 100.0 / 300.0 = 0.333`. Durch `(x as f64 * scale_x) as i32` und `((x + 1) as f64 * scale_x) as i32` fallen für 2 von 3 Pixeln `chart_x0` und `chart_x1` auf denselben Ganzzahlwert – die erzeugten Rechtecke haben **Breite 0**.
- **Umsetzungsmaßnahme:**
  - **Architektonisch sauberste Lösung:** `MultiChart::to_element()` baut ein natives `iced::widget::Column`/`Row`-Grid auf. `GridItem::Image` wird direkt als `iced::widget::image` (`Handle::from_rgba` mit `bytes::Bytes`, Zero-Copy gemäß `AGENTS.md` §3) auf der GPU gerendert. Damit entfällt zudem `image = "0.25"` als Pflicht-Dependency.
  - **Kurzfristiger Minimal-Fix im bestehenden Canvas:** Kein `.clone()`, `target_w` nach oben durch `raw_img.width` begrenzen (`plot_w.clamp(1, 300).min(raw_img.width)`), um Upscaling-Artefakte und unnötige Rechtecke zu vermeiden, und Direkt-Subsampling statt `DynamicImage`-Konvertierung nutzen.

---

### F-12 [Hoch] – Globaler Einzel-Cache invalidiert alle statischen Kacheln bei jedem Update
- **Ort:** `src/lib.rs:323, 380, 400, 410, 574`
- **Befund:** `MultiChart` besitzt genau einen `cache: Cache` für sämtliche Elemente im Grid. Wenn in `src/main.rs` oder `src/scatter.rs` alle 100 ms ein neuer Punkt in Chart 0 geschrieben wird, löscht `self.cache.clear()` die gecachte GPU-Geometrie aller anderen (auch rein statischen) 2D-Charts, 3D-Charts und Bilder, sodass das gesamte Dashboard bei jedem Tick neu gerendert wird.
- **Umsetzungsmaßnahme:** Jedes `GridItem` (bzw. jede Kachel-Wrapper-Struktur) erhält seinen eigenen `canvas::Cache`, und `MultiChart::to_element()` rendert jede Kachel als eigenes `ChartWidget`/Image-Element in einem `Column`/`Row`-Layout. Mutationen an Index `i` invalidieren dann ausschließlich Cache `i`.

---

### F-13 [Mittel] – Redundante Punkte-Scans & unnötige Heap-Allokationen im Render-Loop
- **Ort:** `src/lib.rs:425-457, 527-551, 615-626, 876-885, 947`
- **Befund:**
  - `draw_single_chart` ruft stets `Self::bounds_for_chart(single_chart)` auf und iteriert über alle Punkte aller Serien, selbst wenn `x_min`/`x_max` und `y_min`/`y_max` manuell vorgegeben sind.
  - Das Makro `with_chart_ctx!` klont `log_x_key_points` und `log_y_key_points` bei jedem Redraw.
  - In `draw_single_chart_3d` erzeugen `vec![...]` für die 3 Achsenlabels (`src/lib.rs:876`), `format!("  {}", text)` (`src/lib.rs:885`) und `vec![(x, y), (x + 20, y)]` in der Legenden-Closure (`src/lib.rs:947`) unnötige Heap-Allokationen pro Frame bzw. Legendeneintrag.
- **Umsetzungsmaßnahme:** `bounds_for_chart` überspringen (oder nur fehlende Achsen scannen), wenn `x_min..x_max` / `y_min..y_max` gesetzt sind; in `draw_single_chart_3d` Stack-Arrays `[...]` statt `vec![...]` verwenden (analog zu 2D in Zeile 736).

---

### F-14 [Mittel] – 3D-Darstellungsqualität, globale Maus-Events & Theme-Inkompatibilität
- **Ort:** `src/lib.rs:470-486, 663, 857, 909-924`, `src/scatter3d_rotate.rs:75-108`
- **Befund:**
  1. **Fehlende Tiefensortierung in 3D:** Scatter-Punkte werden in Eingabereihenfolge gezeichnet; hintere Punkte übermalen dadurch vordere Punkte je nach Listenposition.
  2. **Unbegrenzte Kamera-Rotation:** In `rotate_all_3d` ist das Pitch-Clamping auskommentiert (`src/lib.rs:478`), sodass die Szene beim Ziehen über den Pol hinaus überkopf kippt; `yaw` läuft unbegrenzt auf.
  3. **Globale Event-Behandlung:** `src/scatter3d_rotate.rs` abonniert globale Fenster-Events (`event::listen()`) und ruft `rotate_all_3d` auf – bei mehreren 3D-Charts im Grid drehen sich immer alle gleichzeitig, und Klicks auf andere UI-Elemente lösen ungewollte Rotationen aus.
  4. **Unsichtbares 2D-Gitter & fehlendes Theming:** `draw_single_chart` setzt `light_line_style(WHITE.mix(0.3))` (`src/lib.rs:663`) auf hellem Standard-Hintergrund (nahezu unsichtbar, während 3D in Zeile 857 `BLACK.mix(0.15)` nutzt). Harte `BLACK`/`WHITE`-Konstanten verhindern zudem Dark-Mode-Kompatibilität.
- **Umsetzungsmaßnahme:**
  - 3D-Scatter-Punkte vor dem Zeichnen nach Kameratiefe (Projektion auf Blickrichtungsvektor aus `yaw`/`pitch`) sortieren.
  - `pitch` auf `[-FRAC_PI_2 + 0.05, FRAC_PI_2 - 0.05]` clampen und `yaw` auf `rem_euclid(TAU)` normalisieren.
  - Maus-Dragging (und optional Zoom via Mausrad auf `scale`) lokal im `Chart::update` des jeweiligen 3D-Widgets behandeln.
  - Ein `ChartTheme`-Struct einführen und 2D-Gitterlinien standardmäßig sichtbar gestalten (z. B. `BLACK.mix(0.12)` im Light-Theme).

---

## 5. Projektstruktur, Packaging, Tests & Dokumentation (Priorität P1/P2)

### F-15 [Hoch] – Fehlerhaftes Crate-Packaging in `Cargo.toml`
- **Ort:** `Cargo.toml:1-42`, `.gitignore:1-2`
- **Befund:**
  1. **Demos als `[[bin]]` statt `examples/`:** Die 5 Beispielprogramme (`main`, `simplest`, `scatter`, `scatter3d`, `rotate`) liegen in `src/` als `[[bin]]`. Dadurch stehen `rand = "0.10"` und `spline-approx = "0.3"` unter `[dependencies]` statt `[dev-dependencies]` und belasten jeden Library-Konsumenten.
  2. **Überladene `iced`-Features:** `iced = { version = "0.13.1", features = ["canvas", "tokio", "debug", "advanced", "image"] }` erzwingt die gesamte **Tokio-Runtime** (`"tokio"`) und **Debug-Instrumentierung** (`"debug"`) in Downstream-Projekten, obwohl die Library kein Async verwendet; `"advanced"` und `"image"` werden in `src/lib.rs` aktuell nicht genutzt.
  3. **Case-Mismatch `readme`:** `Cargo.toml:7` verweist auf `readme = "README.md"`, die Datei im Repo heißt jedoch `Readme.md`. Auf Linux/crates.io schlägt das Einbinden der Paketbeschreibung fehl.
  4. **Fehlende Lizenzdateien:** `license = "MIT OR Apache-2.0"` ist angegeben, aber `LICENSE-MIT` und `LICENSE-APACHE` fehlen im Repository.
  5. **Fehlende `exclude`-Regeln:** Ohne `exclude` in `Cargo.toml` verpackt `cargo publish` unnötig `SplineDemo.gif` (1,8 MB) und `.tokensave/` (1,3 MB lokale SQLite-Index-DB, die auch in `.gitignore` fehlt) ins Crate-Tarball.
  6. **Transitive Future-Incompatibility:** `block v0.1.6` (über `iced 0.13` / `winit` auf macOS) meldet eine Future-Incompatibility-Warnung bei jedem Build.

- **Umsetzungsmaßnahme:**
  - Demos nach `examples/` verschieben, `[[bin]]`-Blöcke entfernen, `Readme.md` in `README.md` umbenennen, `LICENSE-MIT` und `LICENSE-APACHE` anlegen und `.tokensave/` in `.gitignore` aufnehmen.
  - `Cargo.toml` bereinigen:

```toml
[package]
name = "cartesius"
version = "0.2.1"
edition = "2024"
rust-version = "1.85"
description = "A plotting library for Rust, providing a simple grid layout for 2D and interactive 3D charts."
readme = "README.md"
license = "MIT OR Apache-2.0"
exclude = ["SplineDemo.gif", ".tokensave/", "Review.md"]

[dependencies]
iced = { version = "0.13.1", features = ["canvas"] }
image = "0.25"        # entfernbar nach Migration von GridItem::Image auf iced::widget::image
plotters = "0.3.7"
plotters-iced = "0.11.0"
thiserror = "2.0"

[dev-dependencies]
iced = { version = "0.13.1", features = ["canvas", "tokio"] }
rand = "0.10"
spline-approx = "0.3"
```

---

### F-16 [Hoch] – 0 % Testabdeckung, 15 Compiler-/Clippy-Warnungen & Dead State `redraw_count`
- **Ort:** `src/lib.rs:325, 377-412, 578, 592-595, 987-988`, `src/scatter3d_rotate.rs:1, 9-10`, `src/main.rs:16`, `src/scatter.rs:15`
- **Befund:**
  - `cargo clippy --all-targets -- -D warnings` schlägt mit 10 Fehlern in `src/lib.rs` fehl (4× `collapsible_if`, 4× `unnecessary_cast`, 2× `manual_clamp`), hinzu kommen 3× `unused_imports` in `src/scatter3d_rotate.rs` und 2× `vec_init_then_push` in `src/main.rs` und `src/scatter.rs`.
  - `redraw_count: RefCell<usize>` (`src/lib.rs:325, 578`) wird zwar hochgezählt, aber nirgends exponiert (toter Zustand); außerdem genügt für einen `usize`-Zähler `Cell<usize>` (oder `AtomicUsize` für `Sync`) ohne Runtime-Borrow-Overhead von `RefCell`.
  - Es existieren **keinerlei Tests** – weder für Layout/Mathematik noch für Fehlerfälle oder Cache-Invalidierung.
- **Umsetzungsmaßnahme:**
  1. Alle 15 Clippy-/Compiler-Meldungen beheben.
  2. `redraw_count` auf `Cell<usize>` umstellen und über `pub fn redraw_count(&self) -> usize` (oder `#[cfg(test)]`) prüfbar machen.
  3. Unit-Test-Suite in `src/lib.rs` (bzw. `tests/`) aufbauen:
     - `calculate_grid(0..=16)`: Korrekte `(rows, cols)` ohne Division durch Null.
     - `bounds_for_chart`: Leere Serien, nur `NaN`/`Inf`, konstante Werte (`min == max`), 5%-Padding, Log-Bounds mit Werten `<= 0.0` und `[0.01, 100.0]`.
     - `default_log_keys_f32`: Normale Dekaden, subnormale/negative Grenzen, sehr enge Bereiche ohne Dekadenwechsel.
     - `Series::push_point` & `set_series_data`: Einhalten von `window_len` auch bei vorherigem Überhang.
     - `RawImage::try_new` & `set_image_data`: Overflow-Sicherheit (`u32::MAX × u32::MAX`) und fehlerhafte Pufferlängen.

---

### F-17 [Mittel] – Veraltetes `Readme.md`, monolithische `src/lib.rs` (1.049 Zeilen), fehlende Rustdocs (`///`) & KI-/Debug-Reste
- **Ort:** `Readme.md`, `src/lib.rs` (1.049 Zeilen), `src/simplest.rs:11, 14, 79`, `src/main.rs`, `src/scatter.rs`
- **Befund:**
  - `Readme.md` dokumentiert noch `tiny_plot_lib v0.1.0` mit veralteten Symbolen (`Line`, `SeriesStyle::Points`, `shift_line_random`, `rem_line`, `mc.charts`) sowie `?utm_source=chatgpt.com`-Query-Parametern in URLs – kein Beispiel aus dem Readme kompiliert gegen die aktuelle API.
  - `src/lib.rs` mischt auf 1.049 Zeilen Datenmodell, Mutatoren, Layout-Mathematik, 2D-Renderer, 3D-Renderer, Image-Renderer und App-Runner.
  - Öffentliche Structs, Felder und Methoden besitzen kaum `///`-Doc-Kommentare (`AGENTS.md` §3); `#![warn(missing_docs)]` fehlt.
  - Im Code sind Debug- und Generator-Reste verblieben: `println!("Before charts")` / `let _ = cartesius::run_static(...)` (unterdrückt Fehler) in `src/simplest.rs:11, 14, 79`, Kommentare wie `// FIX: Use constructor`, `// Neu hinzugefügt`, `// Assuming your library code is in a module named my_charts` sowie ~90 % duplizierter Generator-Code zwischen `src/main.rs` und `src/scatter.rs`.
- **Umsetzungsmaßnahme:**
  - `src/lib.rs` in fokussierte Module aufteilen (`error.rs`, `model.rs`, `layout.rs`, `render_2d.rs`, `render_3d.rs`, `render_image.rs`, `multi_chart.rs`, `runner.rs`) mit klaren Re-Exports in `src/lib.rs`.
  - `#![warn(missing_docs)]` aktivieren, alle öffentlichen APIs mit `///` und kompilierenden Doc-Tests dokumentieren.
  - `README.md` vollständig auf `cartesius 0.2.x` aktualisieren, `println!`/Chat-Kommentare entfernen und geteilten Beispielcode (falls gewünscht) in `examples/common/mod.rs` bündeln.

---

## 6. Umsetzungsfahrplan (Roadmap in 4 Phasen)

### Phase 1 – Quick Wins, kritische Bugfixes & Linter-Grün
- **Inhalt:** F-01 (getrennte X/Y-Toleranzen + Segment-Clipping), F-02 (`is_finite()`-Filter in 2D & 3D), F-03 (Log-Bounds & multiplikatives Padding), F-04 (`Chart3D::default`), F-05 (alle 12 `.unwrap()` eliminieren + Pro-Kachel-Größenprüfung + `0×0`-Image-Guard), F-06 (`checked_mul` + `simplest.rs` `u8`-Fix), F-08 (`while`-Windowing), F-16 (alle 15 Clippy-/Compiler-Warnungen beheben).
- **Abnahmekriterium:** `cargo check --tests` und `cargo clippy --all-targets -- -D warnings` laufen mit **0 Warnungen / 0 Fehlern** durch.

### Phase 2 – Projektstruktur, Packaging & Unit-Tests
- **Inhalt:** F-15 (`Cargo.toml` bereinigen, Demos nach `examples/`, `[dev-dependencies]`, schlanke `iced`-Features, `README.md`, `LICENSE-MIT` / `LICENSE-APACHE`, `exclude`, `.gitignore` um `.tokensave/` ergänzen), F-17 (`src/lib.rs` modularisieren), F-16 (Unit- & Doc-Test-Suite inkl. `redraw_count`-Cache-Tests aufbauen).
- **Abnahmekriterium:** `cargo test` führt eine grüne Testsuite aus; `cargo package --list` enthält keine Binär-/Datenbankartefakte (`SplineDemo.gif`, `.tokensave/`).

### Phase 3 – API-Härtung, Fehlerbehandlung & Dokumentation
- **Inhalt:** F-09 (`CartesiusError` mit `thiserror`), F-07 (Kapselung von `items` + Read-Only-Getter + Cache-sichere `update_*`-Closures), F-10 (`Debug`, `Clone`, `PartialEq`, `Default`, `u32` für Radien/Abstände, `Option<NonZeroUsize>`, konsistente Builder & Legenden), F-17 (`#![warn(missing_docs)]`, vollständige `///`-Docs, neues `README.md`).
- **Abnahmekriterium:** Öffentliche API ist vollständig dokumentiert, fehlerfrei in Doc-Tests und ohne stille Fehler-Unterdrückung.

### Phase 4 – Architektur- & Performance-Ausbau
- **Inhalt:**
  - Per-Tile-Widgets mit eigenem `canvas::Cache` je `GridItem` (F-12).
  - Natives `iced::widget::image` (`bytes::Bytes`, Zero-Copy) für `GridItem::Image` statt CPU-Rechteck-Tessellation (F-11).
  - 3D-Depth-Sorting, Pitch-Clamping, lokale Maus-Rotation/Zoom pro 3D-Kachel sowie konfigurierbares `ChartTheme` inkl. sichtbarem 2D-Gitter (F-14).
  - Mittelfristige Evaluierung eines Upgrades auf `iced 0.14` mit eigenem schlankem `canvas::Program`-Backend für `plotters`, um `plotters-iced` und die transitive `block v0.1.6` Future-Incompatibility-Warnung abzulösen.
- **Abnahmekriterium:** Statische Kacheln werden bei Live-Updates von Nachbarkacheln nicht neu gezeichnet (`redraw_count` bleibt konstant); 3D-Charts lassen sich unabhängig per Maus drehen.
