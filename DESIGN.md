---
version: "DESIGN.md 2.0"
name: Weavers · Ağ Çağı Küre Atölyesi
project: Weavers
date: 2026-12-07
references:
  - awesome-design-md/design-md/spacex/DESIGN.md
description: "Ağ Çağı dünyasının gerçek ölçekli küresel coğrafyası (R = 6371 km) üzerinde kule ve yerleşim noktalarını konumlandırmak, ölçmek ve kesit çıkarmak için tasarlanmış tam ekran WebGL2 yörünge/harita arayüzü. Düzen ve görsel dil, SpaceX tasarım sisteminin sıfır gölgeli, saf siyah boşluklu, hayalet kapsül (ghost pill) eylemli uçuş telemetrisi mimarisinin üzerine buzlu cam (frosted glass) üst şerit ve düğme altı açılır paneller eklenerek uyarlanmıştır."

colors:
  dark:
    canvas: "#000000"
    surface: "#0a0a0a"
    surface-raised: "#141416"
    ink: "#ffffff"
    ink-muted: "#8a8a92"
    ink-cool: "#f0f0fa"
    hairline: "#3a3a3f"
    hairline-soft: "#232328"
    accent: "#ffffff"
    on-accent: "#000000"
  light:
    canvas: "#ffffff"
    surface: "#ffffff"
    surface-raised: "#f0f0fa"
    ink: "#000000"
    ink-muted: "#5a5a5f"
    hairline: "#d0d0da"
    hairline-soft: "#e0e0e8"
    accent: "#000000"
    on-accent: "#ffffff"
  semantic:
    status-active: "#38a8b8"
    status-unclaimed: "#d49a3a"
    status-broken: "#b84a42"
    settlement: "#d8cfc0"
    danger: "#ff4a42"

typography:
  display: '"D-DIN-Bold", "D-DIN", "DIN Alternate", "Arial Narrow", Inter, Arial, sans-serif'
  sans: '"D-DIN", "DIN Alternate", "Arial Narrow", Inter, Arial, sans-serif'
  mono: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
  scale:
    micro-cap: "10px / 700 / +0.14em uppercase"
    button-cap: "11px / 700 / +0.12em uppercase"
    nav-tab: "11.5px / 700 / +0.12em uppercase"
    body: "12px / 400 / 1.4"
    tele-mono: "10.5px / 500 / tabular-nums uppercase"

spacing:
  unit: 8px
  nav-pad: "18px 28px"
  drawer-pad: 18px
  radius-xs: 4px
  radius-pill: 32px
---

# Weavers · Ağ Çağı Küre Atölyesi `DESIGN.md`

## 1. Görsel Tema ve Atmosfer
Tam ekran 3B gezegen sahnesi tek ve kesintisiz odak noktasıdır. Gezegen yüzeyi fotorealizm yerine Utku'nun paylaştığı Akdeniz konsept resim diline uygun guaj/yağlı boya fırça dokusu, sıcak kireçtaşı kremleri, zeytin-zümrüt ormanları, mücevher tonlu camgöbeği-turkuaz sular, kremsi kıyı köpükleri ve serin arduvaz-turkuaz gölgelerle işlenir; üstünde bulut akışı ve sürekli yaşayan 3B doğa olayları/afetler (`YAĞMUR`, `FIRTINA`, `KASIRGA`, `VOLKAN`, `KUM`, `KAR`, `DALGA`) akar. Arayüz kromu bütünüyle tek renkli (`#000000 / #ffffff / #3a3a3f`) buzlu cam şerit ve açık alt telemetri bandı olarak kalır.

## 2. Renk Paleti ve Rolleri
- **Zemin (`--bg`):** Koyu kipte saf siyah `#000000`, açık kipte saf beyaz `#ffffff`.
- **Buzlu Cam Krom (`--glass-bar` / `--glass-card`):** Üst şerit için `rgb(6 7 10 / 0.66)` + `blur(14px)`, açılır paneller ve kartlar için `rgb(10 11 15 / 0.82)` + `blur(16px)` ve `1px solid #3a3a3f` kılcal kenarlık.
- **Mürekkep:** Birincil metin `#ffffff` / `#000000`, ikincil etiketler `#8a8a92` / `#5a5a5f`, ayraç çizgileri `#3a3a3f`.
- **Hayalet Düğme (Ghost Pill):** Marka rengi kullanılmaz; ana eylemlerde `32px` kapsül içinde `1px solid #ffffff` çerçeve hover'da terslenerek katı `#ffffff` / `#000000` olur.

## 3. Tipografi Kuralları
- Dar ve mühendislik odaklı `"D-DIN", "DIN Alternate", "Arial Narrow"` kesimi kullanılır; başlık, sekme, düğme ve telemetri etiketleri istisnasız büyük harf ve geniş `+0.10em – +0.16em` harf aralığıyla dizilir.
- Sayısal enlem/boylam, metre kot, eğim derecesi, LOD kademesi ve kule sayaçları `tabular-nums` monospace yazılır.

## 4. Düzen Mimarisi (`SpaceX Telemetri Düzeni`)
- **Sabit Buzlu Cam Üst Çubuk (`.top-nav`) ve Yalnız Orta Araç Daraltması (`#nav-tools-wrap`):** Sol marka (`AĞ ÇAĞI / G0`) ve sağ kontroller (`3B KÜRE / DÜZ HARİTA`, canlı `KULE / YERLEŞİM` sayacı, pusula / geri al / tema) üst `46px` şeritte daima görünür kalır. Yalnızca ortadaki 5 sekme (`HARİTA`, `ÜLKELER`, `KULE`, `YERLEŞİM`, `ARAÇ`) şerit içi ince `#btn-toggle-tools` düğmesiyle açılıp kapanır; şerit altına sarkan bir tutamaç olmadığı için açılır panellerle çakışma oluşmaz.
- **Düğme Altı Açılır Çekmeceler (`.nav-item > .mission-drawer`):** Seçilen her sekmenin paneli sağ kenardan değil doğrudan ilgili düğmenin altından açılır ve ekran kenarına taşmayacak biçimde `--shift-x` ile hizalanır; boşluğa tıklama, `Esc` veya orta araçları kapatma tüm panelleri kapatır.
- **Tam Genişlik Açık Alt Telemetri Bandı (`telemetry-footer`):** Sol altta kutusuz açık telemetri (`lat / lon / kot / eğim / bölge`) ve gereğinde lejant, sağ altta canlı LOD durumu (`UZAK / ORTA / YAKIN / YEREL`) yer alır.
- **Sol Üst Seçili Öğe Denetleyicisi (`#inspector-card`) ve Alt Orta Kesit Çekmecesi (`#section-drawer`):** Yalnız seçili öğede ya da A→B jeodezik ölçümde görünür.

## 5. Bileşenler
- **Ghost Pill CTA (`.pill-btn.primary`):** `border-radius: 32px`, `border: 1px solid var(--text)`, saydam zemin, hover'da tam ters dolgu.
- **Kare Sürgü Tutamacı (`input[type="range"]`):** `1px` kılcal hat üstünde köşesiz `10×10px` beyaz işaret.
- **Harita Pini ve Ülke Etiketi:** İnce siyah arka plan (`rgb(0 0 0 / 0.72)`) ve `1px` kenarlı düz tipografi.

## 6. Yapılacaklar ve Yapılmayacaklar
- Dekoratif kutu gölgesi, marka vurgu rengi ve neon parıltılar yasaktır (okunabilirlik için yalnızca ince buzlu cam `backdrop-filter` kullanılır).
- Başlangıçta `0` kule / `0` yerleşim korunur; yalnız `lat, lon` JSON sözleşmesiyle kayıt yapılır.
- Firebase veya dış sunucu eklenmez.
