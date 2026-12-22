# Ağ Çağı · Küre ve Yerleşim Web Atölyesi (`%100` Yerel)

Bu uygulama bütünüyle yerel bilgisayarda çalışır; Firebase veya başka bir bulut barındırma kullanmaz.

## Başlatma
- Tek tık için `baslat.bat` dosyasını aç veya komut satırından çalıştır:
  ```powershell
  python scripts/serve.py 8766
  ```
- Tarayıcı adresi: `http://127.0.0.1:8766/`

## Araçlar ve Özellikler
- **Coğrafya katmanı:** Başlangıçta yalnız 7 ülkenin konumu ve "Bilinmeyen Topraklar" yer alır; haritada önceden konmuş kule veya yerleşim bulunmaz.
- **Kule & Yerleşim:** `Kule` ve `Yerleşim` araçlarıyla karaya tıklayıp nokta eklenir; `Gezin` kipinde pin tıklanınca yalnız seçilir; taşımak için `Kule Koy` / `Yerleşim Koy` kipinde sürüklenir; geri al sürüklemeyi ve yazmayı tek adımda geri alır, adı/durumu/kapsama yarıçapı (`km`) ve notu düzenlenir.
- **Jeodezik Kesit:** `Kesit Ölç` ile küre veya düz haritada iki nokta arası büyük daire mesafesi (`km`) ve yükseklik profili çıkarılır.
- **Kayıt ve `G1/G2` Geçişi:** Veriler tarayıcı belleğinde (`localStorage`) tutulur ve `JSON İndir` ile `weavers_yerlesim.json` olarak dışa aktarılır. Tüm noktalar gerçek **enlem/boylam (`lat, lon`)** cinsinden saklandığı için `G1/G2` gezegen verisi hazırlandığında yalnız `scripts/build_world_data.py` yenilenir; yerleşimlerin bozulmadan korunur.

## Düz harita ve veri (v11)
- Düz harita **Miller** silindirik izdüşümü, 4096×2160 (≈1,896:1); gece-gündüz kapalı, sabit KB ışık. `public/src/flatProj.js` tek sabit kaynağı; test: `node scripts/test_miller.mjs`.
- **DIŞA AKTAR** (düz haritada, görünüm menüsü): 4096×2160 PNG, 300 dpi. Doğrulama: `py -3 scripts/dogrula_png.py dosya.png`.
- Tektonik veri 4320×2160: `py -3 scripts/sim_tektonik_gezegen.py --width 4320 --height 2160` (çıktı `public/data/tectonic/`).

## CI/CD
- Her PR'da ve `main` itmesinde `.github/workflows/ci-cd.yml` sözdizimi denetimi, `scripts/test_*.mjs` ve tarayıcı duman testi (`scripts/duman_testi.mjs`) çalıştırır.
- Yayın: **Settings > Pages > Source: GitHub Actions** seçiliyse `main` yalnız testler geçince yayınlanır; seçili değilse GitHub `main` dalını testten bağımsız kendisi yayınlar.
