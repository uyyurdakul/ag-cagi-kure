# Ağ Çağı · Godot prototipi (Umayri dilimi)

Godot **4.4+** (4.4.1 ile denendi), 3D, omuz üstü kamera. Renderer: GL Compatibility (her bilgisayarda çalışsın diye).

## Açma / çalıştırma
1. https://godotengine.org/download adresinden Godot 4.4 (standart sürüm, .NET gerekmez) indir.
2. Godot Proje Yöneticisi → **Import** → `godot/project.godot` dosyasını seç → **Import & Edit**.
3. İlk açılışta kaynaklar içe aktarılır (birkaç saniye). **F5** ile çalıştır.

Kontroller: WASD yürü · Shift koş · Boşluk zıpla · Fare kamera · Esc fareyi bırakır, tıklayınca geri alır.

## İçerik
- `data/` arazi yaması (2048 m × 2048 m ≈ 4.2 km², 4 m ızgara). `tools/umayri_yama.py` üretir:
  `python3 -I godot/tools/umayri_yama.py`
- `scripts/arazi.gd` mesh + çarpışma + nehir yüzeyi, `scripts/dokumaci.gd` karakter + kamera.
- `shaders/arazi.gdshader` boyalı his (palet, basamaklı ışık, fırça gürültüsü).

## Tahminler / yer tutucular
- G0 verisi ~9 km/piksel; yama tek pikselden küçük. Gerçek olan: taban kot (~187 m), eğim yönü, nehir yönü. Ayrıntı sabit tohumlu sentetik gürültü.
- Nehir: maske + düz mavi su düzlemi, akış yok.
- Karakter: kapsül; hazır animasyon kütüphanesi (Quaternius / Mixamo) sıradaki adım.
- Renkler ve ışık sabitleri elle seçildi.
