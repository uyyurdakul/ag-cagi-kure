extends Node3D
## Umayri prototip sahnesi: gökyüzü, ışık, arazi, nehir, dokumacı.

func _ready() -> void:
	_isik_ve_gokyuzu()
	var arazi := Arazi.new()
	arazi.name = "Arazi"
	add_child(arazi)
	var dokumaci := Dokumaci.new()
	dokumaci.name = "Dokumaci"
	add_child(dokumaci)
	# Başlangıç: yamanın ortası, nehirden biraz uzakta (tahmin: ilk bakışta nehir görünsün)
	var p := arazi.nehirden_uzak_baslangic()
	dokumaci.global_position = Vector3(p.x, arazi.yukseklik_at(p.x, p.z) + 1.5, p.z)
	var hud := Label.new()
	hud.text = "WASD yürü · Shift koş · Boşluk zıpla · Fare bak · Esc fareyi bırak"
	hud.position = Vector2(12, 8)
	var cl := CanvasLayer.new()
	cl.add_child(hud)
	add_child(cl)

func _isik_ve_gokyuzu() -> void:
	var env := Environment.new()
	var sky := Sky.new()
	var m := ProceduralSkyMaterial.new()
	m.sky_top_color = Color(0.36, 0.55, 0.78)
	m.sky_horizon_color = Color(0.86, 0.80, 0.68)
	m.ground_horizon_color = Color(0.80, 0.74, 0.62)
	m.ground_bottom_color = Color(0.45, 0.42, 0.36)
	sky.sky_material = m
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.5
	env.fog_enabled = true
	env.fog_light_color = Color(0.84, 0.80, 0.70)
	env.fog_density = 0.0009
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-38, -35, 0)
	sun.light_energy = 0.9
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 250.0
	add_child(sun)
