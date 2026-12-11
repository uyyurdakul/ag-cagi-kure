class_name Arazi
extends Node3D
## data/umayri_*.bin dosyalarından arazi + nehir kurar. Veriyi godot/tools/umayri_yama.py üretir.

var n: int
var adim: float
var boyut: float
var h: PackedFloat32Array
var nehir: PackedFloat32Array

func _ready() -> void:
	_yukle()
	_mesh_kur()
	_carpisma_kur()
	_su_kur()

func _yukle() -> void:
	var meta = JSON.parse_string(FileAccess.get_file_as_string("res://data/umayri_meta.json"))
	n = int(meta["n"])
	adim = float(meta["adim_m"])
	boyut = float(meta["boyut_m"])
	h = _oku_f32("res://data/umayri_yukseklik.bin")
	nehir = _oku_f32("res://data/umayri_nehir.bin")

func _oku_f32(yol: String) -> PackedFloat32Array:
	return FileAccess.get_file_as_bytes(yol).to_float32_array()

func yukseklik_at(x: float, z: float) -> float:
	var fx := clampf(x / adim + n / 2.0, 0.0, n - 1.001)
	var fz := clampf(z / adim + n / 2.0, 0.0, n - 1.001)
	var i := int(fx)
	var j := int(fz)
	var tx := fx - i
	var tz := fz - j
	var a := lerpf(h[j * n + i], h[j * n + i + 1], tx)
	var b := lerpf(h[(j + 1) * n + i], h[(j + 1) * n + i + 1], tx)
	return lerpf(a, b, tz)

func nehirden_uzak_baslangic() -> Vector3:
	# Merkezden başla; nehir maskesi doluysa kenara doğru yürü.
	for k in range(0, 200, 4):
		var x := -300.0 + k * 4.0
		var i := int(x / adim + n / 2.0)
		var j := n / 2 + 40
		if nehir[j * n + i] < 0.5 and nehir[j * n + i + 8] < 0.5:
			return Vector3(x, 0, (j - n / 2.0) * adim)
	return Vector3.ZERO

func _mesh_kur() -> void:
	var yarim := n / 2.0
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	verts.resize(n * n)
	norms.resize(n * n)
	uvs.resize(n * n)
	for j in n:
		for i in n:
			var k := j * n + i
			verts[k] = Vector3((i - yarim) * adim, h[k], (j - yarim) * adim)
			uvs[k] = Vector2(float(i) / (n - 1), float(j) / (n - 1))
			var hl := h[j * n + maxi(i - 1, 0)]
			var hr := h[j * n + mini(i + 1, n - 1)]
			var hu := h[maxi(j - 1, 0) * n + i]
			var hd := h[mini(j + 1, n - 1) * n + i]
			norms[k] = Vector3(hl - hr, 2.0 * adim, hu - hd).normalized()
	var idx := PackedInt32Array()
	idx.resize((n - 1) * (n - 1) * 6)
	var t := 0
	for j in n - 1:
		for i in n - 1:
			var a := j * n + i
			var b := a + 1
			var c := a + n
			var d := c + 1
			idx[t] = a; idx[t + 1] = b; idx[t + 2] = c
			idx[t + 3] = b; idx[t + 4] = d; idx[t + 5] = c
			t += 6
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_NORMAL] = norms
	arr[Mesh.ARRAY_TEX_UV] = uvs
	arr[Mesh.ARRAY_INDEX] = idx
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	var mat := ShaderMaterial.new()
	mat.shader = load("res://shaders/arazi.gdshader")
	var nehir_img := Image.create_from_data(n, n, false, Image.FORMAT_RF, nehir.to_byte_array())
	mat.set_shader_parameter("nehir_maske", ImageTexture.create_from_image(nehir_img))
	mi.material_override = mat
	add_child(mi)

func _carpisma_kur() -> void:
	var sb := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var hs := HeightMapShape3D.new()
	hs.map_width = n
	hs.map_depth = n
	hs.map_data = h
	cs.shape = hs
	cs.scale = Vector3(adim, 1.0, adim)
	sb.add_child(cs)
	add_child(sb)

func _su_kur() -> void:
	# Nehir yüzeyi: nehir maskesi olan hücreler için tek düzlem değil, mesh üstünde
	# yarı saydam su gölgelendiricisi. Basit yaklaşım: arazinin üzerine 0.35 m yukarıda
	# ikinci mesh, yalnız nehir hücrelerinde (kota göre). (TAHMİN: ilk geçiş, akış yok.)
	var yarim := n / 2.0
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for j in n - 1:
		for i in n - 1:
			var k := j * n + i
			if nehir[k] < 0.5 and nehir[k + 1] < 0.5 and nehir[k + n] < 0.5 and nehir[k + n + 1] < 0.5:
				continue
			var y := minf(minf(h[k], h[k + 1]), minf(h[k + n], h[k + n + 1])) + 0.5
			var x0 := (i - yarim) * adim
			var z0 := (j - yarim) * adim
			var p := [Vector3(x0, y, z0), Vector3(x0 + adim, y, z0), Vector3(x0, y, z0 + adim), Vector3(x0 + adim, y, z0 + adim)]
			for q in [0, 1, 2, 1, 3, 2]:
				st.add_vertex(p[q])
	st.generate_normals()
	var mesh := st.commit()
	if mesh.get_surface_count() == 0:
		return
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	var mat := ShaderMaterial.new()
	mat.shader = load("res://shaders/su.gdshader")
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
