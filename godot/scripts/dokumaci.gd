class_name Dokumaci
extends CharacterBody3D
## Gezgin dokumacı: yürüyen karakter + omuz üstü kamera.
## TAHMİN/YER TUTUCU: kapsül gövde; hazır animasyon kütüphanesi (Mixamo/Quaternius vb.) sonraki adım.

const YURUME := 4.0
const KOSMA := 8.0
const ZIPLAMA := 5.0
const FARE_HASSASIYET := 0.0025

var _yaw := 0.0
var _pitch := -0.25
var _govde: Node3D
var _yay: SpringArm3D
var _kamera: Camera3D

func _ready() -> void:
	var cs := CollisionShape3D.new()
	var kapsul := CapsuleShape3D.new()
	kapsul.radius = 0.35
	kapsul.height = 1.7
	cs.shape = kapsul
	cs.position.y = 0.85
	add_child(cs)
	# Yer tutucu gövde: kapsül + burun (yön göstergesi)
	_govde = Node3D.new()
	var mi := MeshInstance3D.new()
	var cm := CapsuleMesh.new()
	cm.radius = 0.35
	cm.height = 1.7
	mi.mesh = cm
	mi.position.y = 0.85
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(0.72, 0.30, 0.20)
	mi.material_override = m
	_govde.add_child(mi)
	var burun := MeshInstance3D.new()
	var bm := BoxMesh.new()
	bm.size = Vector3(0.15, 0.15, 0.3)
	burun.mesh = bm
	burun.position = Vector3(0, 1.3, -0.4)
	_govde.add_child(burun)
	add_child(_govde)
	# Omuz üstü kamera: sağ omuz ofsetli yay kolu
	_yay = SpringArm3D.new()
	_yay.spring_length = 3.2
	_yay.margin = 0.2
	_yay.shape = SphereShape3D.new()
	(_yay.shape as SphereShape3D).radius = 0.25
	_yay.position = Vector3(0.6, 1.6, 0)
	_yay.add_excluded_object(get_rid())
	add_child(_yay)
	_kamera = Camera3D.new()
	_kamera.fov = 70.0
	_kamera.far = 2500.0
	_yay.add_child(_kamera)
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED

func _unhandled_input(e: InputEvent) -> void:
	if e is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		_yaw -= e.relative.x * FARE_HASSASIYET
		_pitch = clampf(_pitch - e.relative.y * FARE_HASSASIYET, -1.2, 0.6)
	elif e is InputEventKey and e.pressed and e.keycode == KEY_ESCAPE:
		Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	elif e is InputEventMouseButton and e.pressed:
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED

func _physics_process(dt: float) -> void:
	# Kamera dönüşü yalnız yay koluna: gövde yürüme yönüne döner
	_yay.global_rotation = Vector3(_pitch, _yaw, 0)
	if not is_on_floor():
		velocity.y -= 14.0 * dt
	elif Input.is_action_just_pressed("zipla"):
		velocity.y = ZIPLAMA
	var girdi := Input.get_vector("sol", "sag", "ileri", "geri")
	var yon := (Basis(Vector3.UP, _yaw) * Vector3(girdi.x, 0, girdi.y))
	var hiz := KOSMA if Input.is_action_pressed("kos") else YURUME
	velocity.x = lerpf(velocity.x, yon.x * hiz, minf(1.0, 12.0 * dt))
	velocity.z = lerpf(velocity.z, yon.z * hiz, minf(1.0, 12.0 * dt))
	if yon.length() > 0.1:
		_govde.rotation.y = lerp_angle(_govde.rotation.y, atan2(-yon.x, -yon.z), minf(1.0, 10.0 * dt))
	move_and_slide()
