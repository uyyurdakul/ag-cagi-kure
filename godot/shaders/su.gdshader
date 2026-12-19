shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_back, specular_schlick_ggx;
uniform vec4 su_renk : source_color = vec4(0.18, 0.42, 0.50, 0.78);
varying vec3 dunya_poz;
void vertex() { dunya_poz = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz; }
void fragment() {
	float dalga = sin(dunya_poz.x * 0.9 + TIME * 0.8) * sin(dunya_poz.z * 1.1 - TIME * 0.6);
	ALBEDO = su_renk.rgb + vec3(0.03) * dalga;
	ALPHA = su_renk.a;
	ROUGHNESS = 0.15;
	METALLIC = 0.0;
	SPECULAR = 0.6;
}
