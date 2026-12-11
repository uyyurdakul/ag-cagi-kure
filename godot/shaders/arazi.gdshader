shader_type spatial;
// Boyalı (painterly) arazi: kota/eğime göre palet, basamaklı ışık, fırça benzeri gürültü.
// TAHMİN: renkler Akdeniz tonlu DESIGN.md hissinden; Utku ile ayarlanacak.
uniform sampler2D nehir_maske : filter_linear;
uniform vec3 ot_renk : source_color = vec3(0.52, 0.55, 0.28);
uniform vec3 kuru_renk : source_color = vec3(0.74, 0.65, 0.42);
uniform vec3 kaya_renk : source_color = vec3(0.55, 0.50, 0.44);
uniform vec3 kum_renk : source_color = vec3(0.82, 0.76, 0.58);

varying vec3 dunya_poz;
varying vec3 dunya_nrm;
varying vec2 maske_uv;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

void vertex() {
	dunya_poz = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	dunya_nrm = NORMAL;
	maske_uv = UV;
}

void fragment() {
	float egim = 1.0 - clamp(dunya_nrm.y, 0.0, 1.0);
	float fircA = vnoise(dunya_poz.xz * 0.35);
	float fircB = vnoise(dunya_poz.xz * 2.2 + 17.0);
	vec3 zemin = mix(ot_renk, kuru_renk, smoothstep(0.35, 0.75, fircA + 0.25 * fircB));
	zemin = mix(zemin, kaya_renk, smoothstep(0.12, 0.30, egim + 0.05 * fircB));
	float nehir = texture(nehir_maske, maske_uv).r;
	zemin = mix(zemin, kum_renk, smoothstep(0.1, 0.9, nehir) * 0.9);
	// fırça darbesi benzeri küçük sapma
	zemin *= 0.92 + 0.16 * fircB;
	ALBEDO = zemin;
	ROUGHNESS = 1.0;
}

void light() {
	// Basamaklı (toon-ish) yumuşak ışık: boyalı his
	float nl = clamp(dot(NORMAL, LIGHT), 0.0, 1.0);
	float basamak = floor(nl * 4.0 + 0.5) / 4.0;
	float k = mix(nl, basamak, 0.6);
	DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION * k / PI;
}
