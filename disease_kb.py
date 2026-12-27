"""
disease_kb.py
-------------
Structured Symptoms, Causes, and Category metadata for all 38 PlantVillage classes.
"""

DISEASE_DETAILS = {
    "healthy": {
        "category": "Healthy",
        "symptoms": [
            "Uniform natural green coloration with no necrotic spots, lesions, or powdery coating.",
            "Normal leaf shape, turgor, and venation without curling or mosaic mottling.",
        ],
        "causes": [
            "Balanced water, sunlight, soil nutrients, and absence of active pathogen infection.",
        ],
    },
    "Apple_scab": {
        "category": "Fungal",
        "symptoms": [
            "Olive-green to dark brown velvety spots on upper and lower leaf surfaces.",
            "Severe infection causes leaf yellowing, distortion, and premature defoliation.",
        ],
        "causes": [
            "Caused by the fungus *Venturia inaequalis*, which overwinters in fallen leaves.",
            "Cool, wet spring weather favors ascospore release and leaf infection.",
        ],
    },
    "Black_rot": {
        "category": "Fungal",
        "symptoms": [
            "Small purple flecks that enlarge into circular brown lesions with dark borders ('frog-eye' leaf spot).",
            "Heavily spotted leaves turn yellow and drop early.",
        ],
        "causes": [
            "Caused by *Botryosphaeria obtusa* (apples) or *Guignardia bidwellii* (grapes).",
            "Warm, humid weather and mummified fruit or dead wood harbor overwintering spores.",
        ],
    },
    "Cedar_apple_rust": {
        "category": "Fungal",
        "symptoms": [
            "Bright yellow-orange spots on upper leaf surfaces that develop tiny black dots.",
            "Tubular orange-yellow spore structures form on the underside of lesions.",
        ],
        "causes": [
            "Caused by the heteroecious fungus *Gymnosporangium juniperi-virginianae*.",
            "Requires both apple/crabapple and eastern red cedar/juniper hosts to complete its life cycle.",
        ],
    },
    "Powdery_mildew": {
        "category": "Fungal",
        "symptoms": [
            "White to grayish talcum-like powdery fungal growth on leaf surfaces and shoots.",
            "Leaves may curl upward, become stunted, or turn yellow and dry.",
        ],
        "causes": [
            "Caused by obligate biotrophic fungi (e.g., *Podosphaera* or *Erysiphe* species).",
            "Thrives in warm days, cool nights, high relative humidity, and shaded/crowded canopies.",
        ],
    },
    "Cercospora_leaf_spot": {
        "category": "Fungal",
        "symptoms": [
            "Rectangular, tan-to-gray lesions bounded by leaf veins ('gray leaf spot').",
            "Lesions can coalesce, blighting entire lower leaves under humid conditions.",
        ],
        "causes": [
            "Caused by *Cercospora zeae-maydis*, surviving in corn residue on the soil surface.",
            "Prolonged warm, humid, and overcast weather accelerates spore germination.",
        ],
    },
    "Common_rust": {
        "category": "Fungal",
        "symptoms": [
            "Small, elongated cinnamon-brown pustules scattered on both upper and lower leaf surfaces.",
            "Pustules rupture the leaf epidermis and release powdery rust-colored spores.",
        ],
        "causes": [
            "Caused by *Puccinia sorghi*, with wind-blown urediniospores arriving from southern regions.",
            "Favored by cool-to-moderate temperatures (16–23°C) and heavy dew or high humidity.",
        ],
    },
    "Northern_Leaf_Blight": {
        "category": "Fungal",
        "symptoms": [
            "Long, elliptical, grayish-green to tan 'cigar-shaped' lesions (2.5–15 cm long).",
            "Lesions merge during wet weather, causing premature death of upper leaves.",
        ],
        "causes": [
            "Caused by *Exserohilum turcicum* overwintering in infected corn debris.",
            "Moderate temperatures and frequent heavy dew or rain splash drive rapid spread.",
        ],
    },
    "Esca_(Black_Measles)": {
        "category": "Fungal",
        "symptoms": [
            "Interveinal yellow-red striping ('tiger-stripe' pattern) on grape leaves.",
            "Affected tissue dries out and turns necrotic, often accompanied by dark wood streaking inside trunks.",
        ],
        "causes": [
            "Complex of wood-rotting fungi (*Phaeomoniella chlamydospora*, *Phaeoacremonium* spp., *Fomitiporia*).",
            "Fungi enter through large pruning wounds and colonize vascular wood over years.",
        ],
    },
    "Leaf_blight": {
        "category": "Fungal",
        "symptoms": [
            "Irregular, dull red-to-brown spots that coalesce into large blighted patches.",
            "Infected grape leaves wither, curl, and drop prematurely.",
        ],
        "causes": [
            "Caused by *Pseudocercospora vitis* (Isariopsis leaf spot).",
            "Warm, humid late-season conditions and poor canopy airflow promote spore spread.",
        ],
    },
    "Haunglongbing_(Citrus_greening)": {
        "category": "Bacterial",
        "symptoms": [
            "Asymmetrical blotchy mottling across leaf veins (unlike uniform nutrient deficiency).",
            "Yellowing of individual shoots, stunted growth, and small, lopsided bitter fruit.",
        ],
        "causes": [
            "Caused by the phloem-limited bacterium *Candidatus* Liberibacter asiaticus.",
            "Transmitted from tree to tree by the Asian citrus psyllid (*Diaphorina citri*) or infected grafts.",
        ],
    },
    "Bacterial_spot": {
        "category": "Bacterial",
        "symptoms": [
            "Small, water-soaked, dark brown-to-black circular spots, often with a yellow halo.",
            "Spots may turn papery and drop out ('shot-hole' appearance) on peach/pepper leaves.",
        ],
        "causes": [
            "Caused by *Xanthomonas* species surviving on seeds, crop residue, and volunteers.",
            "Warm, rainy weather and wind-driven rain splash spread bacteria through leaf stomata.",
        ],
    },
    "Early_blight": {
        "category": "Fungal",
        "symptoms": [
            "Dark brown lesions with concentric rings ('bull's-eye' or target pattern) on older lower leaves.",
            "Surrounding tissue turns yellow before the leaf dies and drops.",
        ],
        "causes": [
            "Caused by *Alternaria solani* surviving in soil and infected plant debris.",
            "Warm temperatures, alternating wet/dry periods, and plant stress accelerate infection.",
        ],
    },
    "Late_blight": {
        "category": "Oomycete (Fungal-like)",
        "symptoms": [
            "Large, irregular water-soaked pale-green to dark-brown blotches on leaves and stems.",
            "White, cottony mold growth often appears on leaf undersides in humid conditions.",
        ],
        "causes": [
            "Caused by *Phytophthora infestans*, an aggressive oomycete pathogen.",
            "Cool, wet, and foggy weather enables rapid sporangia dispersal and tissue collapse.",
        ],
    },
    "Leaf_scorch": {
        "category": "Fungal",
        "symptoms": [
            "Numerous small, irregular purplish-red spots on upper strawberry leaf surfaces.",
            "Spots coalesce, turning leaves reddish-brown and 'scorched' at the margins.",
        ],
        "causes": [
            "Caused by the fungus *Diplocarpon earliana*, overwintering on infected living/dead leaves.",
            "Overhead irrigation and prolonged leaf wetness spread conidia.",
        ],
    },
    "Leaf_Mold": {
        "category": "Fungal",
        "symptoms": [
            "Pale green-to-yellowish spots on upper leaf surfaces with unclear margins.",
            "Olive-green to purplish-brown velvety mold patches on the corresponding leaf undersides.",
        ],
        "causes": [
            "Caused by *Passalora fulva* (formerly *Fulvia fulva*).",
            "High relative humidity (>85%) and poor ventilation, especially in greenhouses/tunnels.",
        ],
    },
    "Septoria_leaf_spot": {
        "category": "Fungal",
        "symptoms": [
            "Numerous small (1–3 mm) circular spots with dark brown borders and tan/gray centers.",
            "Tiny black fruiting bodies (pycnidia) may be visible in the center of older spots.",
        ],
        "causes": [
            "Caused by *Septoria lycopersici*, surviving on tomato debris and solanaceous weeds.",
            "Warm, wet weather and splashing rain/irrigation carry spores from soil to lower leaves.",
        ],
    },
    "Spider_mites": {
        "category": "Pest / Mite",
        "symptoms": [
            "Fine yellow or white stippling (pinprick dots) on upper leaf surfaces.",
            "Bronzing of foliage and fine silken webbing on leaf undersides under heavy infestation.",
        ],
        "causes": [
            "Caused by feeding of the two-spotted spider mite (*Tetranychus urticae*).",
            "Hot, dry, dusty conditions and broad-spectrum insecticides that kill natural predators favor outbreaks.",
        ],
    },
    "Target_Spot": {
        "category": "Fungal",
        "symptoms": [
            "Small water-soaked spots that expand into brown lesions with subtle concentric rings.",
            "Severe infection causes rapid yellowing and defoliation of lower and mid-canopy leaves.",
        ],
        "causes": [
            "Caused by *Corynespora cassiicola*, which persists on crop debris and alternate hosts.",
            "Warm temperatures and extended periods of leaf wetness promote spore germination.",
        ],
    },
    "Yellow_Leaf_Curl_Virus": {
        "category": "Viral",
        "symptoms": [
            "Upward curling/cupping of leaf margins, stunted shoots, and reduced leaf size.",
            "Interveinal yellowing (chlorosis) and severe flower drop.",
        ],
        "causes": [
            "Caused by Tomato Yellow Leaf Curl Virus (TYLCV), a begomovirus.",
            "Transmitted persistently by the silverleaf whitefly (*Bemisia tabaci*).",
        ],
    },
    "mosaic_virus": {
        "category": "Viral",
        "symptoms": [
            "Light- and dark-green mottled ('mosaic') patterns across the leaf blade.",
            "Leaf distortion, narrowing ('fern-leaf' appearance), and stunted plant growth.",
        ],
        "causes": [
            "Caused by Tomato Mosaic Virus (ToMV) or Tobacco Mosaic Virus (TMV).",
            "Highly stable mechanically transmitted virus spread via hands, tools, seeds, and plant contact.",
        ],
    },
}


def get_symptoms_and_causes(raw_label: str) -> dict:
    """Returns category, symptoms, and causes for a given PlantVillage class label."""
    for key, details in DISEASE_DETAILS.items():
        if key.lower() in raw_label.lower():
            return details
    return {
        "category": "Unknown",
        "symptoms": [
            "Visible discoloration, spotting, or structural abnormality on the leaf surface.",
        ],
        "causes": [
            "Potential fungal, bacterial, viral, or environmental stress factor.",
        ],
    }
