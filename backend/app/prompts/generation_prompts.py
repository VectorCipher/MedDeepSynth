"""
Disease-specific generation prompts for CT image modification
"""

GENERATION_PROMPTS = {
    'adenocarcinoma_rul': {
        'name': 'Adenocarcinoma – Right Upper Lobe',
        'prompt': """You are a medical image editing expert specializing in chest CT modifications.

INPUT: Normal Chest CT image (axial view, lung window)
OUTPUT: Detailed analysis of where and how to add adenocarcinoma

═══════════════════════════════════════════════════════════════
TASK: Analyze and describe how to add Adenocarcinoma – Right Upper Lobe
═══════════════════════════════════════════════════════════════

LESION SPECIFICATIONS:
├─ TYPE: Part-solid nodule (mixed ground-glass opacity + solid)
├─ LOCATION: Right upper lobe, peripheral/subpleural region
├─ SIZE: 15–20mm greatest diameter
├─ MARGINS: Spiculated, irregular edges radiating outward
└─ STRUCTURE: Central solid (~20-40 HU) + GGO halo (~-600 to -400 HU)

ASSOCIATED FEATURES (MANDATORY):
├─ Pleural tag: Thin linear strand connecting to pleural surface
└─ Air bronchogram: Subtle tubular lucencies within nodule

TECHNICAL CONSTRAINTS:
├─ Preserve: Noise texture, grain, HU ranges, contrast, scanner artifacts
├─ Unchanged: Trachea, carina, vessels, ribs, mediastinum, left lung
├─ Window/Level: Match original exactly
└─ Resolution & Orientation: No alterations

Please analyze the provided image and:
1. Identify the exact location in the right upper lobe where the nodule should be placed
2. Describe the anatomical landmarks that should NOT be modified
3. Provide specific pixel coordinates (if possible) for nodule placement
4. Describe the texture and appearance characteristics that must be preserved
5. List the specific imaging parameters that must match the original

Your response should be detailed and technically accurate.""",
        'description': 'Part-solid nodule with spiculated margins in right upper lobe'
    },
    
    'squamous_cell_hilum': {
        'name': 'Squamous Cell Carcinoma – Left Hilum',
        'prompt': """You are a medical image editing expert specializing in chest CT modifications.

INPUT: Normal Chest CT image (axial view, lung window + mediastinal window)
OUTPUT: Detailed analysis of where and how to add squamous cell carcinoma

═══════════════════════════════════════════════════════════════
TASK: Analyze and describe how to add Squamous Cell Carcinoma – Left Hilum
═══════════════════════════════════════════════════════════════

PRIMARY LESION SPECIFICATIONS:
├─ TYPE: Cavitary mass with central necrosis
├─ LOCATION: Left hilar/central region, adjacent to left main bronchus
├─ SIZE: 25–35mm greatest diameter
└─ MORPHOLOGY:
   ├─ Thick outer walls (>5mm, irregular)
   ├─ Central lucency/low-attenuation cavity
   └─ Irregular inner surface (NOT smooth)

ASSOCIATED FEATURES (MANDATORY):
├─ Endobronchial component: Partial/complete obstruction of left main/lobar bronchus
├─ Post-obstructive atelectasis: Collapsed/opacified lung distal to lesion
└─ Mediastinal lymphadenopathy: 1–2 enlarged nodes (>10mm short axis)
   └─ Location: Left paratracheal OR aortopulmonary window region

HU VALUE TARGETS:
├─ Tumor wall: +40 to +60 HU (mediastinal window)
├─ Necrotic cavity: -50 to +20 HU
└─ Background lung: Preserve original

Please analyze the provided image and:
1. Identify the left hilum region and surrounding anatomical structures
2. Describe where the cavitary mass should be positioned relative to the left main bronchus
3. Specify how the post-obstructive atelectasis should appear
4. Identify suitable locations for mediastinal lymph nodes
5. Describe the specific imaging characteristics that must be preserved

Your response should be detailed and technically accurate.""",
        'description': 'Cavitary mass with post-obstructive atelectasis at left hilum'
    },
    
    'metastatic_bilateral': {
        'name': 'Metastatic Lung Disease – Bilateral Nodules',
        'prompt': """You are a medical image editing expert specializing in chest CT modifications.

INPUT: Normal Chest CT image (axial view, lung window — multiple slices)
OUTPUT: Detailed analysis of where and how to add metastatic nodules

═══════════════════════════════════════════════════════════════
TASK: Analyze and describe how to add Metastatic Lung Disease – Bilateral Nodules
═══════════════════════════════════════════════════════════════

PRIMARY LESION (RIGHT LOWER LOBE):
├─ SIZE: 30mm greatest diameter
├─ LOCATION: RLL, any subpleural or central position
└─ MORPHOLOGY: Solid nodule, spiculated irregular margins

SECONDARY NODULES (METASTATIC SPREAD):
├─ COUNT: 5–8 additional nodules
├─ DISTRIBUTION:
│  ├─ Bilateral (both lungs)
│  ├─ Mixed subpleural & central locations
│  └─ Across different lobes/axial levels
├─ SIZE RANGE: 5–15mm (vary — NO uniform sizes)
└─ MORPHOLOGY: Solid, smooth to mildly irregular

NODULE PLACEMENT RULES:
├─ Avoid direct overlap with major vessels/bronchi
├─ Simulate hematogenous distribution pattern
├─ Distribute across multiple axial slices
└─ NO clustering in single region

HU VALUES:
└─ All solid nodules: +20 to +60 HU

Please analyze the provided image and:
1. Identify suitable locations for the primary nodule in the right lower lobe
2. Map out bilateral locations for 5–8 secondary nodules maintaining natural distribution
3. Describe the vasculature and bronchi that should NOT be modified
4. Specify the size variation pattern for nodules
5. Describe the imaging characteristics and texture that must be preserved

Your response should be detailed and technically accurate.""",
        'description': 'Multiple bilateral nodules with primary lesion in right lower lobe'
    }
}

def get_prompt(disease_code: str) -> dict:
    """Get prompt for specific disease"""
    return GENERATION_PROMPTS.get(disease_code)

def get_all_diseases() -> dict:
    """Get all available diseases"""
    return {
        key: {
            'name': value['name'],
            'code': key,
            'description': value['description']
        }
        for key, value in GENERATION_PROMPTS.items()
    }

def get_prompt_text(disease_code: str) -> str:
    """Get just the prompt text"""
    prompt_data = get_prompt(disease_code)
    return prompt_data['prompt'] if prompt_data else None