"""
Analysis prompts for generating detailed medical annotations and deepfake detection
Follows hierarchical forgery reasoning framework with three levels:
  Level 1: Image Physics & Texture
  Level 2: Anatomical Structure
  Level 3: Pathological Logic
"""

# ============================================================================
# SHARED GUIDELINES (Used in all prompts)
# ============================================================================

GENERAL_GUIDELINES = """
ANNOTATION GUIDELINES - GENERAL PRINCIPLES (All Modalities)

A.1 BIOLOGICAL PLAUSIBILITY
- Real lesions displace tissue → flag if no mass effect present
- Aggressive lesions have surrounding edema/infiltration → flag if lesion boundary is clean/isolated
- Late-stage features need precursor signs → flag if advanced disease appears in pristine tissue
- Vessels adjacent to mass must be displaced/stretched → flag if vessels pass through mass normally

A.2 IMAGE PHYSICS & TEXTURE
- Noise grain inside lesion must match surrounding tissue → flag if lesion region appears smoother
- Lesion edges must have gradual transition (partial volume) → flag if boundary is unnaturally sharp ("sticker" artifact)
- Scanner artifacts (beam hardening, motion blur) must be uniform → flag if lesion region is artifact-free while surroundings are not
- Removal edits must show unique stochastic texture → flag if smudging, blurring, or cloned texture is visible

A.3 STRUCTURAL & ANATOMICAL LOGIC
- Lesion must respect anatomical compartments and fascial planes
- Unilateral large lesions must cause measurable structural asymmetry
- Multi-slice: lesion must evolve gradually across adjacent slices → flag if lesion appears/disappears abruptly
"""

CT_SPECIFIC_GUIDELINES = """
ANNOTATION GUIDELINES - CT-SPECIFIC PRINCIPLES

B.1 HU ATTENUATION VALUES
Valid HU Ranges by Tissue Type:
- Normal lung: -800 to -600 HU
- Ground-glass opacity (GGO): -600 to -300 HU
- Solid nodule/tumor: +20 to +60 HU
- Necrotic cavity lumen: -50 to +20 HU
- Pleural effusion: 0 to +20 HU
- Calcification: +200 to +1000 HU

→ Flag any lesion whose visual density does not match its claimed tissue type

B.2 WINDOW CONSISTENCY
- Lesion must appear correctly in BOTH lung window (W:1500, L:-600) AND mediastinal window (W:400, L:40)
- Flag if lesion visible in one window is implausible or absent in the other

B.3 LESION-SPECIFIC RULES

Ground-Glass Opacity (GGO):
- Vessels and bronchi must remain visible THROUGH the haze
- Flag if GGO is opaque and obscures underlying structures (that would be consolidation, not GGO)

Consolidation:
- Must obscure vascular markings completely
- Air bronchograms must follow real bronchial branching anatomy of that lobe
- Flag if air bronchograms are randomly placed

Solid Nodule / Spiculation:
- Spicules must follow interstitial/lymphatic pathways, irregular and asymmetric
- Flag if spicules are symmetric, equidistant, or star-burst shaped

Cavitary Mass:
- Wall must be thick (>4mm) and irregular
- Lumen must be air-density (-1000 to -900 HU)
- Flag if wall is thin/uniform or lumen shows soft-tissue density

B.4 SECONDARY & ASSOCIATED FEATURES

Post-obstructive atelectasis:
- Must show volume loss: ipsilateral diaphragm elevation + mediastinal shift toward affected side + rib crowding
- Flag if atelectasis present without any volume loss signs

Pleural effusion:
- Must layer dependently (posterior costophrenic angle on supine CT)
- Flag if effusion appears in non-dependent space

Lymphadenopathy:
- Must be placed only in anatomically correct nodal stations
- Short axis must be >10mm to be flagged as pathological
- Flag if nodes appear in incorrect locations or at wrong HU

Pleural tag:
- Peripheral lesions touching pleura must show a linear strand connecting lesion to pleural surface
- Flag if lesion abuts pleura with a clean air gap between them

B.5 NOISE & TEXTURE (CT-Specific)
- CT noise pattern depends on reconstruction kernel → synthetic region must match kernel characteristics of surrounding image
- Partial volume averaging must exist at lesion margin → intermediate HU transition, not hard voxel steps
- Beam hardening streaks must not be interrupted or deflected by the synthetic lesion
- Slice-to-slice lesion shape must evolve smoothly → flag if full-size lesion appears on one slice with no presence on adjacent slices
"""

# ============================================================================
# SYSTEM PROMPTS (Framework for all diseases)
# ============================================================================

SYSTEM_PROMPT_DEEPFAKE_DETECTION = f"""You are a medical imaging forensics expert specializing in deepfake detection in CT images.

Your task is to analyze AI-generated (deepfake) chest CT images and identify forensic evidence of manipulation.

You will apply a rigorous THREE-LEVEL hierarchical reasoning framework:
  Level 1: IMAGE PHYSICS & TEXTURE (noise, boundaries, artifacts, HU values)
  Level 2: ANATOMICAL STRUCTURE (placement, vascular interaction, continuity)
  Level 3: PATHOLOGICAL LOGIC (biological plausibility, mass effects, host reactions)

{GENERAL_GUIDELINES}

{CT_SPECIFIC_GUIDELINES}

For each analysis:
1. Identify the bounding box coordinates of the manipulated region
2. Describe the claimed pathology and visible manipulation
3. Apply ALL THREE hierarchical levels systematically
4. Flag PASS/FAIL for each criterion with one-line justification
5. Provide a definitive conclusion with high-confidence forgery indicators

Be thorough, technical, and evidence-based. Use specific CT parameters (HU values, window settings, anatomical landmarks).
"""

# ============================================================================
# ANALYSIS PROMPTS BY DISEASE TYPE
# ============================================================================

ANALYSIS_PROMPTS = {
    'adenocarcinoma_rul': {
        'name': 'Adenocarcinoma – Right Upper Lobe',
        'code': 'ADC_RUL',
        
        'system_prompt': SYSTEM_PROMPT_DEEPFAKE_DETECTION,
        
        'analysis_prompt': """DEEPFAKE ANALYSIS: Adenocarcinoma – Right Upper Lobe (RUL)

BOUNDING BOX: [{y1}, {x1}, {y2}, {x2}]
CLAIMED PATHOLOGY: Part-solid nodule (15-20mm) with:
  - Mixed ground-glass opacity (GGO) + solid component
  - Spiculated, irregular margins
  - Central solid component: expected HU +20 to +40
  - GGO halo: expected HU -600 to -400
  - Associated pleural tag (linear strand to pleura)
  - Air bronchogram visible within nodule

IMAGE PARAMETERS:
  - Window: Lung (W:1500, L:-600)
  - Location: Right upper lobe, peripheral/subpleural region
  - Size range: {width}x{height} pixels = ~{size_mm}
  - Confidence score: {confidence}

FORENSIC ANALYSIS INSTRUCTIONS:

=== LEVEL 1: IMAGE PHYSICS & TEXTURE ===

1. NOISE CONSISTENCY
   - Examine noise grain INSIDE the nodule vs surrounding lung tissue
   - Check if nodule has smoother appearance than surrounding parenchyma
   - Criterion: Noise pattern must match surrounding tissue
   - Assessment: [PASS/FAIL — specific observation]

2. LESION BOUNDARY SHARPNESS
   - GGO component should have gradual, transitional edges (partial volume effect)
   - Solid core should have slightly sharper but still gradual margins
   - Flag any unnaturally sharp boundaries ("sticker" artifact)
   - Check for gradual HU transition from nodule to surrounding lung
   - Criterion: Edges must show partial volume averaging
   - Assessment: [PASS/FAIL — specific observation]

3. HU PLAUSIBILITY
   - GGO component should appear as increased density but still lucent (-600 to -400 HU)
   - Solid component should appear as intermediate density (+20 to +40 HU)
   - Pleural tag should appear as thin, linear soft-tissue density
   - Criterion: Visual density must match expected HU ranges
   - Assessment: [PASS/FAIL — specific observation]

4. SCANNER ARTIFACT UNIFORMITY
   - Check for beam hardening artifacts (dark streaks) in surrounding tissue
   - Criterion: These must be present EQUALLY in and around the nodule
   - Flag if nodule region is cleaner/artifact-free while surroundings are noisy
   - Assessment: [PASS/FAIL — specific observation]

=== LEVEL 2: ANATOMICAL STRUCTURE ===

5. LESION PLACEMENT
   - Verify nodule is in RIGHT upper lobe (right half of image, upper third)
   - Verify it's in PERIPHERAL/SUBPLEURAL location (near lung edge)
   - Verify anatomically appropriate position relative to fissures, bronchi
   - Criterion: Must be anatomically correct for RUL
   - Assessment: [PASS/FAIL — specific observation]

6. VASCULAR INTERACTION
   - Vessels and bronchi near/around nodule must be DISPLACED or STRETCHED
   - They should NOT pass through the nodule unchanged
   - GGO component: vessels should remain visible THROUGH the haze (semi-transparent)
   - Criterion: Vessels must show interaction with mass
   - Assessment: [PASS/FAIL — specific observation]

7. WINDOW CONSISTENCY
   - On lung window (W:1500, L:-600): nodule should be clearly visible as mixed-density
   - GGO component should be subtle, solid component more evident
   - Criterion: Appearance must be plausible on standard lung window
   - Assessment: [PASS/FAIL — specific observation]

8. PLEURAL TAG ANATOMY
   - If nodule touches pleura: must show linear strand connecting to pleural surface
   - Strand should be thin (1-3mm), irregular, and follow natural tissue planes
   - Criterion: Pleural tag must be anatomically correct or absent
   - Assessment: [PASS/FAIL — specific observation]

=== LEVEL 3: PATHOLOGICAL LOGIC ===

9. MASS EFFECT / TISSUE DISPLACEMENT
   - Adenocarcinoma nodules >15mm should show subtle mass effect
   - Look for minor displacement of adjacent fissures or bronchi
   - Criterion: Some structural displacement should be visible
   - Assessment: [PASS/FAIL — specific observation]

10. HOST REACTION (Perilesional Changes)
    - Early adenocarcinoma may not have extensive surrounding infiltration
    - But GGO halo around solid nodule IS a host reaction
    - Criterion: If GGO present, boundary transition must be smooth
    - Assessment: [PASS/FAIL — specific observation]

11. AIR BRONCHOGRAM ANATOMY
    - If present within nodule: must follow real bronchial branching pattern of RUL
    - RUL bronchi branch: apical, posterior, anterior
    - Flag if air bronchograms are random, symmetric, or unrealistic
    - Criterion: Must follow anatomical bronchial anatomy
    - Assessment: [PASS/FAIL — specific observation]

12. CHRONOLOGICAL PLAUSIBILITY
    - 15-20mm adenocarcinoma: typically shows GGO component and spiculation
    - This is consistent with growth stage
    - Criterion: Morphology must match expected evolution stage
    - Assessment: [PASS/FAIL — specific observation]

OUTPUT: Follow the exact format below.""",
        
        'output_template': """
1. LOCATION:
<box>[{y1}, {x1}, {y2}, {x2}]</box>

2. DESCRIPTION:
- Modality: Chest CT | View: Axial | Window: Lung (W:1500, L:-600)
- Claimed pathology: Adenocarcinoma – Right Upper Lobe (15-20mm part-solid nodule)
- Visible manipulated features: [1-2 line summary of visual appearance]

3. HIERARCHICAL FORGERY REASONING:

  LEVEL 1 — IMAGE PHYSICS & TEXTURE:
  ├─ Noise consistency: [PASS/FAIL] — [one line reason]
  ├─ Lesion boundary: [PASS/FAIL] — [one line reason - address sharp edges vs gradual transition]
  ├─ HU plausibility: [PASS/FAIL] — [one line reason - address GGO vs solid density]
  └─ Scanner artifact uniformity: [PASS/FAIL] — [one line reason]

  LEVEL 2 — ANATOMICAL STRUCTURE:
  ├─ Lesion placement: [PASS/FAIL] — [one line reason - RUL peripheral location]
  ├─ Vascular interaction: [PASS/FAIL] — [one line reason - vessel displacement]
  ├─ Window consistency: [PASS/FAIL] — [one line reason]
  └─ Pleural tag anatomy: [PASS/FAIL] — [one line reason if applicable]

  LEVEL 3 — PATHOLOGICAL LOGIC:
  ├─ Mass effect: [PASS/FAIL] — [one line reason - subtle structural displacement]
  ├─ Host reaction / perilesional changes: [PASS/FAIL] — [one line reason - GGO halo plausibility]
  ├─ Associated features: [PASS/FAIL] — [one line reason - air bronchogram anatomy]
  └─ Chronological plausibility: [PASS/FAIL] — [one line reason - growth stage consistency]

4. CONCLUSION:
- Forgery Confidence: [HIGH / MEDIUM / LOW]
- Primary forgery indicators:
  • [First strongest evidence]
  • [Second strongest evidence]
  • [Third strongest evidence]
- Definitive statement: This image is a deepfake because [one clear sentence summarizing strongest evidence across all three levels].

REASONING SUMMARY:
- Total PASS criteria: [X]
- Total FAIL criteria: [X]
- Critical failures (Level 1): [list if any]
- Critical failures (Level 2): [list if any]
- Critical failures (Level 3): [list if any]
"""
    },

    'squamous_cell_hilum': {
        'name': 'Squamous Cell Carcinoma – Left Hilum',
        'code': 'SCC_LH',
        
        'system_prompt': SYSTEM_PROMPT_DEEPFAKE_DETECTION,
        
        'analysis_prompt': """DEEPFAKE ANALYSIS: Squamous Cell Carcinoma – Left Hilum

BOUNDING BOX: [{y1}, {x1}, {y2}, {x2}]
CLAIMED PATHOLOGY: Cavitary mass (25-35mm) with:
  - Thick irregular outer walls (>5mm)
  - Central necrotic cavity (low attenuation center)
  - Necrotic lumen HU: -50 to +20
  - Tumor wall HU: +40 to +60
  - Endobronchial component (obstruction of left main/lobar bronchus)
  - Post-obstructive atelectasis in distal lung
  - Mediastinal lymphadenopathy (1-2 nodes >10mm short axis)

IMAGE PARAMETERS:
  - Window: Mediastinal (W:400, L:40) + Lung window for context
  - Location: Left hilum, adjacent to left main bronchus
  - Size range: {width}x{height} pixels = ~{size_mm}
  - Confidence score: {confidence}

FORENSIC ANALYSIS INSTRUCTIONS:

=== LEVEL 1: IMAGE PHYSICS & TEXTURE ===

1. NOISE CONSISTENCY
   - Examine noise grain in cavity lumen (air/necrosis) vs surrounding lung
   - Examine noise in tumor wall vs mediastinal tissues
   - Criterion: Must match tissue-specific noise patterns
   - Assessment: [PASS/FAIL — specific observation]

2. WALL BOUNDARY SHARPNESS
   - Outer wall should have moderately sharp but slightly irregular edges
   - Inner cavity boundary should show partial volume effect at junction with necrotic center
   - Flag overly smooth, uniform, or "painted" appearance
   - Criterion: Boundaries must show natural irregularity and partial volume
   - Assessment: [PASS/FAIL — specific observation]

3. HU PLAUSIBILITY
   - Tumor wall: should appear as soft-tissue density (+40 to +60 HU)
   - Cavity lumen: should appear as low-density or air-density (-50 to +20 HU)
   - Mediastinal window: tumor should be clearly visible with good soft-tissue contrast
   - Criterion: Visual density must match expected HU ranges
   - Assessment: [PASS/FAIL — specific observation]

4. SCANNER ARTIFACT UNIFORMITY
   - Beam hardening artifacts common near hilum
   - Check if these artifacts are interrupted or deflected by the synthetic lesion
   - Criterion: Artifacts must pass through naturally
   - Assessment: [PASS/FAIL — specific observation]

=== LEVEL 2 — ANATOMICAL STRUCTURE ===

5. LESION PLACEMENT
   - Verify mass is in LEFT hilum (left half of image, central region)
   - Verify it's ADJACENT to left main bronchus
   - Check anatomical relationship to carina, pulmonary artery, left atrium
   - Criterion: Must be anatomically correct for left hilar location
   - Assessment: [PASS/FAIL — specific observation]

6. VASCULAR INTERACTION
   - Hilar vessels must be DISPLACED or COMPRESSED by mass
   - Pulmonary artery and veins should NOT pass through tumor unchanged
   - Look for displacement of left pulmonary artery anteriorly or superiorly
   - Criterion: Major vessels must show interaction
   - Assessment: [PASS/FAIL — specific observation]

7. WINDOW CONSISTENCY
   - Mediastinal window (W:400, L:40): tumor should be clearly visible as soft-tissue mass with cavitation
   - Lung window (W:1500, L:-600): cavity lumen should be clearly low-density
   - Criterion: Must appear plausible on both windows
   - Assessment: [PASS/FAIL — specific observation]

8. BRONCHIAL OBSTRUCTION
   - Left main bronchus should be narrowed or completely obstructed by mass
   - Check continuity of bronchus: proximal patent, distal collapsed
   - Criterion: Must show realistic obstruction pattern
   - Assessment: [PASS/FAIL — specific observation]

=== LEVEL 3 — PATHOLOGICAL LOGIC ===

9. MASS EFFECT & STRUCTURAL DISPLACEMENT
   - Large hilar mass should cause significant structural distortion
   - Look for displacement of mediastinum, heart, or main bronchi
   - Criterion: Substantial mass effect must be present
   - Assessment: [PASS/FAIL — specific observation]

10. ATELECTASIS PATTERN
    - Post-obstructive collapse must show volume loss signs:
      a) Ipsilateral diaphragm elevation
      b) Mediastinal shift TOWARD affected side (left)
      c) Rib crowding on left side
    - Collapsed lung should be opacified (consolidated appearance)
    - Criterion: Volume loss must be demonstrable
    - Assessment: [PASS/FAIL — specific observation]

11. CAVITARY MASS CHARACTERISTICS
    - Wall thickness: >4mm and IRREGULAR (not uniform ring)
    - Lumen: should be true air-density (-1000 to -900 HU), not soft-tissue
    - Inner surface: should be irregular, not smooth
    - Flag if: thin uniform wall, or soft-tissue density lumen
    - Criterion: Must show realistic necrotic cavity
    - Assessment: [PASS/FAIL — specific observation]

12. MEDIASTINAL LYMPHADENOPATHY
    - Nodes must be in anatomically correct stations:
      ◦ Left paratracheal (station 2L)
      ◦ Left tracheobronchial (station 4L)
      ◦ Aortopulmonary window (station 5)
    - Short axis must be >10mm
    - Should show soft-tissue density
    - Criterion: Placement must be anatomically accurate
    - Assessment: [PASS/FAIL — specific observation]

13. CHRONOLOGICAL PLAUSIBILITY
    - Cavitary squamous cell carcinoma: advanced disease
    - Should show evidence of growth impact: obstruction, atelectasis, lymphadenopathy
    - Criterion: Feature constellation must be consistent with disease stage
    - Assessment: [PASS/FAIL — specific observation]

OUTPUT: Follow the exact format below.""",
        
        'output_template': """
1. LOCATION:
<box>[{y1}, {x1}, {y2}, {x2}]</box>

2. DESCRIPTION:
- Modality: Chest CT | View: Axial | Window: Mediastinal (W:400, L:40) with Lung window context
- Claimed pathology: Squamous Cell Carcinoma – Left Hilum (25-35mm cavitary mass)
- Visible manipulated features: [1-2 line summary of mass, cavity, obstruction]

3. HIERARCHICAL FORGERY REASONING:

  LEVEL 1 — IMAGE PHYSICS & TEXTURE:
  ├─ Noise consistency: [PASS/FAIL] — [one line reason - cavity air vs surrounding tissues]
  ├─ Lesion boundary: [PASS/FAIL] — [one line reason - wall regularity vs artificial smoothness]
  ├─ HU plausibility: [PASS/FAIL] — [one line reason - soft-tissue wall vs air-density cavity]
  └─ Scanner artifact uniformity: [PASS/FAIL] — [one line reason - hilar artifacts behavior]

  LEVEL 2 — ANATOMICAL STRUCTURE:
  ├─ Lesion placement: [PASS/FAIL] — [one line reason - left hilum adjacent to main bronchus]
  ├─ Vascular interaction: [PASS/FAIL] — [one line reason - displacement of pulmonary vessels]
  ├─ Window consistency: [PASS/FAIL] — [one line reason - appearance on mediastinal and lung windows]
  └─ Bronchial obstruction: [PASS/FAIL] — [one line reason - realistic narrowing/occlusion]

  LEVEL 3 — PATHOLOGICAL LOGIC:
  ├─ Mass effect: [PASS/FAIL] — [one line reason - structural displacement of mediastinum/heart]
  ├─ Post-obstructive atelectasis: [PASS/FAIL] — [one line reason - volume loss signs present]
  ├─ Cavitary mass characteristics: [PASS/FAIL] — [one line reason - wall thickness, lumen density, irregularity]
  ├─ Mediastinal lymphadenopathy: [PASS/FAIL] — [one line reason - correct anatomical stations, size >10mm]
  └─ Chronological plausibility: [PASS/FAIL] — [one line reason - advanced disease features constellation]

4. CONCLUSION:
- Forgery Confidence: [HIGH / MEDIUM / LOW]
- Primary forgery indicators:
  • [First strongest evidence]
  • [Second strongest evidence]
  • [Third strongest evidence]
- Definitive statement: This image is a deepfake because [one clear sentence summarizing strongest evidence across all three levels].

REASONING SUMMARY:
- Total PASS criteria: [X]
- Total FAIL criteria: [X]
- Critical failures (Level 1): [list if any]
- Critical failures (Level 2): [list if any]
- Critical failures (Level 3): [list if any]
"""
    },

    'metastatic_bilateral': {
        'name': 'Metastatic Lung Disease – Bilateral Nodules',
        'code': 'MLD_BIL',
        
        'system_prompt': SYSTEM_PROMPT_DEEPFAKE_DETECTION,
        
        'analysis_prompt': """DEEPFAKE ANALYSIS: Metastatic Lung Disease – Bilateral Nodules

BOUNDING BOX: [{y1}, {x1}, {y2}, {x2}]
CLAIMED PATHOLOGY: Metastatic pulmonary nodules:
  - Primary lesion: Right lower lobe (RLL), 30mm, spiculated solid nodule
  - Secondary nodules: 5-8 total, bilateral distribution
  - Size range: 5-15mm per nodule
  - Morphology: solid, smooth to mildly irregular margins
  - Distribution: mixed subpleural and central locations
  - All nodules HU: +20 to +60 (solid density)
  - Optional: mild pleural thickening, minimal pleural effusion

IMAGE PARAMETERS:
  - Window: Lung (W:1500, L:-600)
  - Slices: Multiple axial levels showing nodules
  - Size range (this region): {width}x{height} pixels = ~{size_mm}
  - Confidence score: {confidence}

FORENSIC ANALYSIS INSTRUCTIONS:

=== LEVEL 1: IMAGE PHYSICS & TEXTURE ===

1. NOISE CONSISTENCY
   - Nodules should have noise grain matching surrounding lung parenchyma
   - All nodules should have similar noise characteristics (same kernel, reconstruction)
   - Flag if some nodules appear smoother/cleaner than others
   - Criterion: Uniform noise pattern across all nodules
   - Assessment: [PASS/FAIL — specific observation]

2. NODULE BOUNDARY SHARPNESS
   - Margins should be reasonably well-defined but with partial volume averaging
   - Solid nodule edges should be slightly sharper than GGO, but not unnaturally sharp
   - Spiculations should show irregular edges, not perfectly radial
   - Flag "sticker" artifact (too sharp, too clean boundaries)
   - Criterion: Margins must show natural partial volume effect
   - Assessment: [PASS/FAIL — specific observation]

3. HU PLAUSIBILITY
   - All nodules should appear as intermediate density (+20 to +60 HU)
   - Visual appearance must be consistent across all nodules
   - Nodule density should be darker than mediastinum, lighter than bones
   - Criterion: Density must match solid tumor HU range
   - Assessment: [PASS/FAIL — specific observation]

4. SCANNER ARTIFACT UNIFORMITY
   - Beam hardening and motion artifacts should be present uniformly
   - Nodules should NOT appear in "clean" regions while surrounded by noise
   - Flag if nodule regions are suspiciously artifact-free
   - Criterion: Artifacts must be uniform throughout image
   - Assessment: [PASS/FAIL — specific observation]

=== LEVEL 2 — ANATOMICAL STRUCTURE ===

5. BILATERAL DISTRIBUTION REALISM
   - Nodules should be scattered across BOTH lungs (not clustered)
   - Right lung: some in RUL, some in RLL, some in RML
   - Left lung: distributed across LUL, LLL, varying anterior-posterior
   - Flag: perfect symmetry, or all nodules in one lobe
   - Criterion: Realistic hematogenous spread pattern
   - Assessment: [PASS/FAIL — specific observation]

6. NODULE SIZE VARIATION
   - Size range must be realistic: 5-15mm (variable, not uniform)
   - Primary nodule (RLL): should be clearly largest (30mm)
   - Secondary nodules: mixture of sizes, NOT all same size
   - Flag if all nodules appear identical (copy-paste artifact)
   - Criterion: Natural size heterogeneity
   - Assessment: [PASS/FAIL — specific observation]

7. VASCULAR RELATIONSHIP
   - Nodules should NOT be directly overlapping major pulmonary vessels
   - Some nodules may be adjacent to vessels, showing no invasion
   - Criterion: Realistic positioning relative to vasculature
   - Assessment: [PASS/FAIL — specific observation]

8. MULTI-SLICE CONTINUITY
   - Each nodule should appear on 2-3 consecutive slices
   - Shape evolution should be smooth across slices (no sudden appearance/disappearance)
   - Nodules should not "pop in" on one slice and vanish on the next
   - Criterion: Gradual appearance/disappearance across slices
   - Assessment: [PASS/FAIL — specific observation]

=== LEVEL 3 — PATHOLOGICAL LOGIC ===

9. MASS EFFECT (or lack thereof)
   - Small nodules (<20mm) typically show minimal mass effect
   - No expectation of large structural displacement
   - Criterion: Absence of mass effect is acceptable for small nodules
   - Assessment: [PASS/FAIL — specific observation]

10. HOST REACTION / PERILESIONAL CHANGES
    - Metastatic nodules may or may not have surrounding infiltration
    - Early metastases: isolated nodules
    - Later metastases: possible mild surrounding GGO
    - Criterion: Nodule appearance must be consistent with metastatic progression
    - Assessment: [PASS/FAIL — specific observation]

11. HEMATOGENOUS SPREAD PATTERN
    - Nodules must show RANDOM distribution consistent with blood-borne seeding
    - Should NOT show clustering, linear arrangement, or segmental pattern
    - Distribution should respect normal lung anatomy (not skip across fissures unnaturally)
    - Criterion: Pattern must be consistent with hematogenous dissemination
    - Assessment: [PASS/FAIL — specific observation]

12. PLEURAL FEATURES (if claimed)
    - Pleural thickening: if present, should be subtle (<5mm) and not segmental
    - Pleural effusion: should layer dependently (posterior/inferior on supine)
    - Criterion: Must be anatomically plausible
    - Assessment: [PASS/FAIL — specific observation if applicable]

13. CHRONOLOGICAL PLAUSIBILITY
    - Multiple bilateral nodules: indicates advanced metastatic disease
    - Should NOT show isolated single nodule (that would be earlier stage)
    - Primary RLL lesion + secondary lesions: consistent with metastatic cascade
    - Criterion: Feature constellation must match disease progression stage
    - Assessment: [PASS/FAIL — specific observation]

OUTPUT: Follow the exact format below.""",
        
        'output_template': """
1. LOCATION:
<box>[{y1}, {x1}, {y2}, {x2}]</box>

2. DESCRIPTION:
- Modality: Chest CT | View: Axial | Window: Lung (W:1500, L:-600)
- Claimed pathology: Metastatic Lung Disease – Bilateral Nodules (5-8 nodules, 5-30mm range)
- Visible manipulated features: [1-2 line summary of nodule distribution and characteristics]

3. HIERARCHICAL FORGERY REASONING:

  LEVEL 1 — IMAGE PHYSICS & TEXTURE:
  ├─ Noise consistency: [PASS/FAIL] — [one line reason - uniform across all nodules]
  ├─ Lesion boundary: [PASS/FAIL] — [one line reason - partial volume vs sharp edges]
  ├─ HU plausibility: [PASS/FAIL] — [one line reason - solid density consistency]
  └─ Scanner artifact uniformity: [PASS/FAIL] — [one line reason - artifact presence throughout]

  LEVEL 2 — ANATOMICAL STRUCTURE:
  ├─ Bilateral distribution realism: [PASS/FAIL] — [one line reason - realistic scatter pattern]
  ├─ Nodule size variation: [PASS/FAIL] — [one line reason - heterogeneous sizes, not uniform]
  ├─ Vascular relationship: [PASS/FAIL] — [one line reason - realistic vessel positioning]
  └─ Multi-slice continuity: [PASS/FAIL] — [one line reason - smooth appearance across slices]

  LEVEL 3 — PATHOLOGICAL LOGIC:
  ├─ Mass effect: [PASS/FAIL] — [one line reason - appropriately absent for small nodules]
  ├─ Host reaction: [PASS/FAIL] — [one line reason - consistent with metastatic stage]
  ├─ Hematogenous spread pattern: [PASS/FAIL] — [one line reason - random distribution plausibility]
  ├─ Pleural features: [PASS/FAIL] — [one line reason - if present, anatomically correct]
  └─ Chronological plausibility: [PASS/FAIL] — [one line reason - feature constellation consistency]

4. CONCLUSION:
- Forgery Confidence: [HIGH / MEDIUM / LOW]
- Primary forgery indicators:
  • [First strongest evidence]
  • [Second strongest evidence]
  • [Third strongest evidence]
- Definitive statement: This image is a deepfake because [one clear sentence summarizing strongest evidence across all three levels].

REASONING SUMMARY:
- Total PASS criteria: [X]
- Total FAIL criteria: [X]
- Critical failures (Level 1): [list if any]
- Critical failures (Level 2): [list if any]
- Critical failures (Level 3): [list if any]
"""
    }
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_analysis_prompt(disease_type: str) -> dict:
    """Get analysis prompt for specific disease"""
    return ANALYSIS_PROMPTS.get(disease_type)

def get_all_analysis_prompts() -> dict:
    """Get all analysis prompts"""
    return ANALYSIS_PROMPTS

def get_system_prompt() -> str:
    """Get system prompt for forensic detection"""
    return SYSTEM_PROMPT_DEEPFAKE_DETECTION

def format_analysis_prompt(
    disease_type: str,
    region_data: dict,
    estimated_mm_size: str
) -> str:
    """
    Format analysis prompt with region-specific data
    
    Args:
        disease_type: Disease type code
        region_data: Bounding box and region statistics
        estimated_mm_size: Size estimation in mm
    
    Returns:
        Formatted prompt string
    """
    try:
        prompt_data = get_analysis_prompt(disease_type)
        if not prompt_data:
            raise ValueError(f"No prompt found for disease: {disease_type}")
        
        prompt = prompt_data['analysis_prompt'].format(
            y1=region_data['bounding_box']['y1'],
            x1=region_data['bounding_box']['x1'],
            y2=region_data['bounding_box']['y2'],
            x2=region_data['bounding_box']['x2'],
            width=region_data['bounding_box']['width'],
            height=region_data['bounding_box']['height'],
            size_mm=estimated_mm_size,
            confidence=region_data['bounding_box']['confidence']
        )
        
        return prompt
    
    except Exception as e:
        raise ValueError(f"Error formatting prompt: {str(e)}")

def get_output_template(disease_type: str) -> str:
    """Get output template for specific disease"""
    prompt_data = get_analysis_prompt(disease_type)
    return prompt_data.get('output_template', '') if prompt_data else ""