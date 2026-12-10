# DiagramDigest knowledge base

These notes are retrieved by the agents (BM25 retrieval over `##` sections). They describe how to read architectural floor plans and how to turn them into quantities and costs.

## Reading floor plans: symbol conventions
- **Walls**: thick solid or hatched lines. Exterior walls are usually thicker (200-400 mm) than interior partitions (75-150 mm). Filled black or grey poché means load-bearing or masonry.
- **Doors**: a gap in a wall with a quarter-circle arc showing the swing. A double arc is a double door. Parallel lines inside the wall are a sliding door. A door on the building perimeter is an exterior door.
- **Windows**: a break in an exterior wall drawn with two or three thin parallel lines (the glazing) across the wall thickness.
- **Stairs**: parallel treads with an arrow for "UP" or "DN". A diagonal break line means the stair continues on another floor.
- **Sanitary fixtures**: toilet (oval bowl and tank rectangle), sink (small rectangle or oval with a drain dot), bathtub (long rounded rectangle about 1.7 x 0.7 m), shower (square with diagonal cross or drain).
- **Kitchen**: a continuous counter run along the walls, about 600 mm deep, with sink, hob (four circles) and fridge symbols.
- **Text labels**: room names (often abbreviated: BR/MH = bedroom, LR/OH = living, K/KT = kitchen, WC/KH = bathroom, ET/HALL = entry), and areas in m² or ft². Dimension strings show lengths in mm, cm, m or feet-inches.

## CubiCasa5K dataset taxonomy
CubiCasa5K (Kalervo et al., 2019) has 5,000 floor plan images, mainly Finnish real-estate plans, in three styles: high_quality_architectural, high_quality and colorful. Each plan has an SVG annotation (`model.svg`) with polygons for:
- Structural: Wall, Railing.
- Openings: Window, Door.
- Rooms (Space classes): Outdoor, Kitchen, LivingRoom, Bedroom, Bath, Entry/Hall/Corridor, Storage, Garage, Sauna, Utility, DraughtLobby, Dining, Closet/WalkIn, plus "Undefined".
- Icons (FixedFurniture classes): Closet, ElectricalAppliance, Toilet, Sink, SaunaBench, Fireplace, Bathtub, Chimney, plus shower, washing machine, kitchen cabinets and others.
Finnish labels often seen on CubiCasa plans: MH = makuuhuone (bedroom), OH = olohuone (living room), K/KT = keittiö (kitchen), KH = kylpyhuone (bathroom), S = sauna, ET = eteinen (entry), VH = vaatehuone (walk-in closet), PH = pesuhuone (washroom), WC = toilet, TK = tekninen tila (technical room), PARV = parveke (balcony), AK = autokatos (carport).
The ScanShift variant (Carrara et al., 2026) re-renders the plans with scanner artefacts (blur, skew, noise, JPEG compression) to test robustness. Its result is that detectors trained only on clean CAD rasters degrade sharply on scans. Train with augmentation (blur, noise, perspective, contrast) when inputs may be photos or scans.

## AntPlan and FloorplanQA
- **AntPlan** (Rodionov et al., 2026) gives architectural floor plans with dense furniture annotations (beds, sofas, tables, wardrobes, kitchen units). It is useful for counting fixtures and furniture that affect FF&E (furniture, fixtures and equipment) budgets.
- **FloorplanQA** (Rodionov et al., 2026) tests spatial reasoning over structured floor-plan representations (room adjacency, areas, distances). It shows that LLMs answer area and distance questions more reliably from structured JSON (room polygons with coordinates) than from raw images. That is why DiagramDigest first converts the drawing to structured JSON (rooms, walls, openings) and then reasons over that JSON.

## Roboflow architectural-blueprint dataset
The Roboflow Universe project `estima-zza1m/architectural-blueprint` is an object-detection dataset of blueprint drawings with element classes such as doors, windows, walls, stairs and sanitary or kitchen symbols. It is exported in YOLO format and can be merged with the CubiCasa-derived labels via `training/prepare_roboflow.py` (requires ROBOFLOW_API_KEY).

## Establishing drawing scale
Use these in order of reliability:
1. Dimension strings with explicit units (e.g. "4200", "4.2 m", "13'-9\""). Divide the dimensioned length by its pixel length.
2. Room area labels (e.g. "12.5 m²"). Scale = sqrt(area_m2 / area_px).
3. Standard element sizes: interior door leaf about 0.8-0.9 m, exterior door about 0.9-1.0 m, bathtub about 1.7 m, single bed about 2.0 m.
4. Typical totals: apartments 35-120 m², detached houses 90-250 m².
Always report which method set the scale, because it drives the confidence of the whole estimate.

Nordic sales plans often print two totals as "A/B m²", e.g. "150/189 m²": A is the living area (asuinpinta-ala,
net) and B the gross floor area (kerrosala, measured to the outside of the walls). Use B directly as GFA. A single
total is a net living area: GFA ≈ net × 1.12. Unheated spaces (carport "AK", storage "VAR", porch "KUISTI",
terrace "TERASSI") are usually outside both figures.

## Quantity takeoff rules
- **Gross floor area (GFA)**: outside face of exterior walls. If you only know net room areas, GFA ≈ net area × 1.12 to 1.18 (walls and shafts).
- **Exterior wall area** = exterior perimeter × storey height − window and exterior door openings (deduct about 1.4 m² per window and 2.0 m² per exterior door).
- **Interior partition area** = interior wall length × storey height − interior door openings (about 1.8 m² each). Partition costs already include drywall on both sides.
- **Perimeter estimate without walls**: for a roughly rectangular footprint of area A, perimeter ≈ 4·sqrt(A) × 1.1 (compactness allowance). Plans with many recesses use × 1.25.
- **Interior wall length estimate**: typical residential plans have about 0.45 to 0.65 m of interior wall per m² of GFA.
- **Paint** = walls (both faces of partitions + inside face of exterior walls) + ceilings, minus tiled wet-area walls.
- **Roof** area is taken on the footprint (top floor); pitch adds 10-25%, already allowed in the roof unit rate.
- **Slab/foundation** is taken on the ground-floor footprint only.
- **Wet-area wall tile** = perimeter of bathroom/sauna/washroom × 2.1 m.

## Room type to finish mapping
- Bathroom, WC, shower, sauna, washroom, utility, laundry: tile floor plus wall tile.
- Kitchen: tile floor (standard) plus kitchen cabinets of about 4 m run (scale with kitchen area: 2.5 m for under 6 m², 4 m for 6-12 m², 6 m above 12 m²).
- Living room, bedroom, dining, hall, corridor, entry, walk-in closet: wood or laminate floor.
- Garage, storage, technical room, carport: sealed concrete.
- Balcony, terrace, outdoor, porch: decking. Exclude from GFA and from interior finishes.

## Cost structure and markups
Direct cost = Σ quantity × (material + labor) × (1 + waste). Then add:
- General conditions (site setup, supervision, permits allowance): about 8%.
- Overhead and profit: about 12%.
- Contingency for an early-stage design: 10-15%.
Finally multiply by a regional location factor. Typical US new residential construction lands around $1,500-$3,200 per m² (about $140-$300 per ft²) all-in, excluding land and design fees. Use this range as a sanity check: anything outside $900-$5,000 per m² needs a reason.

## Estimate classes and accuracy
Per AACE 18R-97, an estimate built from a schematic floor plan is a Class 4 estimate (expected accuracy −15 to −30% low, +20 to +50% high). An estimate from a bare sketch is Class 5. DiagramDigest reports a low/high range using these bands, and a confidence level from the scale method and the agreement between the detector and the VLM.
