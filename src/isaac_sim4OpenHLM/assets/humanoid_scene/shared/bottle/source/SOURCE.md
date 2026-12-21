# Bottled Water C01 Asset Source

- Asset: Bottled Water C01 (`sm_food_beverage_bottledWater_c01_01.usd`)
- Publisher/source: NVIDIA Isaac Sim asset library
- Isaac Sim asset version: 6.0
- Source: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/SimReady/Residential/Kitchen/Food/Beverages/Bottled_Water_C01
- Retrieved: 2026-08-10
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), reproduced in `LICENSE`

## Asset Scale

- Labeled capacity: 500 mL
- Approximate model dimensions: 0.0592 m diameter x 0.1667 m height
- Stage units: meters (`metersPerUnit = 1`)
- Up axis: Z

## Retained Runtime Files

- `sm_food_beverage_bottledWater_c01_01.usd`
- `Textures/t_bottledWater_white_c01_alb.png`
- `Textures/t_bottledWater_white_c01_nor.png`
- `Textures/t_bottledWater_white_c01_orm.png`
- `payloads/base.usda`
- `payloads/geometries.usd`
- `payloads/instances.usda`
- `payloads/materials.usda`
- `payloads/robot.usda`
- `payloads/Physics/physics.usda`

The geometry, material, texture, and physics composition layers are retained locally.
Thumbnails, web previews, metadata files, duplicate lowercase texture files, and unused
MuJoCo/PhysX export variants are omitted.

## ACELab Adaptation

- Corrected the root `Physics` variant selection from the nonexistent `physx` value to
  the published `physics` variant so the retained rigid-body layer loads by default.
