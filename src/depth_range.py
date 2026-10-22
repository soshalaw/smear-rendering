"""Valid depth range of synthetic renders [mm].

Single source for render_data.filter_depth (zeroes depth outside it) and the depth
videos (postprocess.h5_to_depth). Plain constants, no imports: it is
loaded both by Blender's bundled Python and by the smear_blender env.
"""

# Near limit kept from the Intel RealSense era (owner, 2026-10-15): a camera
# closer than this to the specimen loses its depth.
DEPTH_MIN_MM = 200
# Beyond this is background (lab wall/floor), not specimen.
DEPTH_MAX_MM = 4000
