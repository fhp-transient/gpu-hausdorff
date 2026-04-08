#pragma once

#define BLOK_DIM 128
#define WARP_SIZE 32
#define STACK_SIZE 24
#define SHORT_STACK_SIZE 4
#define EPS 1.f
#define HD_ABS_TOL_SQ 1e-14f

constexpr float PARALLEL_COS_THRESHOLD = 0.999f;
constexpr float LAYER_TOLERANCE = 1e-4f;
constexpr float THIN_Q = 0.06f;
constexpr int BATCH_SIZE = 1;
