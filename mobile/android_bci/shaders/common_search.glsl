#ifndef BCI_SEARCH
#define BCI_SEARCH
#include "common_quant.glsl"
layout(binding=7,std430) buffer SearchControl { uint control[]; };

// The first 32 words have identical offsets in the live and endpoint
// pipelines. Penalties, 16 terminal metadata words and 16 live scores
// precede the indirect grids.
// Called by one invocation only, after every input for this step was read.
void haltSearch(uint state,uint gridBase) {
    control[0]=state;
    for(uint j=0;j<3*control[28];++j) control[gridBase+j]=0;
}

#endif
