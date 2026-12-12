from train_eorssd_dense_fusion import resize

from train_prompt_aware_gate_adapter import GRID

from train_prompt_aware_gate_adapter import box_geometry

DETAIL_GRID = (192, 192)

def detail_inputs(shallow, deep, gate, prompted, dense, record, shape):
    return (resize(shallow, DETAIL_GRID), resize(shallow, GRID), resize(deep, GRID),
            gate, prompted, dense, box_geometry(record, shape))
