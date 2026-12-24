"""Vocabulary sizes and fixed dimensions shared by every module of TEAL."""

N_SG = 230        # space groups; index N_SG is the [MASK] token

N_WYCK = 27       # Wyckoff letters a..z, A; index N_WYCK is the [MASK] token

ELEM_FEAT_DIM = 4

LAT_FEAT_DIM = 7

PAD_DIST = 1.0e3  # length of the vector stored in empty neighbour slots (always > cut-off)
WYCK_LETTERS = 'abcdefghijklmnopqrstuvwxyzA'     # index 0..26, N_WYCK is [MASK]

__all__ = ["N_SG", "N_WYCK", "ELEM_FEAT_DIM", "LAT_FEAT_DIM", "PAD_DIST", "WYCK_LETTERS"]
