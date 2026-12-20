"""Curriculum levels: each level is harder than the previous one."""
from game import GenParams

LEVELS = [
    GenParams(w=5,  h=5,  n_spots=4,  n_colors=3, n_garages=0, hidden_prob=0.0,  big_prob=0.0,  queue_swaps=0),
    GenParams(w=6,  h=6,  n_spots=6,  n_colors=4, n_garages=0, hidden_prob=0.0,  big_prob=0.0,  queue_swaps=0),
    GenParams(w=6,  h=6,  n_spots=8,  n_colors=4, n_garages=0, hidden_prob=0.0,  big_prob=0.1,  queue_swaps=1),
    GenParams(w=7,  h=7,  n_spots=10, n_colors=5, n_garages=1, hidden_prob=0.1,  big_prob=0.2,  queue_swaps=2),
    GenParams(w=8,  h=8,  n_spots=14, n_colors=6, n_garages=2, hidden_prob=0.2,  big_prob=0.25, queue_swaps=3),
    GenParams(w=9,  h=9,  n_spots=18, n_colors=7, n_garages=3, hidden_prob=0.2,  big_prob=0.3,  queue_swaps=4),
    GenParams(w=10, h=10, n_spots=22, n_colors=8, n_garages=4, hidden_prob=0.25, big_prob=0.3,  queue_swaps=6),
]
