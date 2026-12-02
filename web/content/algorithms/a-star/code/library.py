"""networkx: A* on a grid graph with walls removed."""

import networkx as nx

G = nx.grid_2d_graph(10, 10)
for wall in [(3, y) for y in range(8)] + [(6, y) for y in range(2, 10)]:
    G.remove_node(wall)

manhattan = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
path = nx.astar_path(G, (0, 0), (9, 9), heuristic=manhattan)
print(f"A* path of {len(path) - 1} steps:", path[:5], "...")
assert len(path) - 1 == nx.shortest_path_length(G, (0, 0), (9, 9))
