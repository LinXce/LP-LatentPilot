"""Canvas v1 capacities shared by the service, document readers and Agent schema."""

MAX_NODES = 1000
MAX_EDGES = 4000


def within_graph_limits(nodes, edges):
    return (isinstance(nodes, list) and len(nodes) <= MAX_NODES
            and isinstance(edges, list) and len(edges) <= MAX_EDGES)
