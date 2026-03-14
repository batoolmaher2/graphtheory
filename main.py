import math
import os
import re
from typing import List, Optional, Tuple, Dict, TextIO

INF = math.inf
TRACE_FILE_NAME = "execution_trace.txt"


class Graph:
    def __init__(self, num_vertices: int, adjacency_matrix: List[List[float]]):
        self.num_vertices = num_vertices
        self.adjacency_matrix = adjacency_matrix


class Logger:
    def __init__(self, filename: str):
        self.filename = filename
        self.file: Optional[TextIO] = None

    def open(self) -> None:
        self.file = open(self.filename, "w", encoding="utf-8")
        self.write_line("=== Floyd-Warshall Execution Trace ===")
        self.write_line("")

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None

    def write(self, text: str) -> None:
        print(text, end="")
        if self.file is not None:
            self.file.write(text)

    def write_line(self, text: str = "") -> None:
        print(text)
        if self.file is not None:
            self.file.write(text + "\n")


LOGGER = Logger(TRACE_FILE_NAME)


def discover_graph_files() -> Dict[int, str]:
    """
    Automatically discovers graph files in the current directory.

    Supported file names:
      - 1.txt
      - graph1.txt
      - graph_1.txt
      - graph-1.txt
    """
    patterns = [
        re.compile(r"^(\d+)\.txt$"),
        re.compile(r"^graph[_-]?(\d+)\.txt$", re.IGNORECASE),
    ]

    graph_files: Dict[int, str] = {}

    for filename in os.listdir("."):
        for pattern in patterns:
            match = pattern.match(filename)
            if match:
                graph_id = int(match.group(1))
                graph_files[graph_id] = filename
                break

    return dict(sorted(graph_files.items()))


def load_graph_from_file(filename: str) -> Graph:
    """
    File format used:
      Line 1: number of vertices
      Line 2: number of arcs
      Next lines: start_vertex end_vertex weight
    """
    with open(filename, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    if len(lines) < 2:
        raise ValueError(f"File '{filename}' is invalid: not enough lines.")

    try:
        num_vertices = int(lines[0])
        num_arcs = int(lines[1])
    except ValueError as exc:
        raise ValueError(f"File '{filename}' has an invalid header.") from exc

    if num_vertices < 0:
        raise ValueError("Number of vertices cannot be negative.")
    if num_arcs < 0:
        raise ValueError("Number of arcs cannot be negative.")

    adjacency_matrix = [[INF] * num_vertices for _ in range(num_vertices)]

    for i in range(num_vertices):
        adjacency_matrix[i][i] = 0

    if len(lines[2:]) != num_arcs:
        raise ValueError(
            f"File '{filename}' says there are {num_arcs} arcs, "
            f"but {len(lines[2:])} arc lines were found."
        )

    for line_index, line in enumerate(lines[2:], start=3):
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(
                f"Invalid arc format on line {line_index} in '{filename}'. "
                f"Expected: start end weight"
            )

        try:
            start, end, weight = map(int, parts)
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer values on line {line_index} in '{filename}'."
            ) from exc

        if not (0 <= start < num_vertices) or not (0 <= end < num_vertices):
            raise ValueError(
                f"Invalid vertex on line {line_index}: vertices must be between "
                f"0 and {num_vertices - 1}."
            )

        if adjacency_matrix[start][end] != INF and start != end:
            raise ValueError(
                f"Duplicate arc ({start}, {end}) found on line {line_index}."
            )

        adjacency_matrix[start][end] = weight

    return Graph(num_vertices, adjacency_matrix)


def format_cell(value, width: int = 7) -> str:
    if value is None:
        return f"{'∅':>{width}}"
    if value == INF:
        return f"{'∞':>{width}}"
    return f"{str(value):>{width}}"


def matrix_to_string(matrix: List[List[float]], title: str) -> str:
    n = len(matrix)
    width = 7

    lines = ["", title, "-" * (width * (n + 1))]
    header = " " * width + "".join(f"{j:>{width}}" for j in range(n))
    lines.append(header)

    for i in range(n):
        row = f"{i:>{width}}"
        for j in range(n):
            value = matrix[i][j]
            if value == INF:
                row += format_cell(INF, width)
            elif isinstance(value, float) and value.is_integer():
                row += format_cell(int(value), width)
            else:
                row += format_cell(value, width)
        lines.append(row)

    return "\n".join(lines)


def path_matrix_to_string(matrix: List[List[Optional[int]]], title: str) -> str:
    n = len(matrix)
    width = 7

    lines = ["", title, "-" * (width * (n + 1))]
    header = " " * width + "".join(f"{j:>{width}}" for j in range(n))
    lines.append(header)

    for i in range(n):
        row = f"{i:>{width}}"
        for j in range(n):
            row += format_cell(matrix[i][j], width)
        lines.append(row)

    return "\n".join(lines)


def print_value_matrix(matrix: List[List[float]], title: str) -> None:
    LOGGER.write_line(matrix_to_string(matrix, title))


def print_path_matrix(matrix: List[List[Optional[int]]], title: str) -> None:
    LOGGER.write_line(path_matrix_to_string(matrix, title))


def initialize_path_matrix(adjacency_matrix: List[List[float]]) -> List[List[Optional[int]]]:
    """
    P[i][j] stores the next vertex to take after i when going to j.
    """
    n = len(adjacency_matrix)
    path_matrix = [[None] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if adjacency_matrix[i][j] != INF:
                path_matrix[i][j] = j

    return path_matrix


def floyd_warshall(
    adjacency_matrix: List[List[float]]
) -> Tuple[List[List[float]], List[List[Optional[int]]]]:
    """
    Returns:
      L = final shortest path values matrix
      P = path reconstruction matrix
    """
    n = len(adjacency_matrix)
    L = [row[:] for row in adjacency_matrix]
    P = initialize_path_matrix(adjacency_matrix)

    print_value_matrix(L, "Initial L matrix")
    print_path_matrix(P, "Initial P matrix")

    for k in range(n):
        for i in range(n):
            for j in range(n):
                if L[i][k] != INF and L[k][j] != INF:
                    candidate = L[i][k] + L[k][j]
                    if candidate < L[i][j]:
                        L[i][j] = candidate
                        P[i][j] = P[i][k]

        print_value_matrix(L, f"L matrix after allowing vertex {k} as intermediate")
        print_path_matrix(P, f"P matrix after allowing vertex {k} as intermediate")

    return L, P


def has_absorbing_circuit(L: List[List[float]]) -> bool:
    """
    In Floyd-Warshall, a negative value on the diagonal means a negative cycle exists.
    """
    for i in range(len(L)):
        if L[i][i] < 0:
            return True
    return False


def reconstruct_path(
    start: int, end: int, P: List[List[Optional[int]]]
) -> Optional[List[int]]:
    if P[start][end] is None:
        return None

    path = [start]
    current = start
    max_steps = len(P) * len(P) + 1

    for _ in range(max_steps):
        if current == end:
            return path
        current = P[current][end]
        if current is None:
            return None
        path.append(current)

    return None


def ask_vertex(prompt: str, n: int) -> int:
    while True:
        value = input(prompt).strip()
        try:
            v = int(value)
            if 0 <= v < n:
                return v
            print(f"Please enter an integer between 0 and {n - 1}.")
        except ValueError:
            print("Invalid input. Please enter an integer.")


def show_main_menu() -> None:
    print("\n========== Floyd-Warshall Graph Analyzer ==========")
    print("1. Analyze a graph")
    print("2. Exit")


def choose_graph(graph_files: Dict[int, str]) -> Optional[Tuple[int, str]]:
    print("\nAvailable graphs:")
    for graph_id, filename in graph_files.items():
        print(f"  {graph_id} -> {filename}")

    while True:
        choice = input("\nEnter graph number (or 'b' to go back): ").strip().lower()

        if choice == "b":
            return None

        try:
            graph_id = int(choice)
        except ValueError:
            print("Please enter a valid graph number or 'b'.")
            continue

        if graph_id not in graph_files:
            print("That graph number is not available.")
            continue

        return graph_id, graph_files[graph_id]


def display_path_interactively(
    graph: Graph,
    L: List[List[float]],
    P: List[List[Optional[int]]]
) -> None:
    while True:
        answer = input("\nWould you like to display a minimum-value path? (y/n): ").strip().lower()

        if answer not in {"y", "n"}:
            print("Please answer with 'y' or 'n'.")
            continue

        if answer == "n":
            break

        start = ask_vertex("Starting vertex: ", graph.num_vertices)
        end = ask_vertex("Ending vertex: ", graph.num_vertices)

        path = reconstruct_path(start, end, P)

        if path is None or L[start][end] == INF:
            message = f"No path exists from {start} to {end}."
            LOGGER.write_line("")
            LOGGER.write_line(message)
            continue

        cost = L[start][end]
        if isinstance(cost, float) and cost.is_integer():
            cost = int(cost)

        path_str = " -> ".join(map(str, path))

        LOGGER.write_line("")
        LOGGER.write_line(f"Shortest path from {start} to {end}:")
        LOGGER.write_line(path_str)
        LOGGER.write_line(f"Total cost = {cost}")


def run_graph(graph_id: int, filename: str) -> None:
    LOGGER.write_line("")
    LOGGER.write_line(f"==================================================")
    LOGGER.write_line(f"Analyzing graph {graph_id} from file: {filename}")
    LOGGER.write_line(f"==================================================")

    graph = load_graph_from_file(filename)

    print_value_matrix(graph.adjacency_matrix, "Adjacency / value matrix of the graph")

    LOGGER.write_line("")
    LOGGER.write_line("Running Floyd-Warshall algorithm...")
    L, P = floyd_warshall(graph.adjacency_matrix)

    if has_absorbing_circuit(L):
        LOGGER.write_line("")
        LOGGER.write_line("WARNING: The graph contains at least one absorbing circuit (negative cycle).")
        LOGGER.write_line("This means some path values can decrease indefinitely.")
        LOGGER.write_line("Therefore, shortest paths are not well-defined for all pairs of vertices.")
        return

    LOGGER.write_line("")
    LOGGER.write_line("SUCCESS: No absorbing circuit detected.")
    LOGGER.write_line("A shortest path is well-defined for every reachable pair of vertices.")

    print_value_matrix(L, "Final shortest-path value matrix")
    print_path_matrix(P, "Final P matrix")

    display_path_interactively(graph, L, P)


def main() -> None:
    LOGGER.open()

    try:
        while True:
            graph_files = discover_graph_files()

            if not graph_files:
                print("\nNo graph files were found in the current directory.")
                print("Use file names like: 1.txt, graph1.txt, graph_2.txt, graph-3.txt")
                LOGGER.write_line("")
                LOGGER.write_line("No graph files were found in the current directory.")
                break

            show_main_menu()
            choice = input("Select an option: ").strip()

            if choice == "1":
                selected = choose_graph(graph_files)
                if selected is None:
                    continue

                graph_id, filename = selected

                try:
                    run_graph(graph_id, filename)
                except Exception as exc:
                    error_message = f"Error while processing graph {graph_id}: {exc}"
                    print(f"\n{error_message}")
                    LOGGER.write_line("")
                    LOGGER.write_line(error_message)

            elif choice == "2":
                print("Goodbye.")
                LOGGER.write_line("")
                LOGGER.write_line("Program ended by user.")
                break

            else:
                print("Invalid option. Please choose 1 or 2.")

    finally:
        LOGGER.close()


if __name__ == "__main__":
    main()
