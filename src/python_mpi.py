import csv
import math
import os
import sys
from mpi4py import MPI

def parse_positive(value, name):
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"Invalid {name}: {value!r}")
    if number < 1:
        raise ValueError(f"{name} must be positive")
    return number

def f(x):
    return math.exp(math.sin(x)) * math.cos(x)

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    p = comm.Get_size()
    try:
        if len(sys.argv) != 3:
            raise ValueError("Usage: python_mpi.py N REPEAT")
        n = parse_positive(sys.argv[1], "n")
        repeat = parse_positive(sys.argv[2], "repeat")
        if n < 2 or n % 2:
            raise ValueError("Simpson requires even n >= 2")
    except ValueError as exc:
        if rank == 0:
            print(exc, file=sys.stderr)
        comm.Abort(1)
        return

    count = n - 1
    base, remainder = divmod(count, p)
    first = rank * base + min(rank, remainder)
    last = first + base + (1 if rank < remainder else 0)
    h = 1.0 / n

    comm.Barrier()
    start = MPI.Wtime()
    local_sum = 0.0
    for j in range(first, last):
        i = j + 1
        weight = 2.0 if i % 2 == 0 else 4.0
        local_sum += weight * f(i * h)
    total_sum = comm.reduce(local_sum, op=MPI.SUM, root=0)
    local_seconds = MPI.Wtime() - start
    seconds = comm.reduce(local_seconds, op=MPI.MAX, root=0)

    if rank == 0:
        result = (h / 3.0) * (f(0.0) + f(1.0) + total_sum)
        path = os.environ.get("BENCH_CSV") or "mpi_python_benchmark.csv"
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if new_file:
                writer.writerow(["implementation", "n", "workers", "repeat", "result", "time_seconds"])
            writer.writerow(["python_mpi", n, p, repeat, format(result, ".17g"), format(seconds, ".9g")])
        print(f"Python MPI: p={p} n={n} repeat={repeat} result={result:.17g} time={seconds:.9g} s")

if __name__ == "__main__":
    main()
