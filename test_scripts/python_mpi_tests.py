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


def f1(x): return x ** 4
def f2(x): return math.sin(20.0 * x)
def f3(x): return math.exp(x)
def f4(x): return math.log(1.0 + x * x)
def f5(x): return math.exp(math.sin(x)) * math.cos(x)


tests = [(f1, 0.0, 1.0), (f2, 0.0, 1.0), (f3, 0.0, 1.0),
         (f4, 0.0, 1.0), (f5, 0.0, 1.0)]
methods = ("rectangles", "trapezoids", "simpson")

def integrate(test, method, n, comm):
    rank = comm.Get_rank()
    p = comm.Get_size()
    f, a, b = test
    count = n if method == "rectangles" else n - 1
    base, remainder = divmod(count, p)
    first = rank * base + min(rank, remainder)
    last = first + base + (1 if rank < remainder else 0)
    h = (b - a) / n

    comm.Barrier()
    start = MPI.Wtime()
    local_sum = 0.0
    for j in range(first, last):
        if method == "rectangles":
            x = a + (j + 0.5) * h
            weight = 1.0
        else:
            i = j + 1
            x = a + i * h
            weight = 2.0 if method == "simpson" and i % 2 == 0 else (4.0 if method == "simpson" else 1.0)
        local_sum += weight * f(x)

    total_sum = comm.reduce(local_sum, op=MPI.SUM, root=0)
    result = None
    if rank == 0:
        edge = f(a) + f(b)
        if method == "rectangles":
            result = h * total_sum
        elif method == "trapezoids":
            result = (h / 2.0) * (edge + 2.0 * total_sum)
        else:
            result = (h / 3.0) * (edge + total_sum)
    local_seconds = MPI.Wtime() - start
    seconds = comm.reduce(local_seconds, op=MPI.MAX, root=0)
    return result, seconds

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    p = comm.Get_size()
    try:
        if len(sys.argv) != 3:
            raise ValueError("Usage: python_mpi_tests.py N REPEAT")
        n = parse_positive(sys.argv[1], "n")
        repeat = parse_positive(sys.argv[2], "repeat")
        if n < 2 or n % 2:
            raise ValueError("N must be even for Simpson")
    except ValueError as exc:
        if rank == 0:
            print(exc, file=sys.stderr)
        comm.Abort(1)
        return

    for test_id, test in enumerate(tests, start=1):
        for method in methods:
            result, seconds = integrate(test, method, n, comm)
            if rank == 0:
                path = os.environ.get("TEST_CSV") or "python_mpi_tests_results.csv"
                new_file = not os.path.exists(path) or os.path.getsize(path) == 0
                with open(path, "a", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    if new_file:
                        writer.writerow(["test_id", "method", "n", "workers", "repeat", "result", "time_seconds"])
                    writer.writerow([test_id, method, n, p, repeat, format(result, ".17g"), format(seconds, ".9g")])
                print(f"Python MPI test={test_id} method={method} p={p} n={n} repeat={repeat} "
                      f"result={result:.17g} time={seconds:.9g} s")

if __name__ == "__main__":
    main()
