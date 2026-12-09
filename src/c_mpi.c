#include <errno.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static long long parse_ll(const char *s, long long min, long long max, const char *name) {
    char *end;
    errno = 0;
    long long value = strtoll(s, &end, 10);
    if (errno || end == s || *end != '\0' || value < min || value > max) {
        fprintf(stderr, "Invalid %s: %s\n", name, s);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        exit(EXIT_FAILURE);
    }
    return value;
}

static double f(double x) { return exp(sin(x)) * cos(x); }

static void save_csv(long long n, int p, int repeat, double result, double seconds) {
    const char *path = getenv("BENCH_CSV");
    if (!path || !*path) path = "mpi_benchmark.csv";
    FILE *file = fopen(path, "a+");
    if (!file) { perror(path); exit(EXIT_FAILURE); }
    if (fseek(file, 0, SEEK_END) != 0) { perror("fseek"); fclose(file); exit(EXIT_FAILURE); }
    long pos = ftell(file);
    if (pos < 0) { perror("ftell"); fclose(file); exit(EXIT_FAILURE); }
    if (pos == 0) fprintf(file, "implementation,n,workers,repeat,result,time_seconds\n");
    fprintf(file, "c_mpi,%lld,%d,%d,%.17g,%.9g\n", n, p, repeat, result, seconds);
    if (fclose(file) != 0) { perror("fclose"); exit(EXIT_FAILURE); }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (argc != 3) {
        if (rank == 0) fprintf(stderr, "Usage: mpirun -np P %s N REPEAT\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    long long n = parse_ll(argv[1], 2, LLONG_MAX - 1, "n");
    int repeat = (int)parse_ll(argv[2], 1, INT_MAX, "repeat");
    if (n % 2 != 0) {
        if (rank == 0) fprintf(stderr, "Simpson requires even n\n");
        MPI_Finalize(); return EXIT_FAILURE;
    }

    long long count = n - 1;
    long long base = count / p, remainder = count % p;
    long long first = (long long)rank * base + ((long long)rank < remainder ? rank : remainder);
    long long last = first + base + ((long long)rank < remainder);
    double h = 1.0 / (double)n;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    double local_sum = 0.0;
    for (long long j = first; j < last; ++j) {
        long long i = j + 1;
        double weight = (i % 2 == 0) ? 2.0 : 4.0;
        local_sum += weight * f((double)i * h);
    }
    double sum = 0.0;
    MPI_Reduce(&local_sum, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double local_seconds = MPI_Wtime() - start;
    double seconds = 0.0;
    MPI_Reduce(&local_seconds, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double result = (h / 3.0) * (f(0.0) + f(1.0) + sum);
        save_csv(n, p, repeat, result, seconds);
        printf("C MPI: p=%d n=%lld repeat=%d result=%.17g time=%.9g s\n", p, n, repeat, result, seconds);
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
