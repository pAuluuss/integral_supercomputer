#include <errno.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

typedef double (*Func)(double);
typedef struct { Func f; double a, b; } Test;
typedef enum { RECTANGLES, TRAPEZOIDS, SIMPSON } Method;

static double f1(double x) { return x * x * x * x; }
static double f2(double x) { return sin(20.0 * x); }
static double f3(double x) { return exp(x); }
static double f4(double x) { return log(1.0 + x * x); }
static double f5(double x) { return exp(sin(x)) * cos(x); }

static const Test tests[] = {
    {f1, 0.0, 1.0}, {f2, 0.0, 1.0}, {f3, 0.0, 1.0},
    {f4, 0.0, 1.0}, {f5, 0.0, 1.0}
};
static const char *method_names[] = {"rectangles", "trapezoids", "simpson"};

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

static void save_csv(int test_id, const char *method, long long n, int p,
                     int repeat, double result, double seconds) {
    const char *path = getenv("TEST_CSV");
    if (!path || !*path) path = "c_mpi_tests_results.csv";
    FILE *file = fopen(path, "a+");
    if (!file) { perror(path); MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }
    if (fseek(file, 0, SEEK_END) != 0) { perror("fseek"); fclose(file); MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }
    long pos = ftell(file);
    if (pos < 0) { perror("ftell"); fclose(file); MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }
    if (pos == 0) fprintf(file, "test_id,method,n,workers,repeat,result,time_seconds\n");
    fprintf(file, "%d,%s,%lld,%d,%d,%.17g,%.9g\n", test_id, method, n, p, repeat, result, seconds);
    if (fclose(file) != 0) { perror("fclose"); MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }
}

static void integrate(const Test *test, Method method, long long n, int rank, int p,
                      double *result, double *seconds) {
    long long count = (method == RECTANGLES) ? n : n - 1;
    long long base = count / p, remainder = count % p;
    long long first = (long long)rank * base + (rank < remainder ? rank : remainder);
    long long last = first + base + (rank < remainder);
    double h = (test->b - test->a) / (double)n;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    double local_sum = 0.0;
    for (long long j = first; j < last; ++j) {
        double x;
        double weight = 1.0;
        if (method == RECTANGLES) {
            x = test->a + ((double)j + 0.5) * h;
        } else {
            long long i = j + 1;
            x = test->a + (double)i * h;
            if (method == SIMPSON) weight = (i % 2 == 0) ? 2.0 : 4.0;
        }
        local_sum += weight * test->f(x);
    }
    double sum = 0.0;
    MPI_Reduce(&local_sum, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        double edge = test->f(test->a) + test->f(test->b);
        if (method == RECTANGLES) *result = h * sum;
        else if (method == TRAPEZOIDS) *result = (h / 2.0) * (edge + 2.0 * sum);
        else *result = (h / 3.0) * (edge + sum);
    }
    double local_seconds = MPI_Wtime() - start;
    MPI_Reduce(&local_seconds, seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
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
        if (rank == 0) fprintf(stderr, "N must be even for Simpson\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    for (int t = 0; t < 5; ++t) {
        for (int m = RECTANGLES; m <= SIMPSON; ++m) {
            double result = 0.0, seconds = 0.0;
            integrate(&tests[t], (Method)m, n, rank, p, &result, &seconds);
            if (rank == 0) {
                save_csv(t + 1, method_names[m], n, p, repeat, result, seconds);
                printf("C MPI test=%d method=%s p=%d n=%lld repeat=%d result=%.17g time=%.9g s\n",
                       t + 1, method_names[m], p, n, repeat, result, seconds);
            }
        }
    }
    MPI_Finalize();
    return EXIT_SUCCESS;
}
