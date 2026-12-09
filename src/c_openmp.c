#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define N 100LL
#define MAX_THREADS 48
#define REPEATS 1
#define NUM_TESTS 5
#define NUM_METHODS 3

typedef double (*Func)(double);

typedef struct {
    Func f;
    double a, b;
} Test;

static double f1(double x) { return x*x*x*x; }
static double f2(double x) { return sin(20.0*x); }
static double f3(double x) { return exp(x); }
static double f4(double x) { return log(1.0 + x*x); }
static double f5(double x) { return exp(sin(x))*cos(x); }

static const Test tests[NUM_TESTS] = {
    {f1, 0.0, 1.0},
    {f2, 0.0, 1.0},
    {f3, 0.0, 1.0},
    {f4, 0.0, 1.0},
    {f5, 0.0, 1.0}
};

typedef enum {
    RECTANGLES,
    TRAPEZOIDS,
    SIMPSON
} Method;

static const char *method_names[NUM_METHODS] = {
    "rectangles",
    "trapezoids",
    "simpson"
};

static int integrate(const Test *test, Method method, long long n, int threads, double *result, double *seconds) {
    if (n <= 0 || threads < 1 || threads > MAX_THREADS || (method == SIMPSON && n % 2 != 0)) {
        return -1;
    }

    double h = (test->b - test->a) / (double)n;
    long long count = (method == RECTANGLES) ? n : n - 1;
    double sum = 0.0;
    double start = omp_get_wtime();

    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
    for (long long j = 0; j < count; ++j) {
        double x;
        double weight = 1.0;

        if (method == RECTANGLES) {
            x = test->a + ((double)j + 0.5) * h;
        } else {
            long long i = j + 1;
            x = test->a + (double)i * h;

            if (method == SIMPSON) {
                weight = (i % 2 == 0) ? 2.0 : 4.0;
            }
        }

        sum += weight * test->f(x);
    }

    if (method == RECTANGLES) {
        *result = h * sum;
    } else {
        double edge = test->f(test->a) + test->f(test->b);

        if (method == TRAPEZOIDS) {
            *result = (h / 2.0) * (edge + 2.0 * sum);
        } else {
            *result = (h / 3.0) * (edge + sum);
        }
    }

    *seconds = omp_get_wtime() - start;

    return 0;
}

static long long parse_number(const char *text, long long lower, long long upper) {
    char *end;
    errno = 0;
    long long value = strtoll(text, &end, 10);
    if (errno || end == text || *end != '\0' || value < lower || value > upper) {
        fprintf(stderr, "Некорректный аргумент: %s\n", text);
        exit(EXIT_FAILURE);
    }
    return value;
}

static int save_benchmark(const char *implementation, long long n, int p, int repeat, double result, double seconds) {
    const char *path = getenv("BENCH_CSV");
    if (!path || !*path) path = "openmp_benchmark.csv";
    FILE *file = fopen(path, "a+");
    if (!file) { perror("fopen"); return -1; }
    if (fseek(file, 0, SEEK_END) != 0) { perror("fseek"); fclose(file); return -1; }
    long size = ftell(file);
    if (size < 0) { perror("ftell"); fclose(file); return -1; }
    if (size == 0) fprintf(file, "implementation,n,workers,repeat,result,time_seconds\n");
    fprintf(file, "%s,%lld,%d,%d,%.17g,%.9g\n", implementation, n, p, repeat, result, seconds);
    if (fclose(file) != 0) { perror("fclose"); return -1; }
    return 0;
}

int main(int argc, char *argv[]) {
    if (argc != 2 && argc != 4) {
        fprintf(stderr, "Использование: %s P [N REPEAT]\n", argv[0]);
        fprintf(stderr, "Без N REPEAT — 5 интегралов и 3 метода, N=100.\n");
        fprintf(stderr, "С N REPEAT — пятый интеграл, метод Симпсона.\n");
        return 1;
    }
    int p = (int)parse_number(argv[1], 1, MAX_THREADS);
    omp_set_dynamic(0);
    if (argc == 4) {
        long long n = parse_number(argv[2], 2, LLONG_MAX - 1);
        int repeat = (int)parse_number(argv[3], 1, INT_MAX);
        if (n % 2 != 0) {
            fprintf(stderr, "Для Симпсона N должно быть чётным\n");
            return 1;
        }
        double result, seconds;
        if (integrate(&tests[4], SIMPSON, n, p, &result, &seconds) != 0) {
            fprintf(stderr, "Ошибка вычисления\n");
            return 1;
        }
        if (save_benchmark("c_openmp", n, p, repeat, result, seconds) != 0) return 1;
        printf("Benchmark: p=%d n=%lld repeat=%d result=%.17g time=%.9g s\n",
               p, n, repeat, result, seconds);
        return 0;
    }

    FILE *file = fopen("openmp_results.csv", "a+");
    if (!file) { perror("fopen"); return 1; }
    if (fseek(file, 0, SEEK_END) != 0) { perror("fseek"); fclose(file); return 1; }
    long size = ftell(file);
    if (size < 0) { perror("ftell"); fclose(file); return 1; }
    if (size == 0) fprintf(file, "test_id,method,n,threads,repeat,result,time_seconds\n");
    for (int t = 0; t < 5; ++t) {
        for (int m = RECTANGLES; m <= SIMPSON; ++m) {
            double result, seconds;
            if (integrate(&tests[t], (Method)m, N, p, &result, &seconds) != 0) {
                fprintf(stderr, "Ошибка вычисления\n"); fclose(file); return 1;
            }
            fprintf(file, "%d,%s,%lld,%d,1,%.17g,%.9g\n",
                    t+1, method_names[m], N, p, result, seconds);
            printf("Тест %d, %s, p=%d: %.17g\n", t+1, method_names[m], p, result);
        }
    }
    if (fclose(file) != 0) { perror("fclose"); return 1; }
    return 0;
}
