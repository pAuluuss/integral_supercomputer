#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 100LL
#define MAX_THREADS 48
#define REPEATS 1

typedef double (*Func)(double);

typedef struct {
    Func f;
    double a, b;
} Test;

double f1(double x) { return x*x*x*x; }
double f2(double x) { return sin(20.0*x); }
double f3(double x) { return exp(x); }
double f4(double x) { return log(1.0 + x*x); }
double f5(double x) { return exp(sin(x))*cos(x); }

static const Test tests[5] = {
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

static const char *method_names[] = {
    "rectangles",
    "trapezoids",
    "simpson"
};

typedef struct {
    Func f;
    double a;
    double h;

    long long first;
    long long last;

    Method method;
    double partial_sum;
} Worker;

static void *worker_main(void *arg) {
    Worker *w = (Worker *)arg;

    double sum = 0.0;

    for (long long j = w->first; j < w->last; ++j) {
        double x;
        double weight = 1.0;

        if (w->method == RECTANGLES) {
            x = w->a + ((double)j + 0.5) * w->h;
        } else {
            long long i = j + 1;
            x = w->a + (double)i * w->h;

            if (w->method == SIMPSON) {
                weight = (i % 2 == 0) ? 2.0 : 4.0;
            }
        }

        sum += weight * w->f(x);
    }

    w->partial_sum = sum;
    return NULL;
}

static double elapsed(
    struct timespec start,
    struct timespec finish
) {
    return (double)(finish.tv_sec - start.tv_sec) + 1e-9 * (double)(finish.tv_nsec - start.tv_nsec);
}

static int integrate(
    const Test *test,
    Method method,
    long long n,
    int p,
    double *result,
    double *seconds
) {
    if (n <= 0 || p < 1 || p > MAX_THREADS || (method == SIMPSON && n % 2 != 0)) {
        return -1;
    }

    pthread_t threads[MAX_THREADS];
    Worker workers[MAX_THREADS];
    long long count = (method == RECTANGLES) ? n : n - 1;
    long long base = count / p;
    long long remainder = count % p;
    double h = (test->b - test->a) / (double)n;

    for (int k = 0; k < p; ++k) {
        long long first = (long long)k * base + (k < remainder ? k : remainder);

        long long size = base + (k < remainder ? 1 : 0);

        workers[k] = (Worker){
            test->f,
            test->a,
            h,
            first,
            first + size,
            method,
            0.0
        };
    }

    struct timespec start, finish;

    clock_gettime(CLOCK_MONOTONIC, &start);

    int created = 0;

    for (int k = 0; k < p; ++k) {
        int rc = pthread_create(
            &threads[k],
            NULL,
            worker_main,
            &workers[k]
        );

        if (rc != 0) {
            fprintf(stderr, "pthread_create: %s\n", strerror(rc));

            for (int j = 0; j < created; ++j) {
                pthread_join(threads[j], NULL);
            }

            return -1;
        }

        created++;
    }

    for (int k = 0; k < created; ++k) {
        int rc = pthread_join(threads[k], NULL);

        if (rc != 0) {
            fprintf(stderr, "pthread_join: %s\n", strerror(rc));
            return -1;
        }
    }

    double sum = 0.0;

    for (int k = 0; k < p; ++k) {
        sum += workers[k].partial_sum;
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

    clock_gettime(CLOCK_MONOTONIC, &finish);
    *seconds = elapsed(start, finish);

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
    if (!path || !*path) path = "pthreads_benchmark.csv";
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
        if (save_benchmark("c_pthreads", n, p, repeat, result, seconds) != 0) return 1;
        printf("Benchmark: p=%d n=%lld repeat=%d result=%.17g time=%.9g s\n",
               p, n, repeat, result, seconds);
        return 0;
    }

    FILE *file = fopen("pthreads_results.csv", "a+");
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
