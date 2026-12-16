/*
 * Copyright (c) 2026      Joseph Antony.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 *
 * Exercises the transfer shapes a notified operation can take inside an RMA
 * component, and the ordering guarantee for each:
 *
 *   - contiguous put/get (one network operation)
 *   - non-contiguous put/get (several operations, one notification)
 *   - transfers larger than the btl put/get limit (split into several
 *     operations; run with e.g. --mca btl_ofi_put_limit 4096
 *     --mca btl_ofi_get_limit 4096 to force this)
 *   - back-to-back notifications without an intervening flush
 *   - notifications to one target from every other rank
 *   - MPI_Win_create and MPI_Win_create_dynamic windows
 *
 * Windows are created with MPI_Win_create rather than MPI_Win_allocate so
 * that on-node peers are reached through the network layer and not through
 * shared memory, which is what this test is about. Run with at least 2 ranks:
 *
 *     mpirun -np 4 --mca osc rdma --mca btl ofi,self ./notified_rma_paths
 *
 * Put: when the target sees the counter advance, every byte of the data must
 * already be in its window.
 *
 * Get: when the target sees the counter advance, the origin must already have
 * read the data, so the target may overwrite it. The target does exactly that
 * the moment the notification arrives, and the origin checks it still got the
 * old contents.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mpi.h>

#define STRIDE      3           /* vector stride for the non-contiguous cases */
#define TIMEOUT_SEC 60.0

/* elements in the large and non-contiguous cases (default 256 KB of int,
 * large enough to be split) and iterations per case. both can be lowered
 * from the command line for slow (software) providers:
 *     notified_rma_paths [nelem [iters]] */
static int big_nelem = 64 * 1024;
static int niters = 16;

static int rank, size;
static int failures = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "[%d] FAIL %s:%d: ", rank, __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                                   \
            fprintf(stderr, "\n");                                          \
            fflush(stderr);                                                 \
            failures++;                                                     \
        }                                                                   \
    } while (0)

static int wait_counter(MPI_Win win, int idx, MPI_Count expect, const char *what)
{
    double start = MPI_Wtime();
    MPI_Count value = 0;

    do {
        MPI_Win_get_notify_value(win, idx, &value);
        if (value >= expect) {
            CHECK(value == expect, "%s: counter %d overshot: %lld > %lld", what, idx,
                  (long long) value, (long long) expect);
            return 1;
        }
    } while (MPI_Wtime() - start < TIMEOUT_SEC);

    CHECK(0, "%s: timed out waiting for counter %d: %lld < %lld", what, idx, (long long) value,
          (long long) expect);
    return 0;
}

static int pattern(int owner, int iter, int i)
{
    return (owner + 1) * 1000003 + iter * 7919 + i;
}

/* put a window from left to right neighbour and check the data is complete
 * when the notification lands */
static void test_put(MPI_Win win, int *winbuf, const MPI_Aint *bases, MPI_Datatype origin_type,
                     int origin_count, MPI_Datatype target_type, int target_count, int nelem,
                     int stride, const char *what)
{
    int right = (rank + 1) % size, left = (rank + size - 1) % size;
    int *src = malloc((size_t) nelem * stride * sizeof(int));
    int ok;

    MPI_Win_reset_notify_value(win, 0, &(MPI_Count){0});
    MPI_Barrier(MPI_COMM_WORLD);

    for (int iter = 0; iter < niters; ++iter) {
        for (int i = 0; i < nelem * stride; ++i) {
            src[i] = pattern(rank, iter, i);
        }

        MPI_Put_notify(src, origin_count, origin_type, right, bases[right], target_count,
                       target_type, 0, win);
        /* the origin may not reuse src before the put completes locally */
        MPI_Win_flush_local(right, win);

        if (!wait_counter(win, 0, iter + 1, what)) {
            break;
        }

        ok = 1;
        for (int i = 0; ok && i < nelem; ++i) {
            if (winbuf[i * stride] != pattern(left, iter, i * stride)) {
                CHECK(0, "%s: iter %d element %d = %d, expected %d (data behind notification)",
                      what, iter, i * stride, winbuf[i * stride], pattern(left, iter, i * stride));
                ok = 0;
            }
        }

        /* everyone has checked this round before the next one overwrites it */
        MPI_Barrier(MPI_COMM_WORLD);
    }

    free(src);
}

/* get from the right neighbour; the neighbour overwrites its window as soon as
 * it is notified, so the origin must have finished reading by then */
static void test_get(MPI_Win win, int *winbuf, const MPI_Aint *bases, MPI_Datatype origin_type,
                     int origin_count, MPI_Datatype source_type, int source_count, int nelem,
                     int stride, const char *what)
{
    int right = (rank + 1) % size;
    int *dst = malloc((size_t) nelem * stride * sizeof(int));
    int ok;

    MPI_Win_reset_notify_value(win, 1, &(MPI_Count){0});

    for (int iter = 0; iter < niters; ++iter) {
        for (int i = 0; i < nelem * stride; ++i) {
            winbuf[i] = pattern(rank, iter, i);
            dst[i] = -1;
        }
        MPI_Win_sync(win);
        MPI_Barrier(MPI_COMM_WORLD);

        MPI_Get_notify(dst, origin_count, origin_type, right, bases[right], source_count,
                       source_type, 1, win);

        /* my left neighbour is reading me: once told it is done, clobber */
        if (wait_counter(win, 1, iter + 1, what)) {
            for (int i = 0; i < nelem * stride; ++i) {
                winbuf[i] = -2;
            }
            MPI_Win_sync(win);
        }

        MPI_Win_flush(right, win);

        ok = 1;
        for (int i = 0; ok && i < nelem; ++i) {
            if (dst[i * stride] != pattern(right, iter, i * stride)) {
                CHECK(0, "%s: iter %d element %d = %d, expected %d (notified before read done)",
                      what, iter, i * stride, dst[i * stride], pattern(right, iter, i * stride));
                ok = 0;
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    free(dst);
}

/* every rank but 0 sends rank 0 a burst of notified puts with no flush in
 * between; the counter must end at exactly the number sent */
static void test_fan_in(MPI_Win win, int *winbuf, const MPI_Aint *bases, MPI_Aint unit, const char *what)
{
    const int burst = 64;

    MPI_Win_reset_notify_value(win, 2, &(MPI_Count){0});
    MPI_Barrier(MPI_COMM_WORLD);

    if (0 != rank) {
        for (int i = 0; i < burst; ++i) {
            int value = pattern(rank, i, 0);
            MPI_Put_notify(&value, 1, MPI_INT, 0, bases[0] + rank * unit, 1, MPI_INT, 2, win);
            MPI_Win_flush_local(0, win);
        }
        MPI_Win_flush(0, win);
    } else {
        if (wait_counter(win, 2, (MPI_Count) burst * (size - 1), what)) {
            for (int r = 1; r < size; ++r) {
                CHECK(winbuf[r] == pattern(r, burst - 1, 0), "%s: slot %d = %d, expected %d",
                      what, r, winbuf[r], pattern(r, burst - 1, 0));
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
}

static void run_all(MPI_Win win, int *winbuf, const MPI_Aint *bases, MPI_Aint unit, const char *flavor)
{
    MPI_Datatype vec;
    char what[128];

    MPI_Type_vector(big_nelem, 1, STRIDE, MPI_INT, &vec);
    MPI_Type_commit(&vec);

    MPI_Win_lock_all(0, win);

    snprintf(what, sizeof(what), "%s put small contiguous", flavor);
    test_put(win, winbuf, bases, MPI_INT, 16, MPI_INT, 16, 16, 1, what);

    snprintf(what, sizeof(what), "%s put large contiguous", flavor);
    test_put(win, winbuf, bases, MPI_INT, big_nelem, MPI_INT, big_nelem, big_nelem, 1, what);

    snprintf(what, sizeof(what), "%s put non-contiguous", flavor);
    test_put(win, winbuf, bases, vec, 1, vec, 1, big_nelem, STRIDE, what);

    snprintf(what, sizeof(what), "%s get small contiguous", flavor);
    test_get(win, winbuf, bases, MPI_INT, 16, MPI_INT, 16, 16, 1, what);

    snprintf(what, sizeof(what), "%s get large contiguous", flavor);
    test_get(win, winbuf, bases, MPI_INT, big_nelem, MPI_INT, big_nelem, big_nelem, 1, what);

    snprintf(what, sizeof(what), "%s get non-contiguous", flavor);
    test_get(win, winbuf, bases, vec, 1, vec, 1, big_nelem, STRIDE, what);

    snprintf(what, sizeof(what), "%s fan-in", flavor);
    test_fan_in(win, winbuf, bases, unit, what);

    MPI_Win_unlock_all(win);

    MPI_Type_free(&vec);
}

int main(int argc, char *argv[])
{
    size_t winbytes;
    int *winbuf;
    MPI_Win win;
    int total;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc > 1) {
        big_nelem = atoi(argv[1]);
    }
    if (argc > 2) {
        niters = atoi(argv[2]);
    }

    if (size < 2) {
        if (0 == rank) {
            fprintf(stderr, "notified_rma_paths needs at least 2 ranks\n");
        }
        MPI_Finalize();
        return 77;
    }

    winbytes = (size_t) big_nelem * STRIDE * sizeof(int);
    winbuf = calloc(1, winbytes);

    /* MPI_Win_create: displacement unit sizeof(int), displacements from 0 */
    MPI_Aint *bases = calloc(size, sizeof(MPI_Aint));
    MPI_Win_create(winbuf, winbytes, sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    MPI_Win_set_num_notify(win, MPI_INFO_NULL, 3);
    run_all(win, winbuf, bases, 1, "create");
    MPI_Win_free(&win);

    /* MPI_Win_create_dynamic: displacement unit 1 byte, displacements are the
     * target's absolute addresses */
    MPI_Aint my_base;
    memset(winbuf, 0, winbytes);
    MPI_Win_create_dynamic(MPI_INFO_NULL, MPI_COMM_WORLD, &win);
    MPI_Win_attach(win, winbuf, winbytes);
    MPI_Get_address(winbuf, &my_base);
    MPI_Allgather(&my_base, 1, MPI_AINT, bases, 1, MPI_AINT, MPI_COMM_WORLD);
    MPI_Win_set_num_notify(win, MPI_INFO_NULL, 3);
    run_all(win, winbuf, bases, sizeof(int), "dynamic");
    MPI_Win_detach(win, winbuf);
    MPI_Win_free(&win);
    free(bases);

    free(winbuf);

    MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (0 == rank) {
        printf("notified_rma_paths: %s (%d failure(s))\n", total ? "FAILED" : "PASSED", total);
    }

    MPI_Finalize();
    return total ? 1 : 0;
}
