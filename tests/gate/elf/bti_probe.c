/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2025–2026 Wojciech Czaplejewicz
 */
/* bti_probe.c -- is BTI enforced? The negative control of the gate's BTI enforcement runs (stage S7).
 *
 * Linked with bti_nolp.S (a function without a landing pad, in an object marked BTI) and built with
 * -mbranch-protection=standard, so the program is marked BTI. It first calls withlp() (a C function, which has a
 * landing pad) through a volatile function pointer (BLR), then nolp() the same way. Where BTI is enforced the second
 * call raises SIGILL; the program catches it itself, prints "SIGNAL 4 ... BTI enforced" with si_code and the
 * faulting address, and exits 77. Exit 0: nolp ran, BTI is not enforced. Exit 1: nolp returned a wrong value.
 */
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int nolp(void);

__attribute__((noinline)) int withlp(void) { return 7; }

static void on_ill(int sig, siginfo_t *si, void *ctx)
{
    char b[200];
    (void) ctx;
    int n = snprintf(b, sizeof b, "SIGNAL %d si_code=%d si_addr=%p nolp=%p -> BTI enforced (exit 77)\n", sig, si->si_code,
                     si->si_addr, (void *) nolp);
    if (n > 0) (void) write(1, b, (size_t) n);
    _exit(77);
}

int main(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_ill;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, NULL);
    int (*volatile f)(void) = withlp;
    printf("withlp via BLR (landing pad) -> %d\n", f());
    printf("nolp at %p\n", (void *) nolp);
    fflush(stdout);
    f = nolp;
    int r = f();
    printf("nolp via BLR (no landing pad) -> %d: no BTI fault\n", r);
    return r == 42 ? 0 : 1;
}
