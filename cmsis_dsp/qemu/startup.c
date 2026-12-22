/* Minimal Cortex-M55 startup for QEMU mps3-an547 (functional tests only). */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include "bench.h"

extern uint32_t __stack_top;
volatile uint32_t qemu_wraps;
extern int _start(void);

static void fault(void) { printf("FAULT CFSR=%08lx\n", (unsigned long)*(volatile uint32_t *)0xE000ED28); exit(2); }
static void systick(void) { qemu_wraps++; }
static void reset(void)
{
    *(volatile uint32_t *)0xE000ED88 |= 0xFU << 20; /* CPACR: FPU + MVE */
    __asm volatile("dsb\nisb");
    _start();
    for (;;) {}
}
__attribute__((section(".vectors"), used)) static void *const vectors[16] = {
    &__stack_top, reset, fault, fault, fault, fault, fault, fault,
    0, 0, 0, fault, fault, 0, fault, systick};

int main(void) { cmsis_bench_run_all(); return 0; }

void *_sbrk(int increment)
{
    static char heap[16384] __attribute__((aligned(8)));
    static int used;
    if (used + increment > (int)sizeof(heap)) return (void *)-1;
    void *p = &heap[used];
    used += increment;
    return p;
}
