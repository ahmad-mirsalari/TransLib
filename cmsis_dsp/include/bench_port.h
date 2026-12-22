/*
 * Platform hooks. The default uses the Cortex-M55 DWT cycle counter.
 * The QEMU build (-DBENCH_QEMU) counts executed instructions instead: QEMU is
 * not cycle accurate, so those numbers must NOT be reported as performance.
 */
#ifndef BENCH_PORT_H
#define BENCH_PORT_H

#include <stdint.h>

#ifdef BENCH_QEMU
#include "qemu_port.h"
#else

#include "main.h" /* STM32 HAL + CMSIS-Core */

#define BENCH_UNIT "cycles"

static inline void bench_counter_init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}
static inline uint32_t bench_counter_start(void)
{
    __DSB();
    __ISB();
    __asm volatile("" ::: "memory");
    return DWT->CYCCNT;
}
static inline uint32_t bench_counter_elapsed(uint32_t start)
{
    __asm volatile("" ::: "memory");
    __DSB();
    __ISB();
    return DWT->CYCCNT - start;
}

/* Same PPK2 marker pin as the existing TransLib STM32N6 projects. */
static inline void bench_port_energy_begin(void)
{
    __DSB();
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_11, GPIO_PIN_SET);
}
static inline void bench_port_delay_ms(uint32_t ms) { HAL_Delay(ms); }
static inline void bench_port_energy_end(void)
{
    __DSB();
    HAL_GPIO_WritePin(GPIOE, GPIO_PIN_11, GPIO_PIN_RESET);
}
#endif
#endif /* BENCH_PORT_H */
