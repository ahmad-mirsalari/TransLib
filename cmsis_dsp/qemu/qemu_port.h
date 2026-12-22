/* QEMU: with `-icount shift=5` one instruction = 32 ns, and SysTick runs at
 * 32 MHz, so SysTick ticks * 125 / 128 = executed instructions. */
#ifndef QEMU_PORT_H
#define QEMU_PORT_H
#include <stdint.h>
#define BENCH_UNIT "instructions"
extern volatile uint32_t qemu_wraps;
#define SYST_CSR (*(volatile uint32_t *)0xE000E010)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018)
static inline void bench_counter_init(void)
{
    SYST_RVR = 0xFFFFFFU; SYST_CVR = 0U; SYST_CSR = 7U;
}
static inline uint32_t bench_counter_start(void)
{
    SYST_CVR = 0U; qemu_wraps = 0U;
    __asm volatile("dsb\nisb" ::: "memory");
    return 0U;
}
static inline uint32_t bench_counter_elapsed(uint32_t start)
{
    (void)start;
    __asm volatile("dsb\nisb" ::: "memory");
    const uint32_t v = SYST_CVR;
    const uint64_t ticks = (uint64_t)qemu_wraps * 0x1000000U + ((0x1000000U - v) & 0xFFFFFFU);
    return (uint32_t)(ticks * 125U / 128U);
}
static inline void bench_port_energy_begin(void) {}
static inline void bench_port_delay_ms(uint32_t ms) { (void)ms; }
static inline void bench_port_energy_end(void) {}
#endif
