MEMORY { ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 512K
         SRAM (rwx) : ORIGIN = 0x21000000, LENGTH = 4M }
ENTRY(_start)
SECTIONS
{
  .vectors : { KEEP(*(.vectors)) } > ITCM
  .text : { *(.text*) KEEP(*(.init)) KEEP(*(.fini)) *(.rodata*) } > SRAM
  .ARM.extab : { *(.ARM.extab*) } > SRAM
  .ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > SRAM
  .init_array : { __preinit_array_start = .; KEEP(*(.preinit_array*)) __preinit_array_end = .;
                  __init_array_start = .; KEEP(*(.init_array*)) __init_array_end = .;
                  __fini_array_start = .; KEEP(*(.fini_array*)) __fini_array_end = .; } > SRAM
  .data : { *(.data*) } > SRAM
  .bss (NOLOAD) : { . = ALIGN(8); __bss_start__ = .; *(.bss*) *(COMMON) . = ALIGN(8); __bss_end__ = .; } > SRAM
  end = .; __end__ = .;
  __stack_top = ORIGIN(SRAM) + LENGTH(SRAM);
  __stack = __stack_top;
}
