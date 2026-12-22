# ---------------------------------------------------------------------------
# NUCLEO-N657X0-Q targets. The only dependency besides the ST tools is the
# STM32CubeN6 package, which also provides CMSIS-DSP.
# ---------------------------------------------------------------------------
CUBE ?= $(firstword $(wildcard $(HOME)/STM32Cube/Repository/STM32Cube_FW_N6_V*))
BOARD_DSP ?= $(CUBE)/Drivers/CMSIS/DSP
PORT   ?=
PYTHON ?= python3
REPS   ?= 10000
# STM32CubeProgrammer older than 2.21 does not know -align: use SIGN_FLAGS=
SIGN_FLAGS ?= -align
KERNELS := MATMUL CONV FIR KMEANS SVM_LINEAR SVM_RBF DWT FFT
# One firmware per kernel: all of them together do not fit in the 256 KB of RAM.
KERNEL ?= $(KERNELS)
BAD := $(filter-out $(KERNELS),$(KERNEL))

BB   := build_board
HAL  := $(CUBE)/Drivers/STM32N6xx_HAL_Driver
BSP  := $(CUBE)/Drivers/BSP/STM32N6xx_Nucleo
BCFLAGS := $(CPU) -mcmse -std=gnu11 -O3 -ffunction-sections -fdata-sections -w \
  -DSTM32N657xx -DUSE_HAL_DRIVER -Iinclude -Iboard/st -I$(HAL)/Inc -I$(BSP) \
  -I$(CUBE)/Drivers/CMSIS/Device/ST/STM32N6xx/Include -I$(CUBE)/Drivers/CMSIS/Include \
  -I$(BOARD_DSP)/Include -I$(BOARD_DSP)/PrivateInclude
NOVEC := -fno-tree-vectorize -fno-tree-loop-vectorize -fno-tree-slp-vectorize

BLIBSRC := $(foreach g,$(GROUPS_),$(wildcard $(BOARD_DSP)/Source/$(g)/arm_*_f32.c $(BOARD_DSP)/Source/$(g)/arm_*_f16.c)) \
           $(wildcard $(BOARD_DSP)/Source/CommonTables/arm_*.c $(BOARD_DSP)/Source/TransformFunctions/arm_bitreversal*.c)
BLIBOBJ := $(addprefix $(BB)/dsp/,$(notdir $(patsubst %.c,%.o,$(sort $(BLIBSRC)))))
HALSRC  := $(addprefix $(HAL)/Src/stm32n6xx_,hal.c hal_cortex.c hal_dma.c hal_dma_ex.c hal_exti.c hal_gpio.c \
             hal_pwr.c hal_pwr_ex.c hal_rcc.c hal_rcc_ex.c hal_uart.c hal_uart_ex.c) $(BSP)/stm32n6xx_nucleo.c
STSRC   := $(wildcard board/st/*.c)
STOBJ   := $(addprefix $(BB)/st/,$(notdir $(HALSRC:.c=.o) $(STSRC:.c=.o)) startup.o)
CASEOBJ := $(patsubst src/%.c,$(BB)/case/%.o,$(filter-out src/bench_main.c,$(wildcard src/*.c)))
BHDR    := $(wildcard src/*.inc include/*.h board/st/*.h) $(wildcard translib_ref/*/*)
LDSCRIPT := board/st/STM32N657X0HXQ_AXISRAM2_fsbl.ld
BELF    := $(foreach k,$(KERNEL),$(BB)/$(k).elf)

board-build: board-check $(BELF)

board-check:
	@test -f "$(HAL)/Src/stm32n6xx_hal.c" || { echo "STM32CubeN6 not found. Use CUBE=/path/to/STM32Cube_FW_N6_V1.4.0"; exit 1; }
	@test -n "$(BLIBSRC)" || { echo "CMSIS-DSP sources not found in $(BOARD_DSP). Use BOARD_DSP=/path/to/CMSIS-DSP"; exit 1; }
	@test -z "$(BAD)" || { echo "Unknown KERNEL: $(BAD). Choose from: $(KERNELS)"; exit 1; }

# Build, load into RAM through ST-LINK, capture the UART, save one CSV
board: board-build
	$(PYTHON) board/run_board.py $(if $(PORT),--port $(PORT)) --csv results/stm32n6.csv $(BELF)

# make board-energy KERNEL=MATMUL VARIANT="CMSIS-DSP FP16" REPS=10000
board-energy: board-check
	@test "$(words $(KERNEL))" = 1 -a -n "$(VARIANT)" || { echo 'Use: make board-energy KERNEL=MATMUL VARIANT="CMSIS-DSP FP16" [REPS=10000]'; exit 1; }
	@rm -f $(BB)/energy.elf $(BB)/main_energy.o
	$(MAKE) --no-print-directory $(BB)/energy.elf
	$(PYTHON) board/run_board.py $(if $(PORT),--port $(PORT)) --timeout 3600 $(BB)/energy.elf

# Stand-alone boot from the external flash (writes to the flash, BOOT1 in position 2-3)
board-flash: board-build
	@test "$(words $(KERNEL))" = 1 || { echo "Use: make board-flash KERNEL=MATMUL"; exit 1; }
	arm-none-eabi-objcopy -O binary $(BELF) $(BB)/$(KERNEL).bin
	$(PYTHON) board/run_board.py --flash $(BB)/$(KERNEL).bin --sign-flags="$(SIGN_FLAGS)"

only = $(foreach k,$(KERNELS),-DBENCH_$(k)=$(if $(filter $(k),$(1)),1,0))
EK = $(subst SVM_LINEAR,SVM-linear,$(subst SVM_RBF,SVM-RBF,$(KERNEL)))

$(BB)/%.elf: $(BB)/bench_main_%.o $(BB)/main.o $(CASEOBJ) $(STOBJ) $(BB)/libdsp.a $(LDSCRIPT)
	$(BLINK)
$(BB)/energy.elf: $(BB)/bench_main_$(firstword $(KERNEL)).o $(BB)/main_energy.o $(CASEOBJ) $(STOBJ) $(BB)/libdsp.a $(LDSCRIPT)
	$(BLINK)
define BLINK
$(CC) $(CPU) -mcmse $(filter %.o,$^) $(BB)/libdsp.a --specs=nano.specs -u _printf_float -T $(LDSCRIPT) \
  -Wl,--gc-sections -Wl,--no-warn-rwx-segments -Wl,-Map=$(basename $@).map -lm -o $@
@arm-none-eabi-size $@
@$(dir $(CC))arm-none-eabi-objdump -d $@ > $(basename $@)_$(if $(findstring +nomve,$(CPU)),scalar,vec).s
endef

# Rebuild the benchmark files when EXTRA changes
$(BB)/extra.txt: FORCE | $(BB)/dsp
	@echo '$(EXTRA)' | cmp -s - $@ || echo '$(EXTRA)' > $@
FORCE:

$(BB)/bench_main_%.o: src/bench_main.c $(BHDR) $(BB)/extra.txt | $(BB)/dsp
	$(CC) $(BCFLAGS) $(EXTRA) $(call only,$*) -c $< -o $@
$(BB)/main.o: board/main.c $(BHDR) | $(BB)/dsp
	$(CC) $(BCFLAGS) -c $< -o $@
$(BB)/main_energy.o: board/main.c | $(BB)/dsp
	$(CC) $(BCFLAGS) -DBENCH_ENERGY_KERNEL='"$(EK)"' -DBENCH_ENERGY_VARIANT='"$(VARIANT)"' -DBENCH_ENERGY_REPS=$(REPS)U -c $< -o $@
$(BB)/case/%.o: src/%.c $(BHDR) $(BB)/extra.txt | $(BB)/dsp
	$(CC) $(BCFLAGS) $(NOVEC) $(EXTRA) -c $< -o $@
$(BB)/st/startup.o: board/st/startup_stm32n657x0hxq_fsbl.s | $(BB)/dsp
	$(CC) $(CPU) -x assembler-with-cpp -c $< -o $@
$(BB)/st/%.o: $(HAL)/Src/%.c | $(BB)/dsp
	@$(CC) $(BCFLAGS) -c $< -o $@
$(BB)/st/%.o: $(BSP)/%.c | $(BB)/dsp
	@$(CC) $(BCFLAGS) -c $< -o $@
$(BB)/st/%.o: board/st/%.c | $(BB)/dsp
	@$(CC) $(BCFLAGS) -c $< -o $@
$(BB)/libdsp.a: $(BLIBOBJ)
	@rm -f $@; arm-none-eabi-ar rcs $@ $^
define DSP_RULE
$(BB)/dsp/%.o: $(BOARD_DSP)/Source/$(1)/%.c | $(BB)/dsp
	@$$(CC) $$(BCFLAGS) -ffast-math -flax-vector-conversions -DARM_MATH_LOOPUNROLL -c $$< -o $$@
endef
$(foreach g,$(GROUPS_),$(eval $(call DSP_RULE,$(g))))
$(BB)/dsp:
	mkdir -p $(BB)/dsp $(BB)/st $(BB)/case

board-clean:
	rm -rf $(BB)

help:
	@echo "make run                      emulator check (QEMU, instructions only)"
	@echo "make board                    measure all kernels on the board -> results/stm32n6.csv"
	@echo "make board KERNEL=MATMUL      one kernel (or several, in quotes)"
	@echo "make board-build              build the firmware only"
	@echo 'make board-energy KERNEL=MATMUL VARIANT="CMSIS-DSP FP16" REPS=10000'
	@echo "make board-flash KERNEL=FIR   sign and write to the external flash"
	@echo "Options: CUBE=<STM32Cube_FW_N6 folder>  PORT=/dev/ttyACM0  EXTRA=-DTL_CONV_PER_PIXEL"
	@echo "Kernels: $(KERNELS)"

.PHONY: board board-build board-check board-energy board-flash board-clean help FORCE
.DEFAULT_GOAL := help
.SECONDARY:
