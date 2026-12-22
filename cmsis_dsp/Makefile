# make run    functional check on QEMU (Cortex-M55 emulator, no board)
# make board  measurements on the NUCLEO-N657X0-Q; `make help` lists all targets
CMSIS_DSP  ?= ../../../CMSIS-DSP
CMSIS_CORE ?= ../../../CMSIS_6/CMSIS/Core
CC   := /home/ahmad/./st/stm32cubeide_2.2.0_2/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.linux64_1.0.100.202602081740/tools/bin/arm-none-eabi-gcc
CPU  := -mcpu=cortex-m55 -mthumb -mfloat-abi=hard -mfp16-format=ieee 
INC  := -Iinclude -Iqemu -I$(CMSIS_DSP)/Include -I$(CMSIS_DSP)/PrivateInclude -I$(CMSIS_CORE)/Include
COMMON := $(CPU) $(INC) -std=gnu11 -ffunction-sections -fdata-sections -DBENCH_QEMU -DBENCH_RUNS=1 $(EXTRA)
# TransLib: same flags as the STM32CubeIDE projects. Library: flags recommended by CMSIS-DSP.
CFLAGS_BENCH := $(COMMON) -O3 -fno-tree-vectorize -fno-tree-loop-vectorize -fno-tree-slp-vectorize -w
CFLAGS_LIB   := $(COMMON) -O3 -ffast-math -flax-vector-conversions  -w
GROUPS_ := BasicMathFunctions CommonTables ComplexMathFunctions DistanceFunctions FastMathFunctions \
           FilteringFunctions MatrixFunctions StatisticsFunctions SupportFunctions SVMFunctions TransformFunctions
LIBSRC := $(foreach g,$(GROUPS_),$(wildcard $(CMSIS_DSP)/Source/$(g)/arm_*_f32.c $(CMSIS_DSP)/Source/$(g)/arm_*_f16.c)) \
          $(wildcard $(CMSIS_DSP)/Source/CommonTables/*.c) \
          $(wildcard $(CMSIS_DSP)/Source/TransformFunctions/arm_bitreversal*.c)
LIBSRC := $(filter-out %CommonTables.c %CommonTablesF16.c,$(sort $(LIBSRC)))
B := build
LIBOBJ := $(addprefix $(B)/lib/,$(notdir $(LIBSRC:.c=.o)))
OBJ := $(patsubst src/%.c,$(B)/%.o,$(wildcard src/*.c)) $(B)/startup.o
VPATH := $(sort $(dir $(LIBSRC)))

run: $(B)/bench.elf
	qemu-system-arm -M mps3-an547 -nographic -monitor none -serial none -icount shift=5 \
	  -semihosting-config enable=on,target=native -kernel $<
$(B)/bench.elf: $(OBJ) $(B)/libcmsisdsp.a
	$(CC) $(CPU) $(OBJ) $(B)/libcmsisdsp.a --specs=rdimon.specs -T qemu/an547.ld -Wl,--gc-sections -lm -o $@
	arm-none-eabi-size $@
$(B)/libcmsisdsp.a: $(LIBOBJ)
	@rm -f $@; arm-none-eabi-ar rcs $@ $^
$(B)/lib/%.o: %.c | $(B)/lib
	@$(CC) $(CFLAGS_LIB) -c $< -o $@
$(B)/%.o: src/%.c $(wildcard src/*.inc include/*.h) $(wildcard translib_ref/*/*) | $(B)/lib
	$(CC) $(CFLAGS_BENCH) -c $< -o $@
$(B)/startup.o: qemu/startup.c | $(B)/lib
	$(CC) $(CFLAGS_BENCH) -c $< -o $@
$(B)/lib:
	mkdir -p $@
clean:
	rm -rf $(B)
.PHONY: run clean

include board/board.mk
