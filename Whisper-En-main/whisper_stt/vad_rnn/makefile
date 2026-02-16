LIBS := -lrnnoise -lpthread -lm

# Add inputs and outputs from these tool invocations to the build variables 
C_SRCS += \
./kw_pattern.c \
./sampleutil.c \
./util.c \
./wword_sm.c 

OBJS += \
./kw_pattern.o \
./sampleutil.o \
./util.o \
./wword_sm.o 

C_DEPS += \
./kw_pattern.d \
./sampleutil.d \
./util.d \
./wword_sm.d 

# Each subdirectory must supply rules for building sources it contributes
%.o: ./%.c
	@echo 'Building file: $<'
	@echo 'Invoking: GCC Compiler'
	gcc -I$(CURDIR)"/include" -I"/usr/include/x86_64-linux-gnu" -I"/usr/include" -I"/usr/include/asm-generic" -O3 -g3 -Wall -c -fmessage-length=0 -MMD -MP -MF"$(@:%.o=%.d)" -MT"$(@)" -o "$@" "$<"
	@echo 'Finished building: $<'
	@echo ' '

	
-include ../makefile.init

RM := rm -rf

ifneq ($(MAKECMDGOALS),clean)
ifneq ($(strip $(C_DEPS)),)
-include $(C_DEPS)
endif
endif

-include ../makefile.defs

# Add inputs and outputs from these tool invocations to the build variables 

# All Target
all: vad_rnn

# Tool invocations
vad_rnn: $(OBJS) $(USER_OBJS)
	@echo 'Building target: $@'
	@echo 'Invoking: GCC Linker'
	gcc -static -L"/usr/lib/x86_64-linux-gnu" -L"/usr/local/lib" -L"./.libs" -o "vad_rnn" $(OBJS) $(USER_OBJS) $(LIBS)
	@echo 'Finished building target: $@'
	@echo ' '

# Other Targets
clean:
	-$(RM) $(EXECUTABLES)$(OBJS)$(C_DEPS) vad_rnn
	-@echo ' '

.PHONY: all clean dependents
.SECONDARY:

-include ../makefile.targets