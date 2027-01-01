CFLAGS = -O3 -ffast-math -fPIC -std=c11
ifeq ($(shell uname -sm),Darwin arm64)
CFLAGS += -mcpu=native
else
CFLAGS += -march=native
endif

kernels.so: kernels.c
	$(CC) $(CFLAGS) -shared $< -lm -o $@
